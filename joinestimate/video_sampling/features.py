"""Retrieve pitch views by SIFT descriptors and match the best references with LightGlue."""
from time import perf_counter

import cv2
import numpy as np
import torch

from ..matching.match_frames import make_sift_matcher, saved_features
from ..matching.match_spatial_frames import balanced_inliers, sift_to_rootsift
from ..matching.sift_occlusions import bbox_mask
from ..geometry.projection import unproject


def grass_support_mask(image, minimum_fraction=.55):
    """Allow grass and narrow white paint surrounded by grass in the native image."""
    b, g, r = cv2.split(image.astype(np.int16))
    grass = (g-b >= 12) & (g-r >= -3) & (r-b >= 5)
    white = (np.minimum.reduce([b, g, r]) >= 110) & (np.maximum.reduce([b, g, r])-np.minimum.reduce([b, g, r]) < 35)
    neighborhood = cv2.blur(grass.astype(np.float32), (31, 31))
    return (neighborhood >= minimum_fraction) & (grass | white)


def _image(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a native HxWx3 uint8 BGR image")
    return image


def _blocked(image, mask):
    if mask is None:
        return np.zeros(image.shape[:2], dtype=bool)
    array = np.asarray(mask)
    if array.shape != image.shape[:2] or array.dtype.kind not in "bui":
        raise ValueError("Expected a native HxW boolean or integer blocked mask")
    return array.astype(bool)


def _numpy_features(features):
    return {key: value[0].detach().cpu().numpy().copy() for key, value in features.items()}


def _empty_features(width, height):
    return dict(keypoints=np.empty((0, 2), np.float32), descriptors=np.empty((0, 128), np.float32),
                scales=np.empty(0, np.float32), oris=np.empty(0, np.float32),
                image_size=np.array([width, height], np.float32))


class ReferenceMatcher:
    """Match unknown views against pitch-only references with a shared descriptor index.

    ``match`` returns (observations, native_numpy_features, audit). Each observation
    contains ref_id, query_xy, reference_xy, K, w2c, dist_coeffs and scores.
    Cached references ignore the old central local_features_mask. The explicit
    reextract mode builds a video-only LightGlue SIFT index from reference images
    when their saved descriptor backend differs, preserving input features.
    Use the same extraction backend for queries and references: unit-norm cached
    descriptors cannot establish backend compatibility by their norm alone.
    Additional references require links to existing references,
    preserving the chain back to the original warmup frames.
    """

    def __init__(self, initial_reference_frames, device="cuda", *, top_k=6, max_keypoints=2048,
                 max_matches=180, min_matches=12, retrieval_neighbors=8, retrieval_distance=.8,
                 resize=1024, pitch_length_m=105., pitch_width_m=68., grass_fraction=.55,
                 reference_mode="cached", extractor=None, matcher=None):
        if top_k < 1 or min_matches < 4 or max_matches < min_matches or retrieval_neighbors < 1:
            raise ValueError("Invalid reference or match count")
        if max_keypoints < min_matches or not 0 < retrieval_distance < 2 or not 0 <= grass_fraction <= 1:
            raise ValueError("Invalid feature extraction or retrieval settings")
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        self.top_k = int(top_k)
        self.max_keypoints = int(max_keypoints)
        self.max_matches = int(max_matches)
        self.min_matches = int(min_matches)
        self.retrieval_neighbors = int(retrieval_neighbors)
        self.retrieval_distance = float(retrieval_distance)
        self.resize = resize
        self.grass_fraction = float(grass_fraction)
        if reference_mode not in ("cached", "reextract"):
            raise ValueError("reference_mode must be cached or reextract")
        self.reference_mode = reference_mode
        self.pitch_half_size = np.array([pitch_length_m, pitch_width_m], dtype=float)/2
        if not np.isfinite(self.pitch_half_size).all() or np.any(self.pitch_half_size <= 0):
            raise ValueError("Pitch dimensions must be finite and positive")
        if extractor is None:
            from lightglue import SIFT
            # Stands and graphics otherwise consume the detector's strongest-point
            # budget before exclusions are applied. Limit only the eligible points.
            extractor = SIFT(max_num_keypoints=4*max_keypoints).eval().to(self.device)
        self.extractor = extractor
        self.matcher = make_sift_matcher(self.device) if matcher is None else matcher
        self.references = {}
        self.reference_links = {}
        self._index = None
        self._owners = np.empty(0, dtype=np.intp)
        self._order = []
        self._index_dirty = True
        for frame in initial_reference_frames:
            self._register(frame, root_ids=None)
        if not self.references:
            raise ValueError("At least one warmup reference is required")

    def _prepare(self, frame, blocked):
        stored = frame.get("loc_feats", frame.get("loc_feat"))
        if stored is None:
            raise ValueError("Reference frames must supply their stored SIFT features")
        full = {key: value for key, value in stored.items() if key != "local_features_mask"}
        features = saved_features(dict(frame, loc_feats=full), "cpu", blocked)
        descriptors = features["descriptors"][0]
        raw = (descriptors.norm(dim=1) > 2) & (descriptors.amin(dim=1) >= 0)
        if raw.any():
            descriptors[raw] = sift_to_rootsift(descriptors[raw])
        return features

    @torch.inference_mode()
    def _extract_image(self, image):
        h, w = image.shape[:2]
        rgb = np.ascontiguousarray(image[..., ::-1].transpose(2, 0, 1))
        tensor = torch.from_numpy(rgb).to(self.device, dtype=torch.float32).div_(255.)
        try:
            features = self.extractor.extract(tensor, resize=self.resize)
            if "keypoint_scores" in features:
                order = torch.argsort(features["keypoint_scores"][0], descending=True, stable=True)
                features = {key: value if key == "image_size" else value[:, order]
                            for key, value in features.items()}
            return features
        except ValueError as error:
            if str(error) != "not enough values to unpack (expected 2, got 0)":
                raise
            return {key: torch.as_tensor(value)[None] for key, value in _empty_features(w, h).items()}

    def _limit_features(self, features):
        """Round-robin 12x8 cells after eligibility, with detector score as tie-break."""
        xy = features["keypoints"][0].detach().cpu().numpy()
        if len(xy) <= self.max_keypoints:
            return features
        size = features["image_size"][0].detach().cpu().numpy()
        cells = np.minimum((xy/size*[12, 8]).astype(int), [11, 7])
        identifiers = cells[:, 1]*12+cells[:, 0]
        counts, rank = np.zeros(96, int), np.empty(len(xy), int)
        for i, cell in enumerate(identifiers):
            rank[i] = counts[cell]
            counts[cell] += 1
        selected = np.argsort(rank, kind="stable")[:self.max_keypoints]
        selected.sort()
        return {key: value if key == "image_size" else value[:, selected] for key, value in features.items()}

    @torch.inference_mode()
    def _register(self, frame, root_ids, observations=()):
        fid = int(frame.get("index", frame.get("frame_id")))
        if fid in self.references:
            raise ValueError(f"Duplicate reference ID {fid}")
        image = _image(frame["image_bgr"])
        h, w = image.shape[:2]
        mask = bbox_mask(w, h, frame.get("bboxes", frame.get("bbox"))).astype(bool)
        mask |= _blocked(image, frame.get("sift_mask"))
        mask |= ~grass_support_mask(image, self.grass_fraction)
        if root_ids is None and self.reference_mode == "reextract":
            features = self._prepare(dict(index=fid, loc_feats=self._extract_image(image)), mask)
            cached_count = None
        else:
            features = self._prepare(dict(frame, index=fid), mask)
            cached_count = features["keypoints"].shape[1]
        if not np.array_equal(features["image_size"][0].numpy(), [w, h]):
            raise ValueError(f"Reference {fid} image dimensions differ from its cached features")
        camera = {key: np.array(frame[key], dtype=float, copy=True) for key in ("K", "w2c", "dist_coeffs")}
        inside = np.empty(0, dtype=bool)
        if features["keypoints"].shape[1]:
            world, front = unproject(features["keypoints"][0].numpy(), **camera, grounding=True)
            inside = front & np.isfinite(world).all(axis=1) & (abs(world[:, :2]) <= self.pitch_half_size).all(axis=1)
        features = {key: value if key == "image_size" else value[:, inside] for key, value in features.items()}
        features = self._limit_features(features)
        features = {key: value.to(self.device).contiguous() for key, value in features.items()}
        record = dict(index=fid, **camera, features=features,
                      reference_mode=self.reference_mode if root_ids is None else "accepted_video",
                      cached_eligible_count=cached_count,
                      root_reference_ids=(fid,) if root_ids is None else tuple(sorted(root_ids)))
        if "camera_params" in frame:
            record["camera_params"] = np.array(frame["camera_params"], dtype=float, copy=True)
        self.references[fid] = record
        self.reference_links[fid] = tuple(dict(obs) for obs in observations)
        self._index_dirty = True

    def add_reference(self, frame, observations):
        """Append an accepted calibrated frame and retain its links back to warmup."""
        links = list(observations)
        parents = {int(obs["ref_id"]) for obs in links if len(obs["query_xy"]) >= self.min_matches}
        if not parents or not parents <= self.references.keys():
            raise ValueError("An additional reference needs valid links to existing references")
        roots = {root for parent in parents for root in self.references[parent]["root_reference_ids"]}
        self._register(frame, roots, links)

    def _build_index(self):
        self._order = list(self.references)
        arrays, owners = [], []
        for i, fid in enumerate(self._order):
            desc = self.references[fid]["features"]["descriptors"][0].detach().cpu().numpy()
            arrays.append(desc)
            owners.extend([i]*len(desc))
        self._owners = np.asarray(owners, dtype=np.intp)
        self._index = None
        if len(self._owners):
            descriptors = np.ascontiguousarray(np.concatenate(arrays), dtype=np.float32)
            self._index = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))
            self._index.add([descriptors])
            self._index.train()
        self._index_dirty = False

    def retrieve(self, features, query_id=None):
        """Vote once per query descriptor and reference among nearby RootSIFT vectors."""
        if self._index_dirty:
            self._build_index()
        query = np.ascontiguousarray(features["descriptors"], dtype=np.float32)
        if self._index is None or not len(query):
            return []
        nearest = self._index.knnMatch(query, k=min(self.retrieval_neighbors, len(self._owners)))
        scores, counts = np.zeros(len(self._order)), np.zeros(len(self._order), dtype=int)
        for neighbors in nearest:
            seen = set()
            for neighbor in neighbors:
                owner = int(self._owners[neighbor.trainIdx])
                if neighbor.distance >= self.retrieval_distance or owner in seen or self._order[owner] == query_id:
                    continue
                seen.add(owner)
                scores[owner] += (1-neighbor.distance/self.retrieval_distance)**2
                counts[owner] += 1
        ranked = sorted(np.flatnonzero(counts), key=lambda i: (-scores[i], -counts[i], self._order[i]))[:self.top_k]
        return [dict(ref_id=self._order[i], score=float(scores[i]), votes=int(counts[i])) for i in ranked]

    @torch.inference_mode()
    def match(self, image_bgr, blocked_mask, query_id):
        started = perf_counter()
        image = _image(image_bgr)
        h, w = image.shape[:2]
        blocked = _blocked(image, blocked_mask) | ~grass_support_mask(image, self.grass_fraction)
        # LightGlue's OpenCV SIFT backend cannot stack an empty detection array.
        if np.all(blocked):
            return [], _empty_features(w, h), dict(query_id=int(query_id), feature_count=0, retrieved=[], matches=[],
                                                  reference_mode=self.reference_mode,
                                                  total_seconds=perf_counter()-started)
        extracted = self._extract_image(image)
        clean = self._prepare(dict(index=int(query_id), loc_feats=extracted), blocked)
        eligible_count = clean["keypoints"].shape[1]
        clean = self._limit_features(clean)
        native = _numpy_features(clean)
        query = {key: value.to(self.device).contiguous() for key, value in clean.items()}
        extraction_seconds = perf_counter()-started
        retrieved = self.retrieve(native, int(query_id))
        retrieval_seconds = perf_counter()-started-extraction_seconds
        observations, audit = [], []
        for candidate in retrieved:
            ref = self.references[candidate["ref_id"]]
            if min(len(native["keypoints"]), ref["features"]["keypoints"].shape[1]) < self.min_matches:
                continue
            result = self.matcher(dict(image0=query, image1=ref["features"]))
            pairs = result["matches"][0].detach().cpu().numpy()
            score = result["scores"][0].detach().cpu().numpy()
            src = native["keypoints"][pairs[:, 0]]
            dst = ref["features"]["keypoints"][0, pairs[:, 1]].detach().cpu().numpy()
            finite = np.isfinite(score)
            src, dst, score = src[finite], dst[finite], score[finite]
            selected = balanced_inliers(src, dst, score, native["image_size"],
                                        ref["features"]["image_size"][0].cpu().numpy(), self.max_matches)
            audit.append(dict(ref_id=ref["index"], raw_matches=len(pairs), distributed_matches=len(selected)))
            if len(selected) < self.min_matches:
                continue
            obs = dict(ref_id=ref["index"], query_xy=src[selected], reference_xy=dst[selected], scores=score[selected],
                       root_reference_ids=ref["root_reference_ids"],
                       **{key: ref[key] for key in ("K", "w2c", "dist_coeffs")})
            if "camera_params" in ref:
                obs["reference_camera_params"] = ref["camera_params"]
            observations.append(obs)
        return observations, native, dict(query_id=int(query_id), feature_count=len(native["keypoints"]),
                                         detected_count=extracted["keypoints"].shape[1], eligible_count=eligible_count,
                                         reference_mode=self.reference_mode,
                                         retrieved=retrieved, matches=audit, extraction_seconds=extraction_seconds,
                                         retrieval_seconds=retrieval_seconds, total_seconds=perf_counter()-started)
