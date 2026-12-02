"""Match PTZ camera neighbors with native SIFT or SuperPoint feature records."""

import cv2
import numpy as np
import torch
from tqdm import tqdm

from ..geometry.projection import undistort_2d_points
from .sift_occlusions import clean_match_records, frame_occlusions, valid_points


DESCRIPTOR_DIMS = {"sift": 128, "superpoint": 256}


def feature_type(stored):
    """Untagged legacy records are SIFT. Require a tag for new descriptor families."""
    kind = stored.get("feature_type", "sift")
    if kind not in DESCRIPTOR_DIMS:
        raise ValueError(f"Unsupported local feature_type {kind!r}; expected sift or superpoint")
    return kind


def make_feature_matcher(device, kind):
    """Load the upstream LightGlue checkpoint trained for the supplied features."""
    if kind not in DESCRIPTOR_DIMS:
        raise ValueError(f"Unsupported local feature_type {kind!r}")
    try:
        from lightglue import LightGlue
    except ModuleNotFoundError as exc:
        if exc.name != "lightglue":
            raise
        raise ModuleNotFoundError(
            "The default matcher requires lightglue. Install it or supply matcher=.",
            name="lightglue",
        ) from exc
    return LightGlue(features=kind).eval().to(device)


def make_sift_matcher(device):
    """Compatibility entry point for the SIFT video sampler and offline tools."""
    return make_feature_matcher(device, "sift")


def batch_matcher(frames, device, matcher=None):
    kinds = {feature_type(f.get("loc_feats", f.get("loc_feat"))) for f in frames}
    if len(kinds) != 1:
        raise ValueError("Cannot match different feature families within the same batch")
    kind = kinds.pop()
    if matcher is None:
        return make_feature_matcher(device, kind)
    conf = getattr(matcher, "conf", None)
    if (getattr(conf, "input_dim", DESCRIPTOR_DIMS[kind]) != DESCRIPTOR_DIMS[kind]
            or getattr(conf, "weights", f"{kind}_lightglue") != f"{kind}_lightglue"):
        raise ValueError(f"Injected matcher configuration is incompatible with {kind} features")
    return matcher


def saved_features(frame, device, blocked=None):
    stored = frame["loc_feats"] if "loc_feats" in frame else frame["loc_feat"]
    kind = feature_type(stored)
    features = {}
    fields = [("keypoints", 3), ("descriptors", 3), ("image_size", 2)]
    if kind == "sift":
        fields += [("scales", 2), ("oris", 2)]
    for name, rank in fields:
        tensor = torch.as_tensor(stored[name], device=device, dtype=torch.float32)
        if tensor.ndim == rank - 1:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != rank or tensor.shape[0] != 1:
            raise ValueError(f"Frame {frame['index']}: invalid {name} shape {tuple(tensor.shape)}")
        features[name] = tensor
    count = features["keypoints"].shape[1]
    shapes = {"keypoints": (1, count, 2), "descriptors": (1, count, DESCRIPTOR_DIMS[kind]),
              "image_size": (1, 2)}
    if kind == "sift":
        shapes.update(scales=(1, count), oris=(1, count))
    for name, shape in shapes.items():
        if tuple(features[name].shape) != shape:
            raise ValueError(f"Frame {frame['index']}: expected {name} shape {shape}")
    size = features["image_size"]
    if not torch.isfinite(size).all() or not (size > 0).all():
        raise ValueError(f"Frame {frame['index']}: invalid image_size")
    valid = torch.ones(count, dtype=torch.bool, device=device)
    if "local_features_mask" in stored:
        valid = torch.as_tensor(stored["local_features_mask"], device=device).bool().reshape(-1).clone()
        if valid.numel() != count:
            raise ValueError(f"Frame {frame['index']}: feature mask length differs from keypoint count")
    for name in shapes.keys() - {"image_size"}:
        finite = torch.isfinite(features[name][0])
        valid &= finite if finite.ndim == 1 else finite.all(dim=1)
    descriptors = features["descriptors"][0]
    valid &= descriptors.amax(dim=1) - descriptors.amin(dim=1) > 1e-6
    xy = features["keypoints"][0]
    valid &= ((xy >= 0) & (xy < size)).all(dim=1)
    if blocked is not None:
        valid &= torch.as_tensor(valid_points(xy.detach().cpu().numpy(), blocked), device=device)
    return {name: tensor if name == "image_size" else tensor[:, valid].contiguous()
            for name, tensor in features.items()}


def warp_error(warp, src_points, dst_points):
    rays = np.column_stack((src_points, np.ones(len(src_points)))) @ warp.T
    error = np.full(len(rays), np.inf)
    front = rays[:, 2] > 1e-8
    error[front] = np.linalg.norm(rays[front, :2] / rays[front, 2:3] - dst_points[front], axis=1)
    return error


def camera_gate(first, second, p0, p1, threshold):
    # A tripod rotates about a common center. When independently fitted centers
    # disagree, the known pitch plane (world Z=0) supplies a second prediction.
    def symmetric_gate(warp):
        return ((warp_error(warp, p0, p1) <= threshold)
                & (warp_error(np.linalg.inv(warp), p1, p0) <= threshold))

    R0, R1 = first["w2c"][:3, :3], second["w2c"][:3, :3]
    rotation = second["K"] @ R1 @ R0.T @ np.linalg.inv(first["K"])
    accepted = symmetric_gate(rotation)
    pitch0 = first["K"] @ first["w2c"][:3, [0, 1, 3]]
    pitch1 = second["K"] @ second["w2c"][:3, [0, 1, 3]]
    if np.linalg.matrix_rank(pitch0) == 3 and np.linalg.matrix_rank(pitch1) == 3:
        accepted |= symmetric_gate(pitch1 @ np.linalg.inv(pitch0))
    return accepted


def geometric_inliers(first, second, pts0, pts1, scores, prior_px, ransac_px):
    if len(scores) < 4:
        return np.empty(0, dtype=int)
    # Multiple SIFT orientations at one physical point must not duplicate a constraint.
    distinct = []
    used0, used1 = set(), set()
    for i in np.argsort(-scores, kind="stable"):
        a, b = tuple(pts0[i]), tuple(pts1[i])
        if a not in used0 and b not in used1:
            distinct.append(i)
            used0.add(a)
            used1.add(b)
    unique = np.asarray(distinct, dtype=int)
    p0 = undistort_2d_points(pts0[unique], first["K"], first["dist_coeffs"])
    p1 = undistort_2d_points(pts1[unique], second["K"], second["dist_coeffs"])
    prior_ok = camera_gate(first, second, p0, p1, prior_px)
    candidates = unique[prior_ok]
    if len(candidates) < 4:
        return np.empty(0, dtype=int)
    H, mask = cv2.findHomography(p0[prior_ok], p1[prior_ok], cv2.RANSAC, ransac_px)
    if H is None or mask is None:
        return np.empty(0, dtype=int)
    return candidates[mask.ravel().astype(bool)]


def camera_neighbor_pairs(frames, neighbors, max_angle_deg):
    """Return unique pairs nominated by either camera's angular nearest-neighbor search."""
    ids = [int(frame["index"]) for frame in frames]
    if len(frames) < 2 or len(set(ids)) != len(ids):
        raise ValueError("Matching requires at least two frames with unique index values")
    directions = np.array([f["w2c"][2, :3] for f in frames], dtype=np.float64)
    norms = np.linalg.norm(directions, axis=1)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Invalid optical axis in w2c")
    directions /= norms[:, None]
    # fy / image height compares zoom across resolutions. Only break angular ties.
    zoom = np.array([f["K"][1, 1] / f.get("height", 2 * f["K"][1, 2]) for f in frames])
    if not np.isfinite(zoom).all() or np.any(zoom <= 0):
        raise ValueError("Invalid focal length or image height")
    log_zoom = np.log(zoom)
    pairs = {}
    for i, direction in enumerate(directions):
        angles = np.degrees(np.arctan2(np.linalg.norm(np.cross(direction, directions), axis=1),
                                       directions @ direction))
        candidates = [j for j in range(len(frames)) if j != i and angles[j] <= max_angle_deg]
        candidates.sort(key=lambda j: (angles[j], abs(log_zoom[i] - log_zoom[j]), ids[j]))
        for j in candidates[:neighbors]:
            a, b = (i, j) if ids[i] < ids[j] else (j, i)
            pairs[ids[a], ids[b]] = (a, b, float(angles[j]))
    return [pairs[key] for key in sorted(pairs)]


@torch.inference_mode()
def match_frames(frames, neighbors, prior_px, ransac_px, device, max_angle_deg=5.0, mask_dir=None):
    pairs_to_match = camera_neighbor_pairs(frames, neighbors, max_angle_deg)
    if not pairs_to_match:
        raise ValueError("No camera neighbors within the configured optical-axis angle")
    masks = frame_occlusions(frames, mask_dir)
    matcher = batch_matcher(frames, device)
    return match_camera_neighbors(frames, pairs_to_match, masks, matcher, device, prior_px, ransac_px)


@torch.inference_mode()
def match_camera_neighbors(frames, pairs_to_match, masks, matcher, device, prior_px=80., ransac_px=3.):
    features = [saved_features(frame, device, masks[int(frame["index"])]) for frame in frames]
    records = []
    for i, j, angle in tqdm(pairs_to_match, desc="Matching camera neighbors"):
        pts0 = pts1 = np.empty((0, 2), dtype=np.float32)
        scores = np.empty(0, dtype=np.float32)
        if features[i]["keypoints"].shape[1] and features[j]["keypoints"].shape[1]:
            result = matcher({"image0": features[i], "image1": features[j]})
            pairs = result["matches"][0]
            pts0 = features[i]["keypoints"][0, pairs[:, 0]].cpu().numpy()
            pts1 = features[j]["keypoints"][0, pairs[:, 1]].cpu().numpy()
            scores = result["scores"][0].cpu().numpy()
        keep = geometric_inliers(frames[i], frames[j], pts0, pts1, scores, prior_px, ransac_px)
        records.append(dict(frame_id_i=int(frames[i]["index"]), frame_id_j=int(frames[j]["index"]),
                            look_angle_deg=angle, num_matches=len(keep), pts_cur=pts0[keep],
                            pts_nb=pts1[keep], scores=scores[keep], num_raw_matches=len(scores)))
    return clean_match_records(records, masks)
