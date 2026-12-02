"""Filter native keypoints, match PTZ neighbors and build the calibration graph."""
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike

from ..frames import MatchFrameInput, SiftMatch, _array, _frame_id, _prepare_frame, _prepare_frames
from .sift_occlusions import clean_match_records, valid_points


def _superpoint_regions(frame, blocked, *, pitch_raster="grid", require_color_support=True,
                        pitch_length_m=105., pitch_width_m=68., sparse_pitch=False):
    from . import match_spatial_frames as spatial
    if pitch_raster not in ("grid", "projected"):
        raise ValueError("pitch_raster must be 'grid' or 'projected'")
    if not isinstance(require_color_support, (bool, np.bool_)):
        raise ValueError("require_color_support must be a boolean")
    for dimension in (pitch_length_m, pitch_width_m):
        if (isinstance(dimension, (bool, np.bool_)) or
                not isinstance(dimension, (int, float, np.integer, np.floating)) or
                not np.isfinite(dimension) or dimension <= 0):
            raise ValueError("SuperPoint pitch dimensions must be positive finite metres")
    image = frame["image_bgr"]
    allowed = ~blocked
    field = None
    if not sparse_pitch:
        rasterize = spatial.visible_pitch_mask if pitch_raster == "grid" else spatial.projected_pitch_mask
        field = rasterize(frame, image.shape[:2], length_m=pitch_length_m, width_m=pitch_width_m)
        allowed &= field
    if require_color_support:
        allowed &= spatial.grass_or_white_support(image)
    # Legacy feature dictionaries omit the policy. New policies travel with the
    # descriptors so optical and overlap matching recheck the same geometry.
    policy = {}
    if (pitch_raster, require_color_support, pitch_length_m, pitch_width_m) != ("grid", True, 105., 68.):
        policy = dict(pitch_raster=pitch_raster, require_color_support=bool(require_color_support),
                      pitch_length_m=float(pitch_length_m), pitch_width_m=float(pitch_width_m))
    return field, allowed, policy


def prepare_superpoint_features(frame: MatchFrameInput, points: ArrayLike, descriptors: ArrayLike | None,
                               *, max_keypoints: int = 1024, pitch_raster: str = "grid",
                               require_color_support: bool = True, pitch_length_m: float = 105.,
                               pitch_width_m: float = 68.) -> dict:
    """Select pitch-supported, unoccluded points from native SuperPoint (3xN, 256xN) output.

    The last point row contains confidence. Limits apply after both masks and descriptor
    validation. Returned arrays are native-pixel, unbatched CPU arrays for loc_feats.
    """
    prepared, blocked = _prepare_frame(frame)
    _, allowed, policy = _superpoint_regions(
        prepared, blocked, pitch_raster=pitch_raster, require_color_support=require_color_support,
        pitch_length_m=pitch_length_m, pitch_width_m=pitch_width_m,
    )
    return _select_superpoint_features(points, descriptors, allowed, max_keypoints, policy)


def extract_masked_superpoint_features(frame: MatchFrameInput, frontend, *, max_keypoints: int = 1024,
                                       blacken_occlusions: bool = True, pitch_margin_px: int = 0,
                                       pitch_raster: str = "grid", require_color_support: bool = True,
                                       pitch_length_m: float = 105., pitch_width_m: float = 68.,
                                       pitch_context_method: str = "pixel") -> dict:
    """Black out the pitch exterior for SuperPoint and return unoccluded native loc_feats.

    frontend.run(gray_uint8) supplies (3xN points, 256xN descriptors, heatmap).
    blacken_occlusions controls whether in-field boxes and graphics are also filled
    before inference. Keypoint centers in those regions are rejected in both modes.
    pitch_margin_px preserves a band of native pixels outside the pitch for descriptor
    context. Only the original pitch can contribute keypoint centers.
    The default "pixel" expands the visible raster by a Euclidean disk. "contour"
    strokes its outline. "projected_template" estimates the ground distance for
    each visible edge and projects an enlarged pitch for the extraction image.
    Set pitch_raster="projected" to rasterize the distorted template outline. Set
    require_color_support=False to accept unoccluded centers on any pitch texture.
    Keep the untouched BGR image for paint detection, color checks and visualization.
    """
    import cv2
    from . import match_spatial_frames as spatial

    if not isinstance(blacken_occlusions, (bool, np.bool_)):
        raise ValueError("blacken_occlusions must be a boolean")
    if pitch_context_method not in ("pixel", "contour", "projected_template"):
        raise ValueError("pitch_context_method must be 'pixel', 'contour', or 'projected_template'")
    pitch_margin_px = spatial._pitch_margin_radius(pitch_margin_px)
    prepared, occluded = _prepare_frame(frame)
    image = prepared["image_bgr"]
    use_template = pitch_context_method == "projected_template" and pitch_margin_px > 0
    sparse_pitch = use_template and pitch_raster == "projected"
    field, allowed, policy = _superpoint_regions(
        prepared, occluded, pitch_raster=pitch_raster, require_color_support=require_color_support,
        pitch_length_m=pitch_length_m, pitch_width_m=pitch_width_m, sparse_pitch=sparse_pitch,
    )
    if use_template:
        context = spatial.projected_pitch_context_mask(prepared, image.shape[:2], length_m=pitch_length_m,
                                                       width_m=pitch_width_m, margin_px=pitch_margin_px)
    elif pitch_context_method == "contour":
        context = spatial.stroked_pitch_context_mask(field, pitch_margin_px)
    else:
        context = spatial.pitch_context_mask(field, pitch_margin_px)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    input_blocked = ~context
    if blacken_occlusions:
        input_blocked |= occluded
    gray[input_blocked] = 0
    points, descriptors, _ = frontend.run(gray)
    return _select_superpoint_features(points, descriptors, allowed, max_keypoints, policy,
                                       projected_frame=prepared if sparse_pitch else None)


def _select_superpoint_features(points, descriptors, allowed, max_keypoints, policy, *, projected_frame=None):
    if isinstance(max_keypoints, bool) or not isinstance(max_keypoints, (int, np.integer)) or max_keypoints < 1:
        raise ValueError("max_keypoints must be a positive integer")
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] != 3:
        raise ValueError("Expected SuperPoint points with shape (3,N) containing x, y and score")
    n = points.shape[1]
    desc = (np.empty((256, 0), dtype=np.float32) if descriptors is None and n == 0
            else np.asarray(descriptors, dtype=np.float32))
    if desc.shape != (256, n):
        raise ValueError("Expected native SuperPoint descriptors with shape (256,N)")
    xy, scores = points[:2].T, points[2]
    keep = valid_points(xy, ~allowed) & np.isfinite(scores)
    if projected_frame is not None and keep.any():
        from .match_spatial_frames import _pitch_pixel_centers
        # Match the dense camera mask at precisely the same rounded native pixels.
        centers = np.clip(np.rint(xy[keep]), 0, np.asarray(allowed.shape[::-1]) - 1).astype(np.float32)
        half = .5 * np.array([policy["pitch_length_m"], policy["pitch_width_m"]])
        keep[keep] = _pitch_pixel_centers(centers, projected_frame, half)
    keep &= np.isfinite(desc).all(axis=0) & (np.ptp(desc, axis=0) > 1e-6)
    candidates = np.flatnonzero(keep)
    best = candidates[np.argsort(-scores[candidates], kind="stable")[:max_keypoints]]
    features = dict(feature_type="superpoint", keypoints=np.ascontiguousarray(xy[best]),
                    descriptors=np.ascontiguousarray(desc.T[best]), keypoint_scores=scores[best],
                    image_size=np.array(allowed.shape[::-1]))
    if policy:
        features["pitch_filter"] = policy
    return features


def _match_features(frames, masks, device, matcher):
    for f in frames:
        if f["loc_feats"] is None:
            raise ValueError(f"Frame {f['index']}: supply loc_feats or precomputed matches")
    import torch
    from .match_frames import batch_matcher, camera_neighbor_pairs, feature_type, match_camera_neighbors
    from .match_spatial_frames import match_pitch_views
    from .hybrid import hybrid_records, select_hybrid_edges

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    matcher = batch_matcher(frames, device, matcher)
    eligible = None
    near_masks = masks
    if feature_type(frames[0]["loc_feats"]) == "superpoint":
        eligible = {}
        for f in frames:
            fid = f["index"]
            policy = f["loc_feats"].get("pitch_filter", {})
            if not isinstance(policy, Mapping):
                raise ValueError(f"Frame {fid}: expected a mapping for the SuperPoint pitch_filter")
            _, allowed, _ = _superpoint_regions(f, masks[fid], **policy)
            eligible[fid] = allowed
        near_masks = {fid: ~inside for fid, inside in eligible.items()}
    neighbors = camera_neighbor_pairs(frames, 3, 5.)
    legacy = match_camera_neighbors(frames, neighbors, near_masks, matcher, device)
    spatial, *_ = match_pitch_views(frames, (f["image_bgr"] for f in frames), masks, matcher, device,
                                    supplement=False, eligible_masks=eligible)
    graphs = [{(r["frame_id_i"], r["frame_id_j"]): r for r in records if r["num_matches"] >= 10}
              for records in (legacy, spatial)]
    selected, _, _ = select_hybrid_edges(*graphs)
    return _filter_matches(hybrid_records(selected), masks)


def _filter_matches(records, masks):
    edges = set()
    normalized = []
    for row in records:
        a, b = _frame_id(row["frame_id_i"]), _frame_id(row["frame_id_j"])
        edge = tuple(sorted((a, b)))
        if a not in masks or b not in masks or a == b or edge in edges:
            raise ValueError(f"Unknown frame, self-match or duplicate SIFT edge {a}/{b}")
        edges.add(edge)
        p, q = (np.asarray(row[k], dtype=np.float64) for k in ("pts_cur", "pts_nb"))
        if p.ndim != 2 or p.shape[1] != 2 or q.shape != p.shape:
            raise ValueError(f"SIFT edge {a}/{b} requires aligned Mx2 endpoints")
        weights = _array(row.get("residual_weights", np.ones(len(p))), "residual_weights", (len(p),))
        if np.any(weights < 0):
            raise ValueError(f"SIFT edge {a}/{b} has a negative residual weight")
        normalized.append(dict(frame_id_i=a, frame_id_j=b, pts_cur=p, pts_nb=q, residual_weights=weights))
    clean = clean_match_records(normalized, masks, min_matches=10)
    if not clean:
        raise ValueError("No SIFT edge has 10 valid correspondences after masking both endpoints")
    return clean


def match_keyframes(
    frames: Sequence[MatchFrameInput], *, device: str | None = None, matcher=None,
) -> list[SiftMatch]:
    """Match cached SIFT or SuperPoint in optical-axis neighbors and overlapping pitch views.

    Each frame supplies its ID, native image_bgr, K, w2c, dist_coeffs and loc_feats.
    bbox/bboxes and the optional native sift_mask exclude occluded endpoints.
    Pass the returned list directly to calibrate_keyframes(frames, matches=...).
    """
    batch, masks = _prepare_frames(frames)
    return _match_features(batch, masks, device, matcher)
