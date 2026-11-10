"""Match warmup keyframes with similar camera viewing directions using saved SIFT features."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch
from lightglue import LightGlue
from tqdm import tqdm

from joint_refine_estimate import load_warmup_data
from sift_occlusions import clean_match_records, frame_occlusions, resolve_mask_dir, valid_points
from utils import undistort_2d_points


def saved_features(frame, device, blocked=None):
    stored = frame["loc_feats"] if "loc_feats" in frame else frame["loc_feat"]
    features = {}
    for name, rank in (("keypoints", 3), ("descriptors", 3), ("scales", 2),
                       ("oris", 2), ("image_size", 2)):
        tensor = torch.as_tensor(stored[name], device=device, dtype=torch.float32)
        if tensor.ndim == rank - 1:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != rank or tensor.shape[0] != 1:
            raise ValueError(f"Frame {frame['index']}: invalid {name} shape {tuple(tensor.shape)}")
        features[name] = tensor
    count = features["keypoints"].shape[1]
    shapes = {"keypoints": (1, count, 2), "descriptors": (1, count, 128),
              "scales": (1, count), "oris": (1, count), "image_size": (1, 2)}
    for name, shape in shapes.items():
        if tuple(features[name].shape) != shape:
            raise ValueError(f"Frame {frame['index']}: expected {name} shape {shape}")
    size = features["image_size"]
    if not torch.isfinite(size).all() or not (size > 0).all():
        raise ValueError(f"Frame {frame['index']}: invalid image_size")
    valid = torch.ones(count, dtype=torch.bool, device=device)
    if "local_features_mask" in stored:
        valid = torch.as_tensor(stored["local_features_mask"], device=device).bool().reshape(-1)
        if valid.numel() != count:
            raise ValueError(f"Frame {frame['index']}: feature mask length differs from keypoint count")
    for name in ("keypoints", "descriptors", "scales", "oris"):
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
    features = [saved_features(frame, device, masks[int(frame["index"])]) for frame in frames]
    matcher = LightGlue(features="sift").eval().to(device)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, required=True, help="Directory of per-frame .npy records")
    parser.add_argument("--output", type=Path, help="Defaults to ../warmup_matching_result/match_result.npy next to data_dir")
    parser.add_argument("--sift-mask-dir", type=Path, help="Additional native per-frame PNG masks; nonzero pixels exclude SIFT.")
    parser.add_argument("--neighbors", type=int, default=3, help="Maximum nearest viewing directions nominated per frame")
    parser.add_argument("--max_angle_deg", type=float, default=5.0, help="Maximum angle between optical axes in degrees")
    parser.add_argument("--prior_px", type=float, default=80.0, help="Symmetric camera prior tolerance (undistorted pixels)")
    parser.add_argument("--ransac_px", type=float, default=3.0, help="Homography RANSAC threshold (undistorted pixels)")
    args = parser.parse_args()
    if args.neighbors < 1 or not all(np.isfinite(t) and t > 0 for t in (args.prior_px, args.ransac_px)):
        parser.error("neighbors and geometric thresholds must be positive")
    if not 0 <= args.max_angle_deg <= 180:
        parser.error("max_angle_deg must be between 0 and 180")
    output = args.output or args.data_dir.resolve().parent / "warmup_matching_result" / "match_result.npy"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    records = match_frames(load_warmup_data(args.data_dir), args.neighbors, args.prior_px, args.ransac_px,
                           device, args.max_angle_deg, resolve_mask_dir(args.data_dir, args.sift_mask_dir))
    if not any(r["num_matches"] for r in records):
        raise RuntimeError("No geometric matches; check frame ordering, camera estimates, masks and thresholds")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".npy", delete=False) as staged:
        stage = Path(staged.name)
    try:
        np.save(stage, np.asarray(records, dtype=object))
        os.replace(stage, output)
    finally:
        stage.unlink(missing_ok=True)
    usable = [r for r in records if r["num_matches"] >= 10]
    print(f"{device}: {len(usable)}/{len(records)} pairs with >=10 matches, "
          f"{sum(r['num_matches'] for r in usable)} correspondences on those pairs; {output}")


if __name__ == "__main__":
    main()
