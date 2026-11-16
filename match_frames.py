"""Match warmup keyframes with similar camera viewing directions using saved SIFT features."""
import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

if __package__:
    from .joinestimate.joint_refine_estimate import load_warmup_data
    from .joinestimate.matching.sift_occlusions import resolve_mask_dir
    from .joinestimate.matching.match_frames import (
        saved_features, warp_error, camera_gate, geometric_inliers, camera_neighbor_pairs, match_frames,
        match_camera_neighbors,
    )
else:
    from joint_refine_estimate import load_warmup_data
    from joinestimate.matching.sift_occlusions import resolve_mask_dir
    from joinestimate.matching.match_frames import (
        saved_features, warp_error, camera_gate, geometric_inliers, camera_neighbor_pairs, match_frames,
        match_camera_neighbors,
    )

__all__ = [
    "camera_gate", "camera_neighbor_pairs", "geometric_inliers", "main", "match_camera_neighbors",
    "match_frames", "saved_features", "warp_error",
]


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
