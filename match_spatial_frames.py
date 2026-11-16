"""Match distributed SIFT on visible pitch areas, including partially overlapping PTZ views."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch

if __package__:
    from .joinestimate.joint_refine_estimate import find_frame_path, load_warmup_data
    from .joinestimate.matching.match_frames import make_sift_matcher
    from .joinestimate.matching.sift_occlusions import frame_occlusions, resolve_mask_dir
    from .joinestimate.matching.match_spatial_frames import (
        GRID, cells, image_size, pitch_mask, feature_pool, footprints, overlap_pairs, balanced_inliers,
        verify_pair, select_graph, match_pitch_views,
    )
else:
    from joint_refine_estimate import find_frame_path, load_warmup_data
    from joinestimate.matching.match_frames import make_sift_matcher
    from joinestimate.matching.sift_occlusions import frame_occlusions, resolve_mask_dir
    from joinestimate.matching.match_spatial_frames import (
        GRID, cells, image_size, pitch_mask, feature_pool, footprints, overlap_pairs, balanced_inliers,
        verify_pair, select_graph, match_pitch_views,
    )

__all__ = [
    "GRID", "balanced_inliers", "cells", "feature_pool", "footprints", "image_size",
    "main", "match_pitch_views", "overlap_pairs", "pitch_mask", "run", "select_graph", "verify_pair",
]


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(193)
    torch.set_num_threads(2)
    frames = load_warmup_data(args.data_dir)
    masks = frame_occlusions(frames, resolve_mask_dir(args.data_dir, args.sift_mask_dir))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    matcher = make_sift_matcher(device)

    def images():
        for frame in frames:
            path = find_frame_path(args.frame_dir, frame["index"])
            if path is None:
                raise FileNotFoundError(f"No original for frame {frame['index']}")
            yield cv2.imread(path)

    selected, overlap, feature_stats, candidate_count, record_count = match_pitch_views(
        frames, images(), masks, matcher, device, supplement=not getattr(args, "no_supplement", False),
        max_per_edge=args.max_per_edge, ransac_px=args.ransac_px, prior_px=args.prior_px)
    if not selected:
        raise RuntimeError("No distributed pitch matches passed geometry and support checks")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".npy", delete=False) as stage:
        temp = Path(stage.name)
    try:
        np.save(temp, np.asarray(selected, dtype=object))
        temp.replace(args.output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"{len(selected)} edges / {sum(r['num_matches'] for r in selected)} observations saved to {args.output}", flush=True)
    if __package__:
        from .analysis.matching.spatial_match_quality import report
    else:
        from analysis.matching.spatial_match_quality import report
    report(frames, selected, overlap, args, feature_stats, candidate_count, record_count)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--frame-dir", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--reference", type=Path, required=True, help="Existing matching result for side-by-side diagnostics")
    p.add_argument("--sift-mask-dir", type=Path, help="Additional native occlusion PNGs, nonzero pixels are blocked.")
    p.add_argument("--max-per-edge", type=int, default=48)
    p.add_argument("--ransac-px", type=float, default=3.)
    p.add_argument("--prior-px", type=float, default=80.)
    p.add_argument("--no-supplement", action="store_true",
                   help="Use existing full-frame cached SIFT only; skip OpenCV feature extraction.")
    args = p.parse_args()
    if args.output.resolve() == args.reference.resolve():
        p.error("Use a separate path for the new graph")
    if args.max_per_edge < 10 or not 0 < args.ransac_px <= args.prior_px:
        p.error("Require >=10 matches per edge and positive geometry thresholds")
    run(args)


if __name__ == "__main__":
    main()
