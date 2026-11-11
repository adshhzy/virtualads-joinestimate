"""Replay a frozen calibration with optional SIFT graph, shared pitch dimensions and near-paint weighting."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from joinestimate.sources import freeze_sources
from joinestimate.solver.calibration_cache import CACHE_PATH
from joint_refine_estimate import load_sift_graph, load_warmup_data
from joinestimate.geometry.pitch_geometry import LENGTH_BOUNDS, NOMINAL_LENGTH_M, NOMINAL_WIDTH_M, PITCH_GEOMETRY_VERSION, validate_pitch_length
from joinestimate.solver.shared_pitch_width import NEAR_GAINS, SOURCE_FILES, file_digest, fit, frozen_near_rows, write_fit
from joinestimate.matching.sift_occlusions import frame_occlusions, resolve_mask_dir, valid_matches

DATA = Path("D:/work_data/virtualAds_data")
V4 = DATA / "joint_refine_result_corners_v4"
DEFAULT_CACHE = V4 / CACHE_PATH


def clean_cached_graph(saved, masks, min_matches):
    """Preserve any previous holdout and keep each match's own residual scale."""
    kw = saved["estimate_kwargs"]
    frames = saved["frame_ids"]
    source = kw["loc_matching_dict"]
    weights = saved.get("loc_residual_weights")
    if weights is not None and weights.keys() != source.keys():
        raise ValueError("Cached SIFT edges and residual weights differ.")
    graph, kept_weights = {}, {}
    for edge, (p, q) in source.items():
        i, j = edge
        keep = valid_matches(p, q, masks[frames[i]], masks[frames[j]])
        if weights is not None:
            w = np.asarray(weights[edge])
            if w.shape != (len(p),) or not np.isfinite(w).all() or (w < 0).any():
                raise ValueError(f"Invalid cached residual weights on SIFT edge {edge}.")
        # The prepared graph may contain a previously held-out short edge.
        # Test the minimum again only if the mask removed observations from it.
        if not keep.any() or (not keep.all() and keep.sum() < min_matches):
            continue
        graph[edge] = (np.asarray(p)[keep], np.asarray(q)[keep])
        if weights is not None:
            kept_weights[edge] = w[keep]
    kw["loc_matching_dict"] = graph
    if weights is not None:
        saved["loc_residual_weights"] = kept_weights


def prepare(args):
    cache_path = args.cache.resolve()
    cache_sha = file_digest(cache_path)
    if cache_path == DEFAULT_CACHE.resolve():
        expected = json.loads((V4 / "run_record/run.json").read_text(encoding="utf-8"))["output_cache_sha256"]
        if expected != cache_sha:
            raise ValueError("Published V4 measurement cache has changed.")
    saved = np.load(cache_path, allow_pickle=True).item()
    options = dict(mode="joint", width_m=NOMINAL_WIDTH_M, length_mode="fixed", length_m=NOMINAL_LENGTH_M,
                   near_weight="base", max_nfev=100)
    if args.condition == "prepared":
        options.update({k: v for k, v in saved.get("pitch_width_options", {}).items() if k in options})
    for key in options:
        override = getattr(args, "width_mode" if key == "mode" else key, None)
        if override is not None:
            options[key] = override
    options["length_m"] = validate_pitch_length(options["length_m"])
    if options["length_mode"] == "joint" and not LENGTH_BOUNDS[0] <= options["length_m"] <= LENGTH_BOUNDS[1]:
        raise ValueError(f"--length-m must be in {LENGTH_BOUNDS} metres for joint length.")
    kw = saved["estimate_kwargs"]
    frames = saved["frame_ids"]
    if len(frames) != 52 or len(set(frames)) != 52:
        raise ValueError("Expected exactly 52 unique frame IDs.")
    if args.condition != "prepared" and (saved.get("heldout_audit") or {}).get("condition") not in (None, "full"):
        raise ValueError("Choose --condition prepared to preserve a prefiltered cache.")
    previous = saved.get("width_input_provenance") or {}
    data_dir = getattr(args, "data_dir", None) or previous.get("sift_data_dir")
    if data_dir is None:
        # A variant can be nested several levels below its dataset or moved
        # elsewhere after the V4 cache was frozen.
        data_dir = next((p / "warmup_frames_dir" for p in cache_path.parents
                         if (p / "warmup_frames_dir").is_dir()), DATA / "warmup_frames_dir")
    data_dir = Path(data_dir)
    mask_dir = resolve_mask_dir(data_dir, getattr(args, "sift_mask_dir", None) or
                                previous.get("sift_mask_dir") or saved.get("sift_mask_dir"))
    masks = frame_occlusions(load_warmup_data(data_dir), mask_dir)
    missing = set(frames).difference(masks)
    if missing:
        raise ValueError(f"Missing warmup records for cache frame IDs {sorted(missing)}. Set --data-dir.")
    graph_path = args.match_result
    if graph_path is not None:
        if args.condition == "prepared" and saved.get("heldout_audit", {}).get("condition") not in (None, "full"):
            raise ValueError("Filter the replacement graph before saving a prepared holdout cache.")
        kw["loc_matching_dict"], weights = load_sift_graph(graph_path, frames, masks, args.min_matches)
        saved.pop("loc_residual_weights", None)
        if weights is not None:
            saved["loc_residual_weights"] = weights
    else:
        clean_cached_graph(saved, masks, args.min_matches)
        if cache_path == DEFAULT_CACHE.resolve():
            graph_path = DATA / "warmup_matching_result/match_result.npy"
    if "near_weight_reference" not in saved:
        saved["near_weight_reference"] = frozen_near_rows(saved)
    if args.condition == "held":
        from analysis.geometry.spatial_width_validation import holdout
        holdout(saved)
    elif args.condition == "full":
        saved["heldout_audit"] = dict(condition="full", excluded_global=0, excluded_sift_matches=0, excluded_lines=0)
    saved["pitch_geometry_version"] = PITCH_GEOMETRY_VERSION
    saved["pitch_width_options"] = options
    meta = dict(source_cache=str(cache_path), source_cache_sha256=cache_sha,
                source_fingerprint=saved.get("fingerprint"), match_result=str(graph_path) if graph_path else None,
                match_sha256=file_digest(graph_path) if graph_path else None, min_matches=args.min_matches,
                sift_data_dir=str(data_dir.resolve()), sift_mask_dir=str(mask_dir.resolve()) if mask_dir else None,
                sift_masks_sha256={int(fid): hashlib.sha256(masks[fid]).hexdigest() for fid in frames},
                condition=args.condition, heldout_audit=saved.get("heldout_audit"), corner_readings=saved.get("corner_readings"),
                frame_count=len(frames), observations=dict(global_points=sum(map(len,kw["gb_matching_dict"]["pts2d"])),
                sift_pairs=len(kw["loc_matching_dict"]),
                sift_matches=sum(len(p) for p, _ in kw["loc_matching_dict"].values()),
                line_points=sum(len(m["2d_pts"]) for marks in kw.get("paired_lines_lst") or () for m in marks.values()
                                if m.get("2d_pts") is not None)))
    saved["width_input_provenance"] = meta.copy()
    return saved, meta


def run(args):
    start = perf_counter()
    target = args.out.resolve()
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Choose an empty variant output directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    saved, meta = prepare(args)
    with TemporaryDirectory(dir=target.parent, prefix="width-fit-") as stage:
        root = Path(stage) / "result"
        cache_path = root / CACHE_PATH
        cache_path.parent.mkdir(parents=True)
        sources = [*SOURCE_FILES, "analysis/run_shared_width.py"]
        if args.condition == "held":
            sources.extend((
                "analysis/geometry/spatial_width_validation.py", "analysis/geometry/geometry_probe_common.py",
                "analysis/geometry/score_geometry_probe.py", "analysis/geometry/mount_probe.py",
                "analysis/lines/straight_projection_errors.py", "analysis/circle/center_circle_metrics.py",
                "analysis/lsd_audit/audit_stripes.py", "joinestimate/geometry/pitch_result.py",
            ))
        snapshot = root / "run_record/fitted_source"
        source_hashes = freeze_sources(PROJECT, snapshot, sources)
        saved["solver_sources_sha256"] = source_hashes
        np.save(cache_path, saved)
        result, report, rows = fit(saved, **saved["pitch_width_options"])
        report.update(meta, solver_sources_sha256=source_hashes, solver_cache_sha256=file_digest(cache_path),
                      run_seconds=perf_counter() - start)
        write_fit(root, saved, result, report, rows)
        if target.exists():
            target.rmdir()  # Only an empty requested target can be published.
        root.rename(target)
    print(json.dumps({k: report[k] for k in ("condition", "length_m", "width_m", "near_weight", "cost", "nfev",
                                             "solve_seconds", "observations")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--match-result", type=Path)
    parser.add_argument("--data-dir", type=Path, help="Warmup frame records for player boxes (default: alongside the V4 result).")
    parser.add_argument("--sift-mask-dir", type=Path, help="Additional native broadcast masks (default: dataset/sift_broadcast_masks). Personnel boxes come from each warmup .npy.")
    parser.add_argument("--min-matches", type=int, default=10)
    parser.add_argument("--condition", choices=("full", "held", "prepared"), default="full")
    parser.add_argument("--width-mode", choices=("fixed", "joint"), help="Pitch width mode (default joint).")
    parser.add_argument("--width-m", type=float, help="Fixed or initial width (default 68 m).")
    parser.add_argument("--length-mode", choices=("fixed", "joint"), help="Pitch length mode (default fixed).")
    parser.add_argument("--length-m", type=validate_pitch_length, metavar="METRES",
                        help="Fixed length (>33 m) or initial joint length (90–120 m), default 105 m.")
    parser.add_argument("--near-weight", choices=tuple(NEAR_GAINS), help="Near-touchline weight (default base).")
    parser.add_argument("--max-nfev", type=int, help="Maximum solver evaluations (default 100).")
    parser.epilog = "With --condition prepared, omitted fit options inherit the source cache settings."
    run(parser.parse_args())
