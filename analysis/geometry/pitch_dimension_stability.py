"""Refit both pitch dimensions from different starts or after deleting a chronological block."""
import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

project = Path(__file__).resolve().parents[2]
if not (project / "joinestimate/solver/shared_pitch_width.py").is_file():
    project = Path.cwd()  # A saved copy can be run from the original joinestimate directory.
sys.path.insert(0, str(project))
from analysis.run_shared_width import DATA, DEFAULT_CACHE, PROJECT, prepare
import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import least_squares

import joinestimate.solver.shared_pitch_width as solver


MATCHES = DATA / "joint_refine_result_spatial_width/bbox_checked/hybrid/h10.npy"
OUT = DATA / "joint_refine_result_pitch_dimensions/stability"
STARTS = {"start_98_64": (98., 64.), "start_112_70": (112., 70.), "start_100_70": (100., 70.)}
BLOCKS = ("omit_early", "omit_middle", "omit_late")


def omit_block(saved, block):
    frame_ids = saved["frame_ids"]
    omitted = set(np.array_split(np.sort(frame_ids), 3)[block].tolist())
    keep = [i for i, fid in enumerate(frame_ids) if fid not in omitted]
    index = {old: new for new, old in enumerate(keep)}
    kw = saved["estimate_kwargs"]
    kw["camera_params_init"] = kw["camera_params_init"][keep]
    kw["gb_matching_dict"] = {key: [values[i] for i in keep] for key, values in kw["gb_matching_dict"].items()}
    kw["paired_lines_lst"] = [kw["paired_lines_lst"][i] for i in keep]
    for container, field in [(kw, "loc_matching_dict"), (saved, "loc_residual_weights")]:
        container[field] = {(index[i], index[j]): data for (i, j), data in container[field].items()
                            if i in index and j in index}
    saved["near_weight_reference"] = [row for row in saved["near_weight_reference"] if row["frame_id"] not in omitted]
    saved["frame_ids"] = [frame_ids[i] for i in keep]
    return sorted(omitted)


def local_profile(solution, saved):
    """Profile the weighted Gauss–Newton curvature by projecting off all nuisance columns."""
    # Column order in fit(): per-view PTZ, shared tripod, nodal lens, W, L. Report L, W.
    nuisance = solution.jac[:, :-2].toarray()
    dimension = solution.jac[:, [-1, -2]].toarray()
    norms = np.linalg.norm(nuisance, axis=0)
    scaled = nuisance / norms
    coefficients, _, rank, singular_values = lstsq(scaled, dimension, cond=1.e-10)
    projected = dimension - scaled @ coefficients
    h = projected.T @ projected
    profile_l = h[0, 0] - h[0, 1]**2 / h[1, 1]
    profile_w = h[1, 1] - h[0, 1]**2 / h[0, 0]
    dw_dl = -h[1, 0] / h[1, 1]
    deriv = -(coefficients[:, 0] + coefficients[:, 1] * dw_dl) / norms
    n = len(saved["frame_ids"])
    assert all(saved["estimate_kwargs"][key] for key in ("update_camera_params", "update_tripod_params", "update_distort_params"))
    return dict(order=["L", "W"], gram_after_profiling_cameras=h.tolist(), gram_camera_fixed=(dimension.T @ dimension).tolist(),
                curvature_each_metre_after_profiling_other_dimension=[float(profile_l), float(profile_w)],
                normalized_inverse_gram_correlation=float(-h[0, 1] / np.sqrt(h[0, 0]*h[1, 1])),
                optimum_dW_per_dL=float(dw_dl), optimum_dtripod_xyz_per_dL=deriv[3*n:3*n+3].tolist(),
                optimum_droll_deg_per_dL=float(deriv[3*n+3]),
                full_nuisance_columns=scaled.shape[1], nuisance_rank=int(rank),
                scaled_nuisance_condition=float(singular_values[0] / singular_values[-1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=(*STARTS, *BLOCKS))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--match-result", type=Path, default=MATCHES)
    parser.add_argument("--max-nfev", type=int, default=100)
    args = parser.parse_args()
    length, width = STARTS.get(args.case, (105., 68.))
    opts = argparse.Namespace(cache=args.cache, match_result=args.match_result, condition="full", min_matches=10,
                              width_mode="joint", width_m=width, length_mode="joint", length_m=length,
                              near_weight="strong", max_nfev=args.max_nfev)
    saved, provenance = prepare(opts)
    omitted = omit_block(saved, BLOCKS.index(args.case)) if args.case in BLOCKS else []
    profile = None
    args.out.mkdir(parents=True, exist_ok=True)

    def record_solution(*solver_args, **kwargs):
        nonlocal profile
        solved = least_squares(*solver_args, **kwargs)
        if solved.success:
            profile = local_profile(solved, saved)
        else:
            failure = dict(case=args.case, start_LW_m=[length, width], final_LW_m=solved.x[[-1, -2]].tolist(),
                           cause=solved.message, nfev=solved.nfev, cost=solved.cost)
            (args.out / f"{args.case}_failed.json").write_text(json.dumps(failure, indent=2), encoding="utf-8")
        return solved

    with patch.object(solver, "least_squares", record_solution):
        _, fitted, _ = solver.fit(saved, **saved["pitch_width_options"])
    kw = saved["estimate_kwargs"]
    keys = ("length_start_m", "width_start_m", "length_m", "width_m", "cost", "nfev", "optimality", "termination",
            "length_active_bound", "width_active_bound", "tripod_params", "global_reprojection_px", "block_costs",
            "length_marking_instances", "length_jacobian_rows_by_block", "boundary_global_counts", "tangent_global_counts")
    report = {key: fitted[key] for key in keys}
    report.update(case=args.case, frame_ids=saved["frame_ids"], omitted_ids=omitted,
                  observation_counts=dict(global_points=sum(map(len, kw["gb_matching_dict"]["pts2d"])),
                                          sift_pairs=len(kw["loc_matching_dict"]),
                                          sift_matches=sum(len(p) for p, _ in kw["loc_matching_dict"].values()),
                                          line_points=sum(len(m["2d_pts"]) for marks in kw["paired_lines_lst"] for m in marks.values()
                                                          if m.get("2d_pts") is not None)),
                  profile=profile, source_cache_sha256=provenance["source_cache_sha256"],
                  match_sha256=provenance["match_sha256"],
                  source_sha256={f: solver.file_digest(PROJECT / f) for f in solver.SOURCE_FILES},
                  scipy=fitted["scipy"], numpy=fitted["numpy"])
    (args.out / f"{args.case}.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("case", "length_m", "width_m", "cost", "observation_counts")}), flush=True)


if __name__ == "__main__":
    main()
