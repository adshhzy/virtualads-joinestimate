"""Identical raw starting estimates, target holdout, and default sparse solve for the 39934 diagnosis."""
import json
import os
import sys
from pathlib import Path
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solver_benchmark import OfflineProblem, nodal_distortion

DATA = Path("D:/work_data/virtualAds_data")
BASE = DATA / "joint_refine_result_corners_v4"
DEST = DATA / "joint_refine_result_39934_diagnosis"
CACHE = Path("analysis/solver_benchmark/problem.npy")


def load_cache(condition, data=DATA):
    import csv
    base = Path(data) / BASE.name
    cache = np.load(base / CACHE, allow_pickle=True).item()
    if condition not in ("full", "held"):
        raise ValueError("Expected full or held.")
    report = dict(condition=condition, excluded_global=0, excluded_sift_matches=0, excluded_lines=0,
                  target_block_frames=[], locality_radius_px=40)
    cache["heldout_audit"] = report
    if condition == "full":
        return cache
    with (base / "comparison/straight_points.csv").open(encoding="utf-8-sig", newline="") as fp:
        sites = np.array([[float(r["x"]), float(r["y"])] for r in csv.DictReader(fp)
                          if int(r["frame_id"]) == 39934 and r["label"] == "Side line bottom"
                          and r["group"] in ("manual", "new_station")])
    if sites.shape != (4, 2):
        raise ValueError("Expected three existing transects and one spatially separate station.")
    ids = cache["frame_ids"]
    def clear(points, i):
        if ids[i] != 39934:
            return np.ones(len(points), dtype=bool)
        return (np.linalg.norm(np.asarray(points)[:,None,:] - sites[None,:,:], axis=2) > 40).all(axis=1)
    kw = cache["estimate_kwargs"]
    gb = kw["gb_matching_dict"]
    kept = {k: [] for k in gb}
    newlines = []
    for i, (fid, marks) in enumerate(zip(ids, kw["paired_lines_lst"], strict=True)):
        in_block = int(fid) // 1000 == 39
        if in_block:
            report["target_block_frames"].append(int(fid))
        keep = clear(gb["pts2d"][i], i)
        if in_block:
            keep &= ~np.isclose(gb["pts3d"][i][:,1], 34., rtol=0, atol=1e-6)
        report["excluded_global"] += int((~keep).sum())
        for k in gb:
            kept[k].append(np.asarray(gb[k][i])[keep])
        subset = {}
        for label, m in marks.items():
            keep = clear(m["2d_pts"], i)
            if in_block and label == "Side line bottom":
                keep[:] = False
            report["excluded_lines"] += int((~keep).sum())
            if keep.any():
                if keep.all():
                    subset[label] = m
                else:
                    item = dict(m)
                    for key in ("2d_pts", "independent_span_px", "paint_sigma_px", "paint_contrast"):
                        if key in m:
                            item[key] = np.asarray(m[key])[keep]
                    subset[label] = item
        newlines.append(subset)
    pairs = {}
    for (i, j), (p, q) in kw["loc_matching_dict"].items():
        keep = clear(p, i) & clear(q, j)
        report["excluded_sift_matches"] += int((~keep).sum())
        if keep.any():
            pairs[i,j] = p[keep], q[keep]
    kw.update(gb_matching_dict=kept, paired_lines_lst=newlines, loc_matching_dict=pairs)
    return cache


def json_default(item):
    if isinstance(item, np.ndarray):
        return item.tolist()
    if isinstance(item, np.generic):
        return item.item()
    if isinstance(item, Path):
        return str(item)
    raise TypeError(str(type(item)))


def write_fit(out, ids, params_by_frame, Ks, Ws, Ds, metadata):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    frames = [dict(frame_id=int(fid), K=K, w2c=W, dist_coeffs=D, camera_params=p)
              for fid, K, W, D, p in zip(ids, Ks, Ws, Ds, params_by_frame, strict=True)]
    if len({r["frame_id"] for r in frames}) != 52 or not all(
            np.isfinite(r[k]).all() for r in frames for k in ("K", "w2c", "dist_coeffs", "camera_params")):
        raise ValueError("Missing frame or nonfinite solution.")
    np.save(out / "refined_frames.npy", np.array(frames, dtype=object))
    (out / "model.json").write_text(json.dumps(metadata, ensure_ascii=False, default=json_default,
                                               allow_nan=False, indent=2), encoding="utf-8")
    return metadata


def solve_cache(cache, output_dir, metadata, *, fixed_columns=(), max_nfev=100):
    prob = OfflineProblem(cache)
    z0, convert, _ = nodal_distortion(prob)
    free = np.ones(len(z0), dtype=bool)
    free[np.asarray(fixed_columns, int)] = False
    def state(value):
        full = z0.copy()
        full[free] = value
        return convert(full)
    def residual(value):
        return prob.residual(state(value))
    t0 = perf_counter()
    fit = least_squares(residual, z0[free], method="trf", tr_solver="lsmr", jac_sparsity=prob.pattern[:,free],
                        x_scale="jac", max_nfev=max_nfev, tr_options=dict(atol=1e-10, btol=1e-10, maxiter=500))
    solve_seconds = perf_counter() - t0
    if not fit.success:
        raise RuntimeError(fit.message)
    params, tripod, poly, (Ks, Ws, Ds) = prob.cameras_at(state(fit.x))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "refined_result.npz", frame_ids=prob.frame_ids, camera_params=params,
             tripod_params=tripod, distort_params=poly)
    report = dict(metadata)
    report.update(solve_seconds=solve_seconds, nfev=fit.nfev, cost=fit.cost, optimality=fit.optimality,
                  termination=fit.message, block_costs={k: float(.5 * np.sum(fit.fun[prob.labels == k] ** 2))
                                                       for k in np.unique(prob.labels)},
                  heldout_audit=cache["heldout_audit"], tripod_params=tripod, distort_params=poly)
    return write_fit(out, prob.frame_ids, params, Ks, Ws, Ds, report)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("condition", choices=("full", "held"))
    args = p.parse_args()
    result = solve_cache(load_cache(args.condition), DEST / "control/nominal" / args.condition,
                         dict(family="control", tag="nominal", width_m=68., condition=args.condition))
    print(result["cost"], result["heldout_audit"])
