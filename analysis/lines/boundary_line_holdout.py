"""Score fixed ground markings after removing their image evidence from reserve time blocks."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.optimize import least_squares

from analysis.lines.run_lower_refit import TARGETS
from joinestimate.solver.problem import OfflineProblem, nodal_distortion
from analysis.lines.straight_projection_errors import ProjectedSegment


def freeze(data, path):
    import cv2
    from analysis.lines.lower_line_transects import read_stripe
    old = data / "joint_refine_result_lower_v3/validation/reserve_sites.json"
    sites = [dict(frame=r["fid"], label=r["label"], x=r["x"], y=r["y"], source="previous_seven",
                  image_sha256=r["source_sha256"]) for r in json.loads(old.read_text(encoding="utf-8"))]
    for fid, x, seed in [(151645, 1116, 990), (39934, 648, 1015), (48999, 384, 959)]:
        img = data / "warmup_frames" / f"{fid:05d}.png"
        rgb = cv2.cvtColor(cv2.imread(str(img)), cv2.COLOR_BGR2RGB)
        scans = np.array([read_stripe(rgb, x + dx, seed) for dx in (-3, -1, 0, 1, 3)])
        y = float(np.median(scans[:, 0]))
        if np.ptp(scans[:, 0]) > 2 or abs(y - np.median(scans[:, 1])) > 1:
            raise ValueError(f"Ambiguous reserve paint at {fid} x={x}")
        sites.append(dict(frame=fid, label="Side line bottom", x=x, y=y, source="additional_three",
                          image_sha256=hashlib.sha256(img.read_bytes()).hexdigest()))
    protocol = dict(sites=sites, time_block="frame // 1000", radius_px=40,
                    reference="3 new sites selected on unmarked RGB before scoring, plus V3's 7 reserve sites.",
                    masking="All target line samples and all globals on the near touchline and near penalty edges "
                            "removed across tested time blocks, plus all training observations within radius of sites.",
                    guard="A proposed production change may worsen neither equal-frame reserve set by more than 0.50 px. "
                          "Report individual frames and use the corner CV decision as a separate condition.")
    blob = json.dumps(protocol, indent=2, allow_nan=False).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != blob:
        raise ValueError("Reserve definition changed.")
    path.write_bytes(blob)


def evaluate(data, experiment, sites):
    base = data / "joint_refine_result_lower_v3"
    root = data / "joint_refine_result_corners_v4"
    fitted = base if experiment == "baseline" else root / "experiments" / experiment
    cache = np.load(fitted / "analysis/solver_benchmark/problem.npy", allow_pickle=True).item()
    kw = dict(cache["estimate_kwargs"])
    ids = cache["frame_ids"]
    blocks = {r["frame"] // 1000 for r in sites}
    erased = dict(global_points=0, sift_pairs_of_points=0, line_points=0)
    groups = {i: np.array([[r["x"], r["y"]] for r in sites if r["frame"] == fid]).reshape(-1, 2)
              for i, fid in enumerate(ids)}
    def clear(points, i):
        return (np.linalg.norm(np.asarray(points)[:, None, :] - groups[i][None, :, :], axis=2) > 40).all(axis=1)
    gb = kw["gb_matching_dict"]
    retain = {k: [] for k in gb}
    for i, fid in enumerate(ids):
        keep = clear(gb["pts2d"][i], i)
        if fid // 1000 in blocks:
            # Remove *all* annotated near-side global anchors on these lines,
            # including near corners, not just the 37 improved dual-arm pixels.
            world = np.asarray(gb["pts3d"][i])
            on_sideline = np.isclose(world[:, 1], 34., atol=1e-6)
            on_near_penalty = (np.abs(world[:, 0]) >= 36.-1e-6) & np.isclose(world[:, 1], 20.16, atol=1e-6)
            keep &= ~(on_sideline | on_near_penalty)
        for k in gb:
            retain[k].append(np.asarray(gb[k][i])[keep])
        erased["global_points"] += int((~keep).sum())
    kw["gb_matching_dict"] = retain
    pairs = {}
    for (i, j), (p, q) in kw["loc_matching_dict"].items():
        keep = clear(p, i) & clear(q, j)
        erased["sift_pairs_of_points"] += int((~keep).sum())
        if keep.any():
            pairs[i, j] = (p[keep], q[keep])
    kw["loc_matching_dict"] = pairs
    geometry, frames = {}, []
    for i, (fid, marks) in enumerate(zip(ids, kw["paired_lines_lst"], strict=True)):
        subset = {}
        for label, m in marks.items():
            pts = m["2d_pts"]
            if label in TARGETS:
                geometry[label] = m["3d_line"]
            keep = clear(pts, i)
            if fid // 1000 in blocks and label in TARGETS:
                keep[:] = False
            erased["line_points"] += int((~keep).sum())
            if keep.any():
                subset[label] = dict(m, **{"2d_pts": pts[keep]})
        frames.append(subset)
    kw["paired_lines_lst"] = frames
    fixed = not kw["update_tripod_params"]
    kw["update_tripod_params"] = True
    problem = OfflineProblem(dict(cache, estimate_kwargs=kw))
    z0, convert, _ = nodal_distortion(problem)
    active = np.ones(len(z0), dtype=bool)
    if fixed:
        active[problem.camera.size:problem.camera.size + problem.tripod.size] = False
    def state(z):
        trial = z0.copy()
        trial[active] = z
        return convert(trial)
    result = least_squares(lambda z: problem.residual(state(z)), z0[active], jac_sparsity=problem.pattern[:, active],
                           method="trf", tr_solver="lsmr", x_scale="jac", max_nfev=100,
                           tr_options=dict(atol=1.e-10, btol=1.e-10, maxiter=500))
    if not result.success:
        raise RuntimeError(result.message)
    K, W, D = problem.cameras_at(state(result.x))[-1]
    errors = []
    for row in sites:
        i = ids.index(row["frame"])
        seg = ProjectedSegment(dict(K=K[i], w2c=W[i], dist_coeffs=D[i]), geometry[row["label"]])
        errors.append(dict(row, distance_px=seg.nearest([row["x"], row["y"]])["dist_px"]))
    stats = {}
    for source in sorted({r["source"] for r in errors}):
        subset = [r for r in errors if r["source"] == source]
        by_frame = {int(fid): float(np.mean([r["distance_px"] for r in subset if r["frame"] == fid]))
                    for fid in sorted({r["frame"] for r in subset})}
        stats[source] = dict(by_frame=by_frame, equal_frame_px=float(np.mean(list(by_frame.values()))))
    info = dict(mode=experiment, removed=erased, held_blocks=sorted(blocks), rows=errors, scores=stats,
                nfev=result.nfev, termination=result.message)
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("D:/work_data/virtualAds_data"))
    p.add_argument("--mode", required=True, choices=("freeze", "baseline", "corners", "soft", "corners_soft", "fixed", "corners_fixed", "corners_x2"))
    p.add_argument("--sites", required=True, type=Path)
    args = p.parse_args()
    if args.mode == "freeze":
        freeze(args.data, args.sites)
        raise SystemExit
    sites = json.loads(args.sites.read_text(encoding="utf-8"))["sites"]
    scores = evaluate(args.data, args.mode, sites)
    out = args.sites.parent / (args.mode + ".json")
    out.write_text(json.dumps(scores, indent=2, allow_nan=False), encoding="utf-8")
    print(scores["mode"], scores["scores"], flush=True)
