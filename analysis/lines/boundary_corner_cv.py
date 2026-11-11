"""Grouped, leave-corner-neighborhood-out comparison of six boundary calibrations."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.optimize import least_squares

from joinestimate.solver.problem import OfflineProblem, nodal_distortion
from analysis.solver_benchmark import save_json
import joint_refine_estimate as entry
import utils
from joinestimate.solver.corner_constraints import make_tripod_prior, read_corner_readings, replace_corner_observations
from analysis.lines.validate_lower_line_modes import references, mean_by_group, digest
from analysis.circle.center_circle_metrics import PhysicalCircle
from analysis.lines.straight_projection_errors import ProjectedSegment


FOLDS = ((14, 39, 55), (8, 13, 38, 65), (11, 12, 52, 56, 60, 152, 153))
MODES = ("baseline", "corners", "soft", "corners_soft", "fixed", "corners_fixed")
SENSITIVITY = "corners_x2"
LIMITS = dict(global_px=.15, sift_px=.02, circle_px=.50, lower_previous_31_px=.50, lower_direct_13_px=.50)
MIN_GAIN = .50
RADIUS = 40.
BASE = "joint_refine_result_lower_v3"
CACHE = "analysis/solver_benchmark/problem.npy"
CORNERS = "geometry/corner_readings.csv"


def freeze(data, out):
    rows = read_corner_readings(data / BASE / CORNERS)
    assert len(rows) == 37 and len({r["frame"] for r in rows}) == 31
    buckets = [b for group in FOLDS for b in group]
    assert len(set(buckets)) == len(buckets) and set(buckets) == {r["frame"] // 1000 for r in rows}
    folds = []
    for fold in FOLDS:
        held = [r for r in rows if r["frame"] // 1000 in fold]
        folds.append(dict(buckets=list(fold), frames=sorted({r["frame"] for r in held}),
                          family_counts=dict(Counter(r["marking"] for r in held))))
    cfg = dict(folds=folds, raw_corner_sha256=digest(data / BASE / CORNERS),
               cache_sha256=digest(data / BASE / CACHE), checks_sha256=references(data)[2],
               exclusion_radius_px=RADIUS, min_pooled_point_mean_gain_px=MIN_GAIN,
               min_folds_strictly_improved=2, sanity_mean_fold_max_delta_px=LIMITS,
               primary="Held Euclidean corner error, pooled across all 37 readings, in native pixels.",
               guard_scope="All folds use identical retained input observations for each mode; "
                           "standard globals exclude all 37 reviewed IDs at their individual frames. "
                           "SIFT uses all retained matches. Circle uses the three frozen multi-point arcs, "
                           "lower uses the 31 supported sites and 13 direct sites, equal frame/label means.",
               selection="Lowest primary error among passing challengers, otherwise baseline; "
                         "best challenger also shown without eligibility filtering.",
               exclusion="Remove held frame/ID matches even if displaced. Remove all globals, SIFT matches "
                         "(either endpoint), and marking samples within a 40 px open disk about held paint. "
                         "Keep the original V3 global coordinates on training frames for controls; "
                         "replace only training readings in corner arms. Keep all 52 camera states.",
               tripod_prior=dict(sigma_m=[.5, .5, .25], sigma_deg=.15, weight_px=10.),
               fixed="Mask four tripod columns at the V3 checkpoint. Keep the zero-valued roll penalty.",
               modes=list(MODES), cores=[29, 30, 31])
    out.mkdir(parents=True, exist_ok=True)
    path = out / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise ValueError("Existing protocol differs; use a new output directory.")
    save_json(path, cfg)


def freeze_sensitivity(out):
    supplement = dict(mode=SENSITIVITY, main_protocol_sha256=digest(out / "protocol.json"),
                      multiplier="Training reviewed global anchors only: information x2, residual x sqrt(2).",
                      tripod="Free", selection="Apply the primary protocol unchanged; report both selections.")
    path = out / "sensitivity_protocol.json"
    if path.exists() and json.loads(path.read_text()) != supplement:
        raise ValueError("Sensitivity protocol differs from the saved file.")
    save_json(path, supplement)


def filter_inputs(saved, rows, fold, use_corners, double=False):
    kwargs = dict(saved["estimate_kwargs"])
    ids = list(saved["frame_ids"])
    held = [r for r in rows if r["frame"] // 1000 in FOLDS[fold]]
    train = [r for r in rows if r["frame"] // 1000 not in FOLDS[fold]]
    by_frame = defaultdict(list)
    for row in held:
        by_frame[row["frame"]].append(row)
    reviewed = {(r["frame"], r["key_id"]) for r in rows}

    def outside(index, points):
        xy = np.asarray(points)
        sites = by_frame.get(ids[index])
        if not sites:
            return np.ones(len(xy), dtype=bool)
        distance = np.linalg.norm(xy[:, None, :] - np.stack([r["paint"] for r in sites]), axis=2)
        return distance.min(axis=1) >= RADIUS

    globals_in = kwargs["gb_matching_dict"]
    options = {"information_multiplier": 2.} if double else {}
    globals_fit = replace_corner_observations(globals_in, ids, train, kwargs["resolution"],
                                               **options) if use_corners else globals_in
    fit = {key: [] for key in globals_fit}
    common = {key: [] for key in globals_in}
    removed = Counter()
    for i, fid in enumerate(ids):
        keys = np.asarray(globals_in["kpidx"][i]).ravel()
        keep = outside(i, globals_in["pts2d"][i]) & ~np.isin(keys, [r["key_id"] for r in by_frame.get(fid, ())])
        same = keep & np.array([(fid, int(k)) not in reviewed for k in keys])
        removed["global"] += int((~keep).sum())
        for key in globals_fit:
            fit[key].append(np.asarray(globals_fit[key][i])[keep])
        for key in globals_in:
            common[key].append(np.asarray(globals_in[key][i])[same])
    if double:
        weighted = sum(np.count_nonzero(w != 1) for w in fit["observation_weights"])
        assert weighted == len(train)
    kwargs["gb_matching_dict"] = fit
    local = {}
    for (i, j), (a, b) in kwargs["loc_matching_dict"].items():
        keep = outside(i, a) & outside(j, b)
        removed["sift"] += int((~keep).sum())
        if keep.any():
            local[i, j] = (a[keep], b[keep])
    kwargs["loc_matching_dict"] = local
    lines = []
    for i, frame in enumerate(kwargs["paired_lines_lst"]):
        current = {}
        for label, item in frame.items():
            pts = item["2d_pts"]
            keep = outside(i, pts)
            removed["markings"] += int((~keep).sum())
            if keep.any():
                filtered = dict(item, **{"2d_pts": pts[keep]})
                for key in ("independent_span_px", "paint_sigma_px", "paint_contrast"):
                    if key in filtered:
                        filtered[key] = np.asarray(filtered[key])[keep]
                current[label] = filtered
        lines.append(current)
    kwargs["paired_lines_lst"] = lines
    return kwargs, held, train, common, dict(removed)


def pin(core):
    library = ctypes.WinDLL("kernel32", use_last_error=True)
    library.GetCurrentProcess.restype = ctypes.c_void_p
    library.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    if not library.SetProcessAffinityMask(library.GetCurrentProcess(), 1 << core):
        raise ctypes.WinError(ctypes.get_last_error())


def score(problem, params, common, held, saved, data):
    _, tripod, _, (ks, poses, lenses) = problem.cameras_at(params)
    cameras = {fid: dict(K=k, w2c=w, dist_coeffs=d) for fid, k, w, d in
               zip(problem.frame_ids, ks, poses, lenses, strict=True)}
    corners = []
    for r in held:
        i = problem.frame_ids.index(r["frame"])
        xy = utils.project(r["target"][None, :], ks[i], poses[i], lenses[i])[0]
        corners.append(dict(frame=r["frame"], key_id=r["key_id"], marking=r["marking"],
                            paint=r["paint"].tolist(), projected=xy.tolist(),
                            error_px=float(np.linalg.norm(xy - r["paint"]))))
    readings, arcs, _ = references(data)
    circle = []
    for (fid, key), sites in arcs.items():
        curve = PhysicalCircle(cameras[fid], np.zeros(3), 9.15)
        circle.extend(dict(frame=fid, key=key, distance_px=abs(curve.nearest(site)[0])) for site in sites)
    geometry = {label: item["3d_line"] for frame in saved["estimate_kwargs"]["paired_lines_lst"]
                for label, item in frame.items() if "3d_line" in item}
    lower = []
    for r in readings:
        curve = ProjectedSegment(cameras[r["frame"]], geometry[r["label"]])
        lower.append(dict(**r, distance_px=curve.nearest(r["xy"])["dist_px"]))
    assert len(arcs) == 3 and len(circle) == 12 and len(lower) == 44
    guard = dict(global_px=float(utils.compute_reprojection_error(ks, poses, lenses, common["pts3d"], common["pts2d"])),
                 sift_px=float(entry.loc_reproj_error(problem.kwargs["loc_matching_dict"], ks, poses, lenses,
                                                      rotation_only=True)),
                 circle_px=mean_by_group(circle, ("frame", "key"))["equal_group_mean"])
    for source in ("previous_31", "direct_13"):
        guard["lower_" + source + "_px"] = mean_by_group(
            [r for r in lower if r["source"] == source], ("frame", "label"))["equal_group_mean"]
    return dict(corners=corners, circle=circle, lower=lower, guard=guard, tripod=tripod.tolist())


def fit_one(data, out, fold, mode):
    saved = np.load(data / BASE / CACHE, allow_pickle=True).item()
    rows = read_corner_readings(data / BASE / CORNERS)
    kwargs, held, train, common, removed = filter_inputs(saved, rows, fold, "corners" in mode, mode == SENSITIVITY)
    checkpoint = np.load(data / "tripod_params_checkpoint2.npy")
    np.testing.assert_array_equal(kwargs["tripod_params_init"], checkpoint)
    if "soft" in mode:
        kwargs["tripod_prior"] = make_tripod_prior(checkpoint, (.5, .5, .25), .15, 10.)
    problem = OfflineProblem(dict(saved, estimate_kwargs=kwargs))
    z0, convert, _ = nodal_distortion(problem)
    active = np.ones(len(z0), dtype=bool)
    if "fixed" in mode:
        active[problem.camera.size:problem.camera.size + problem.tripod.size] = False
        assert not np.any(problem.residual(problem.x0)[problem.labels == "roll"])

    def to_state(z):
        state = z0.copy()
        state[active] = z
        return convert(state)

    start = perf_counter()
    fit = least_squares(lambda z: problem.residual(to_state(z)), z0[active],
                        jac_sparsity=problem.pattern[:, active], method="trf", tr_solver="lsmr",
                        x_scale="jac", max_nfev=100, tr_options=dict(atol=1.e-10, btol=1.e-10, maxiter=500))
    if not fit.success:
        raise RuntimeError(fit.message)
    params = to_state(fit.x)
    report = score(problem, params, common, held, saved, data)
    report.update(mode=mode, fold=fold, removed=removed, train_readings=len(train), held_readings=len(held),
                  common_globals=sum(map(len, common["pts2d"])),
                  common_sift=sum(len(a) for a, _ in kwargs["loc_matching_dict"].values()),
                  seconds=perf_counter() - start, nfev=fit.nfev, optimality=fit.optimality,
                  cost=fit.cost, termination=fit.message, core=29 + fold)
    save_json(out / f"{mode}_fold{fold}.json", report)
    print(f"fold {fold} {mode} finished in {report['seconds']:.1f}s, {fit.nfev} evaluations", flush=True)


def summarize(out, sensitivity=False):
    stats = {}
    modes = (*MODES, SENSITIVITY) if sensitivity else MODES
    for mode in modes:
        folds = [json.loads((out / f"{mode}_fold{i}.json").read_text()) for i in range(3)]
        points = [p for fold in folds for p in fold["corners"]]
        assert len({(r["frame"], r["key_id"]) for r in points}) == len(points) == 37
        def mean(points):
            return float(np.mean([p["error_px"] for p in points]))
        families = sorted({p["marking"] for p in points})
        stats[mode] = dict(pooled_px=mean(points), fold_px=[mean(f["corners"]) for f in folds],
                           family_px={k: mean([p for p in points if p["marking"] == k]) for k in families},
                           guard={k: float(np.mean([f["guard"][k] for f in folds])) for k in LIMITS})
    baseline = stats["baseline"]
    for mode, result in stats.items():
        result["gain_px"] = baseline["pooled_px"] - result["pooled_px"]
        result["fold_gain_px"] = (np.array(baseline["fold_px"]) - result["fold_px"]).tolist()
        result["guard_delta_px"] = {k: result["guard"][k] - baseline["guard"][k] for k in LIMITS}
        result["checks"] = dict(pooled_gain=result["gain_px"] >= MIN_GAIN,
                                majority_folds=sum(x > 0 for x in result["fold_gain_px"]) >= 2,
                                **{k: value <= LIMITS[k] for k, value in result["guard_delta_px"].items()})
        result["eligible"] = mode != "baseline" and all(result["checks"].values())
    ranking = sorted(modes[1:], key=lambda m: stats[m]["pooled_px"])
    report = dict(selected=next((m for m in ranking if stats[m]["eligible"]), "baseline"),
                  best_challenger=ranking[0], results=stats, group_count=14,
                  family_counts=dict(Counter(p["marking"] for p in points)))
    save_json(out / ("sensitivity_summary.json" if sensitivity else "summary.json"), report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("D:/work_data/virtualAds_data"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fold", type=int, choices=range(3))
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--sensitivity", action="store_true", help="Run or summarize only the supplemental corner weight.")
    args = parser.parse_args()
    out = args.out or args.data / "joint_refine_result_corners_v4/validation"
    if args.summarize:
        print(json.dumps(summarize(out, args.sensitivity), indent=2))
    elif args.fold is not None:
        pin(29 + args.fold)
        for mode in ((SENSITIVITY,) if args.sensitivity else MODES):
            print(f"Starting {mode} fold {args.fold}", flush=True)
            fit_one(args.data, out, args.fold, mode)
    else:
        freeze(args.data, out)
        if args.sensitivity:
            freeze_sensitivity(out)
        def run_fold(fold):
            prefix = "sensitivity_" if args.sensitivity else ""
            extra = ["--sensitivity"] if args.sensitivity else []
            with (out / f"{prefix}fold{fold}.log").open("w", encoding="utf-8") as log:
                subprocess.run([sys.executable, "-m", "analysis.lines.boundary_corner_cv",
                                "--data", str(args.data.resolve()), "--out", str(out.resolve()),
                                "--fold", str(fold), *extra], cwd=Path(__file__).resolve().parents[2],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(run_fold, range(3)))
        print(json.dumps(summarize(out, args.sensitivity), indent=2))


if __name__ == "__main__":
    main()
