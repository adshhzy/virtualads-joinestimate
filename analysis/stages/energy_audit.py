"""Decompose the production offline objective without optimizing or rerunning LSD.

Requires the trusted problem.npy from solver_benchmark and the matching saved
refined_result.npz. All states use the same observations and model as the solve.
"""
import argparse
from collections import Counter, defaultdict
import cProfile
import hashlib
import json
import os
from pathlib import Path
import pstats
import sys
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import utils

cv2.setNumThreads(1)
torch.set_num_threads(1)


def describe(values):
    values = np.asarray(values, dtype=float).ravel()
    if not values.size:
        return {"n": 0}
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite observations or residuals")
    absolute = np.abs(values)
    quantiles = np.quantile(absolute, [0.5, 0.9, 0.95, 0.99])
    return {"n": values.size, "rms": float(np.sqrt(np.mean(values**2))),
            "mean": float(np.mean(values)), "mean_abs": float(np.mean(absolute)),
            **dict(zip(("abs_p50", "abs_p90", "abs_p95", "abs_p99"), quantiles.tolist())),
            "max_abs": float(np.max(absolute))}


def correlation(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 2 or min(np.std(a), np.std(b)) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def production_args(kwargs):
    import inspect
    parameters = inspect.signature(utils.loss_func_offline).parameters
    return {key: kwargs.get(key, arg.default) for key, arg in parameters.items() if key != "params"}


def packed(states, args):
    return np.concatenate([values.ravel() for key, values in states.items()
                           if args["update_" + key]])


def marking_observations(paired):
    for frame, frame_lines in enumerate(paired):
        for name, entry in frame_lines.items():
            arc = "circle" in name
            geometry = entry.get("3d_circle" if arc else "3d_line")
            pixels = entry.get("2d_pts")
            if geometry is not None and pixels is not None and len(pixels):
                yield frame, name, arc, np.asarray(pixels, dtype=np.float64), geometry


def split_objective(r, args, markings):
    """Follow the exact order loss_func_offline appends its arrays."""
    gb = args["gb_matching_dict"]
    ng = 2 * sum(len(p) for p in gb["pts2d"])
    offset = ng
    forward, reverse = [], []
    for a, _ in args["loc_matching_dict"].values():
        n = a.size
        forward.append(r[offset:offset+n].reshape(-1, 2))
        reverse.append(r[offset+n:offset+2*n].reshape(-1, 2))
        offset += 2*n
    segments = []
    for _, _, _, pts, _ in markings:
        segments.append(r[offset:offset+len(pts)])
        offset += len(pts)
    straight = [values for values, mark in zip(segments, markings) if not mark[2]]
    arcs = [values for values, mark in zip(segments, markings) if mark[2]]
    def joined(arrays):
        return np.concatenate(arrays) if arrays else np.empty(0)
    blocks = {"global": r[:ng], "local_forward": joined(forward).ravel(),
              "local_reverse": joined(reverse).ravel(), "straight": joined(straight),
              "arc": joined(arcs), "tripod_prior": r[offset:]}
    expected_reg = int(args["update_tripod_params"]) * (1 + int(args["tripod_params_init"].size >= 5))
    if len(blocks["tripod_prior"]) != expected_reg:
        raise ValueError("Residual layout mismatch")
    return blocks, segments


def block_energy(blocks):
    total = sum(float(v @ v / 2) for v in blocks.values())
    rows = {}
    for name, values in blocks.items():
        e = values**2 / 2
        cost = float(e.sum())
        count = int(np.ceil(0.01 * len(e)))
        top_share = float(np.partition(e, len(e)-count)[-count:].sum() / cost) if cost else None
        rows[name] = {**describe(values), "cost": cost, "cost_percent": 100*cost/total,
                      "top_1pct_scalars_fraction_of_block_cost": top_share}
    return {"cost": total, "scalar_count": sum(len(v) for v in blocks.values()), "blocks": rows}


def unit_bearings(uv, camera):
    K, w2c, dist = camera
    clean = utils.undistort_2d_points(uv, K, dist)
    rays = np.column_stack(((clean[:, 0]-K[0, 2])/K[0, 0],
                            (clean[:, 1]-K[1, 2])/K[1, 1], np.ones(len(clean))))
    rays = rays @ w2c[:3, :3]
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def signed_mark(uv, geometry, arc, camera):
    ground, valid = utils.unproject(uv, *camera, grounding=True)
    if arc:
        center, radius = geometry
        d = np.linalg.norm(ground - center, axis=1) - radius
    else:
        p0, p1 = np.asarray(geometry)
        if max(abs(p0[2]), abs(p1[2])) > 1e-8:
            raise ValueError("Signed ground-line diagnostic needs a planar marking")
        tangent = p1[:2] - p0[:2]
        normal = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
        d = (ground[:, :2] - p0[:2]) @ normal
    return d, valid


def geometry_report(args, states, blocks, segments, markings):
    cameras = [utils.parse_params(args["resolution"], cam, states["tripod_params"],
                                  states["distort_params"]) for cam in states["camera_params"]]
    angles = []
    for (i, j), (a, b) in args["loc_matching_dict"].items():
        u, v = unit_bearings(a, cameras[i]), unit_bearings(b, cameras[j])
        angles.extend(np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=1),
                                            np.sum(u * v, axis=1))))
    forward = np.linalg.norm(blocks["local_forward"].reshape(-1, 2), axis=1)
    reverse = np.linalg.norm(blocks["local_reverse"].reshape(-1, 2), axis=1)
    output = {"global_norm_px": describe(np.linalg.norm(blocks["global"].reshape(-1, 2), axis=1)),
              "forward_norm_px": describe(forward), "reverse_norm_px": describe(reverse),
              "forward_reverse_norm_pearson": correlation(forward, reverse),
              "one_angle_per_local_match_deg": describe(angles)}
    groups = defaultdict(lambda: defaultdict(list))
    invalid = Counter()
    for mark, actual in zip(markings, segments):
        i, name, arc, uv, geom = mark
        key = "arc" if arc else "straight"
        d, valid = signed_mark(uv, geom, arc, cameras[i])
        invalid[key] += int((~valid).sum())
        weight = (16 if arc else 8) * args["line_points_total_weights"]
        # The detector keeps some pixels as float32: utils then uses OpenCV's
        # float32 undistortion. Float64 here provides stable finite differences.
        expected = weight * (d if arc else np.abs(d))
        if not np.allclose(actual, expected, rtol=3e-4, atol=2e-4):
            raise ValueError(f"White-line residual mismatch for {name}: {np.max(np.abs(actual-expected))}")
        gradient = []
        for step in np.eye(2) * 0.25:
            d_plus, _ = signed_mark(uv + step, geom, arc, cameras[i])
            d_minus, _ = signed_mark(uv - step, geom, arc, cameras[i])
            gradient.append((d_plus-d_minus)/0.5)
        meters_per_pixel = np.hypot(*gradient)
        g = groups[key]
        g["signed_ground_m"].extend(d)
        g["meters_per_normal_pixel"].extend(meters_per_pixel)
        g["linearized_signed_normal_error_px"].extend(d/meters_per_pixel)
        g["weighted_units_per_normal_pixel"].extend(weight*meters_per_pixel)
        g["previous"].extend(d[:-1])
        g["next"].extend(d[1:])
        g["points_per_frame_marking"].append(len(uv))
    for key, values in groups.items():
        previous, following = values.pop("previous"), values.pop("next")
        output[key] = {field: describe(v) for field, v in values.items()}
        output[key]["adjacent_signed_sample_pearson"] = correlation(previous, following)
        output[key]["invalid_ground_intersections"] = invalid[key]
    return output


def redundancy(args, markings):
    local = args["loc_matching_dict"]
    endpoints = defaultdict(list)
    lens, degrees = [], Counter()
    for (i, j), (a, b) in local.items():
        lens.append(len(a))
        degrees.update([i, j])
        endpoints[i].extend(map(tuple, a))
        endpoints[j].extend(map(tuple, b))
    clusters = defaultdict(list)
    for _, name, _, uv, _ in markings:
        clusters[name].append(len(uv))
    total_points = sum(len(x) for x in endpoints.values())
    distinct = sum(len(set(x)) for x in endpoints.values())
    kpidx = args["gb_matching_dict"]["kpidx"]
    return {"local_edges": len(local), "local_matches": sum(lens), "matches_per_edge": describe(lens),
            "frame_degrees": describe([degrees[i] for i in range(len(kpidx))]),
            "reversed_edge_entries": sum((j, i) in local for i, j in local),
            "local_endpoint_observations": total_points, "distinct_frame_pixel_endpoints": distinct,
            "extra_endpoint_uses_across_pairs": total_points-distinct,
            "global_keypoints": sum(map(len, kpidx)), "duplicate_kpidx_within_frame":
                sum(len(k)-len(np.unique(k)) for k in kpidx),
            "landmark_weights_observed": sorted({float(w) for k in kpidx for w in utils.loss_weights[k]}),
            "marking_point_dtypes": dict(Counter(
                str(np.asarray(entry["2d_pts"]).dtype)
                for group in args["paired_lines_lst"] for entry in group.values()
                if entry.get("2d_pts") is not None and len(entry["2d_pts"])
            )),
            "markings": {key: {"frame_marking_clusters": len(counts), "samples": sum(counts)}
                         for key, counts in sorted(clusters.items())}}


def profile_residual(x, args, repeats):
    timings = []
    for _ in range(repeats):
        t = perf_counter()
        utils.loss_func_offline(x, **args)
        timings.append((perf_counter()-t)*1000)
    profile = cProfile.Profile()
    profile.runcall(utils.loss_func_offline, x, **args)
    rows = []
    for (filename, _, name), (_, count, self_s, cumulative, _) in pstats.Stats(profile).stats.items():
        rows.append({"function": f"{Path(filename).name}:{name}", "calls": count,
                     "self_ms": 1000*self_s, "inclusive_ms": 1000*cumulative})
    return {"unprofiled_ms": timings, "median_ms": float(np.median(timings)),
            "inclusive_top": sorted(rows, key=lambda r: -r["inclusive_ms"])[:16],
            "self_top": sorted(rows, key=lambda r: -r["self_ms"])[:12],
            "operation_counts": {r["function"]: r["calls"] for r in rows if
                r["function"].split(":", 1)[-1] in {"parse_params", "unproject", "project", "inv",
                                                    "undistort_2d_points", "batch_point_line_distance_3d"}}}


def conditioning(x, args, ids):
    labels = []
    if args["update_camera_params"]:
        labels.extend(f"{fid}.{name}" for fid in ids for name in ("fovy_rad", "pan_rad", "tilt_rad"))
    if args["update_tripod_params"]:
        labels.extend(("tripod_x_m", "tripod_y_m", "tripod_z_m", "roll_deg", "axis_offset_m")
                      [:args["tripod_params_init"].size])
    if args["update_distort_params"]:
        labels.extend(f"k{row+1}.power{len(coeffs)-i-1}" for row, coeffs in
                      enumerate(args["distort_params_init"]) for i in range(len(coeffs)))
    if len(labels) != len(x):
        raise ValueError("Unexpected parameter layout")
    r = utils.loss_func_offline(x, **args)
    jac = np.empty((len(r), len(x)), dtype=np.float64, order="F")
    for col in range(len(x)):
        h = 1e-6 * max(1, abs(x[col]))
        upper, lower = x.copy(), x.copy()
        upper[col] += h
        lower[col] -= h
        jac[:, col] = (utils.loss_func_offline(upper, **args)-utils.loss_func_offline(lower, **args))/(2*h)
    norm = np.linalg.norm(jac, axis=0)
    sv = np.linalg.svd(jac, compute_uv=False)
    active = norm > 0
    normalized = jac[:, active] / norm[active]
    normsv = np.linalg.svd(normalized, compute_uv=False)
    cosines = normalized.T @ normalized
    rows, cols = np.triu_indices_from(cosines, 1)
    nearest = np.argsort(-np.abs(cosines[rows, cols]))[:10]
    active_names = np.asarray(labels)[active]
    return {"method": "central finite differences, h=1e-6 * max(1, |parameter|), native units",
            "shape": list(jac.shape), "raw_singular_min": float(sv[-1]),
            "raw_singular_max": float(sv[0]), "condition_J_native": float(sv[0]/sv[-1]) if sv[-1] else None,
            "condition_J_unit_columns": float(normsv[0]/normsv[-1]) if normsv[-1] else None,
            "column_norms": dict(zip(labels, norm.tolist())),
            "highest_abs_cosine_of_active_columns": [
                {"a": str(active_names[rows[i]]), "b": str(active_names[cols[i]]),
                 "cos": float(cosines[rows[i], cols[i]])} for i in nearest]}


def main():
    default_dir = Path("D:/work_data/virtualAds_data/joint_refine_result")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=default_dir)
    parser.add_argument("--problem", type=Path, help="Cached problem.npy with production estimate_kwargs")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profile-repeats", type=int, default=5)
    parser.add_argument("--skip-jacobian", action="store_true")
    cli = parser.parse_args()
    problem_path = cli.problem or cli.result_dir / "analysis/solver_benchmark/problem.npy"
    output = cli.output or cli.result_dir / "analysis/energy_audit.json"
    result = np.load(cli.result_dir / "refined_result.npz")
    problem = np.load(problem_path, allow_pickle=True).item()
    ids = np.asarray(problem["frame_ids"])
    if not np.array_equal(ids, result["frame_ids"]):
        raise ValueError("Calibration and fixed observations have different frame ordering")
    args = production_args(problem["estimate_kwargs"])
    markings = list(marking_observations(args["paired_lines_lst"]))
    summary = json.loads((cli.result_dir/"summary.json").read_text(encoding="utf-8"))
    counts = Counter()
    for _, name, _, uv, _ in markings:
        counts[name] += len(uv)
    if dict(counts) != summary["white_lines"]["points_by_marking"]:
        raise ValueError("Detector cache counts differ from production")
    if len(args["loc_matching_dict"]) != summary["n_loc_pairs"] or args["line_points_total_weights"] != summary["white_lines"]["weight"]:
        raise ValueError("Matching edge count or line weight differs from production")
    state_keys = ("camera_params", "tripod_params", "distort_params")
    initial = {k: args[k+"_init"] for k in state_keys}
    final = {k: result[k] for k in state_keys}
    for k in ("tripod_params", "distort_params"):
        np.testing.assert_allclose(initial[k], result["init_"+k])
    with problem_path.open("rb") as source:
        problem_digest = hashlib.file_digest(source, "sha256").hexdigest()
    report = {"problem": str(problem_path), "problem_sha256": problem_digest,
              "runtime": {"python": sys.version, "numpy": np.__version__, "opencv": cv2.__version__,
                          "torch": str(torch.__version__), "blas_threads_requested": 1},
              "result": str(cli.result_dir), "frame_count": len(ids), "resolution": list(args["resolution"]),
              "units": {"global": "weighted pixel components; kpidx weights from loss_weights",
                        "local": "pixel components for both directions per correspondence",
                        "straight": "unsigned ground distance (m) times 8 * line_weight",
                        "arc": "signed radial ground distance (m) times 16 * line_weight",
                        "tripod_prior": "10 * max(abs(roll_deg) - 1, 0); axis-offset hinge only for 5-vector tripod"},
              "interpretation": {
                  "initial_state": "Model initialization with a common optical center, fitted k1 curve and "
                  "per-frame PTZ angles; the raw multi-center warmup poses give different before metrics.",
                  "normal_equivalent": "Signed world constraint divided by |d(constraint)/d(image pixel)|, "
                  "estimated at the observed pixel by central differences of +/-0.25 px. A first-order "
                  "image normal distance; far from the marking it need not equal the closest curve distance.",
                  "correlations": "Forward and reverse pixel errors share one correspondence. Nearby points "
                  "may reuse an image feature across edges. Samples on the same marking are derived from a "
                  "shared fitted polynomial or ellipse and should not be counted as independent detections.",
                  "possible_geometry": "A local match with shared center supplies one bearing agreement. Use "
                  "a 2D tangent-plane residual between unit world rays for smooth derivatives; whiten by "
                  "angular localization uncertainty (pixel uncertainty depends on intrinsics and distortion). "
                  "For lines/arcs, measure signed normal distance to the projected, distorted marking curve "
                  "within its supported segment. Tangential position along an unmarked stripe is unobserved.",
                  "possible_weighting": "Use r/sigma in a common measurement model. Robustify each whitened "
                  "2D observation norm, or each 1D line normal, with a scale from held-out/manual localization "
                  "errors. When assigning equal budget per fitted curve or per edge, divide residuals by "
                  "sqrt(samples in group); this changes influence and is not an independent-noise assumption. "
                  "For symmetric pixel diagnostics, 1/sqrt(2) per direction avoids doubling the nominal "
                  "cost. It does not remove their correlation. The reported data are training residuals.",
                  "jacobian": "Native units mix radians, degrees, metres and focal-polynomial coefficients. "
                  "The condition number and cosine estimates are local finite-difference diagnostics, sensitive "
                  "to step size and float32 undistortion of some straight-marking inputs.",
              },
              "weight_arguments": {key: args[key] for key in ("global_points_total_weights",
                                   "local_points_total_weights", "line_points_total_weights")},
              "observations": redundancy(args, markings), "states": {}}
    for label, states in (("initial", initial), ("final", final)):
        x = packed(states, args)
        r = utils.loss_func_offline(x, **args)
        blocks, segments = split_objective(r, args, markings)
        state_report = block_energy(blocks)
        np.testing.assert_allclose(state_report["cost"], np.dot(r, r)*0.5, rtol=1e-12)
        state_report["geometry"] = geometry_report(args, states, blocks, segments, markings)
        for name in ("global_points_total_weights", "local_points_total_weights"):
            changed = utils.loss_func_offline(x, **(args | {name: 0}))
            state_report[name+"_zero_max_delta"] = float(np.max(np.abs(changed-r)))
        zero_lines = utils.loss_func_offline(x, **(args | {"line_points_total_weights": 0}))
        state_report["zero_lines_cost"] = float(zero_lines @ zero_lines * 0.5)
        report["states"][label] = state_report
        print(f"{label}: {len(r)} scalars, cost {state_report['cost']:.4f}", flush=True)
    final_x = packed(final, args)
    report["profile_at_final"] = profile_residual(final_x, args, cli.profile_repeats)
    if not cli.skip_jacobian:
        report["conditioning_at_final"] = conditioning(final_x, args, ids)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
