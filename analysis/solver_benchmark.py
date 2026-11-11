"""Compare dense and sparse SciPy solvers on the production offline residual."""

import argparse
import json
import os
import sys
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import numpy as np
import scipy
from scipy.optimize import least_squares
from scipy.optimize._numdiff import approx_derivative, group_columns

PROJECT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(PROJECT))
import joint_refine_estimate as entry
import utils
from joinestimate.solver.calibration_cache import input_fingerprint
from joinestimate.solver.problem import OfflineProblem, nodal_distortion
from joinestimate.solver.problem import active_parameter_columns as active_parameter_columns
from joinestimate.solver.problem import residual_row_structure as residual_row_structure


def prepare_problem(data, out):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "problem.npy"
    fingerprint = input_fingerprint(data)
    if path.exists():
        saved = np.load(path, allow_pickle=True).item()
        if saved["fingerprint"] == fingerprint:
            return saved

    saved = {"fingerprint": fingerprint, "lower_sampling": "coherent"}
    saved["frame_ids"] = [
        int(np.load(p, allow_pickle=True).item()["index"])
        for p in sorted((data / "warmup_frames_dir").glob("*.npy"))
    ]
    # Capture the exact observations/initialization at the public call boundary.
    # The production CLI stops here, before it can write calibration outputs.
    class InputsCaptured(Exception):
        pass

    def capture(**kwargs):
        saved["estimate_kwargs"] = kwargs
        raise InputsCaptured()

    argv = [
        entry.__file__, "--data_dir", str(data / "warmup_frames_dir"),
        "--frame_dir", str(data / "warmup_frames"),
        "--match_result", str(data / "warmup_matching_result" / "match_result.npy"),
        "--tripod_path", str(data / "tripod_params_checkpoint2.npy"),
        "--out_dir", str(out), "--update_distort",
    ]
    with patch.object(sys, "argv", argv), patch.object(entry, "estimate", capture):
        try:
            entry.main()
        except InputsCaptured:
            pass
    if "estimate_kwargs" not in saved:
        raise ValueError("The main entry point did not prepare its observations.")
    with NamedTemporaryFile(dir=out, suffix=".npy", delete=False) as stage:
        stage_path = Path(stage.name)
    try:
        np.save(stage_path, saved)
        os.replace(stage_path, path)
    finally:
        stage_path.unlink(missing_ok=True)
    return saved


def signed_ground_line_distance(start, end, points):
    # All straight markings and unprojected observation points lie on z=0.
    # The signed perpendicular distance has the same square as its 3D norm.
    dx, dy = np.asarray(end)[:2] - np.asarray(start)[:2]
    return (dx * (points[:, 1] - start[1]) - dy * (points[:, 0] - start[0])) / np.hypot(dx, dy)


def finite_difference_audit(problem):
    start = time.perf_counter()
    dense = approx_derivative(problem.residual, problem.x0, method="2-point")
    sparse = approx_derivative(problem.residual, problem.x0, method="2-point", sparsity=problem.pattern)
    difference = dense - sparse.toarray()
    return {
        "elapsed_s": time.perf_counter() - start,
        "dense_vs_grouped_max_abs": float(np.max(np.abs(difference))),
        "dense_vs_grouped_relative_frobenius": float(np.linalg.norm(difference) / np.linalg.norm(dense)),
        "largest_nonzero_outside_pattern": float(np.max(np.abs(dense[~problem.pattern.toarray()]))),
    }


def signed_audit(problem, x):
    original = problem.residual(x)
    with patch.object(utils, "batch_point_line_distance_3d", signed_ground_line_distance):
        signed = problem.residual(x)
    return {
        "max_abs_magnitude_change": float(np.max(np.abs(np.abs(original) - np.abs(signed)))),
        "least_squares_cost_delta": float(.5 * (signed @ signed - original @ original)),
    }


def compare_params(problem, x, reference):
    cam, tripod, distort, (Ks, _, dcs) = problem.cameras_at(x)
    refcam, reftripod, refdistort, (refKs, _, refdcs) = problem.cameras_at(reference)
    difference = np.rad2deg(cam - refcam)
    return {
        "camera_deg_rms_by_fovy_pan_tilt": np.sqrt(np.mean(difference**2, axis=0)).tolist(),
        "camera_deg_max_abs_by_fovy_pan_tilt": np.max(np.abs(difference), axis=0).tolist(),
        "tripod_difference": (tripod - reftripod).tolist(),
        "distortion_coefficient_difference": (distort - refdistort).tolist(),
        "max_abs_focal_difference_px": float(max(abs(K[0,0] - ref[0,0]) for K, ref in zip(Ks, refKs))),
        "max_abs_k1_difference": float(np.max(np.abs(np.array(dcs) - np.array(refdcs)))),
    }


def run(problem, variant, max_nfev):
    sparse = variant != "lm"
    signed = variant.startswith("trf_signed")
    double_observations = variant == "trf_fp64"
    if signed:
        for frame in problem.kwargs.get("paired_lines_lst") or ():
            for label, observation in frame.items():
                if "circle" not in label and not np.allclose(np.asarray(observation["3d_line"])[:, 2], 0.):
                    raise ValueError("Signed planar distances require all straight-line endpoints on z=0.")
    options = {}
    if sparse:
        # Scaling the columns also equilibrates the LSMR subproblem. The
        # monomial distortion coefficients are highly correlated on these views.
        options = dict(jac_sparsity=problem.pattern, tr_solver="lsmr", x_scale="jac",
                       tr_options=dict(atol=1.e-10, btol=1.e-10, maxiter=3*problem.x0.size))
    problem.calls, problem.eval_seconds = 0, 0.
    z0, evaluate, nodes = problem.x0, problem.residual, None
    if variant == "trf_signed_nodes":
        z0, to_original, nodes = nodal_distortion(problem)

        def evaluate(z):
            return problem.residual(to_original(z))

    print(f"Starting {variant} on {problem.pattern.shape} Jacobian", flush=True)
    with ExitStack() as scope:
        if signed:
            scope.enter_context(patch.object(utils, "batch_point_line_distance_3d", signed_ground_line_distance))
        if double_observations and problem.kwargs.get("paired_lines_lst") is not None:
            # Keep the observations exactly as sampled, but avoid rounding
            # OpenCV's undistortion output to float32 during finite differences.
            lines = [{name: dict(item, **{"2d_pts": np.asarray(item["2d_pts"], dtype=np.float64)})
                      for name, item in frame.items()} for frame in problem.kwargs["paired_lines_lst"]]
            scope.enter_context(patch.dict(problem.kwargs, {"paired_lines_lst": lines}))
        start = time.perf_counter()
        result = least_squares(evaluate, z0, method="trf" if sparse else "lm",
                               max_nfev=max_nfev, **options)
        seconds = time.perf_counter() - start
    x = result.x if nodes is None else to_original(result.x)
    report = {
        "variant": variant, "wall_s": seconds, "residual_wall_s": problem.eval_seconds,
        "residual_calls": problem.calls, "nfev": result.nfev, "njev": result.njev,
        "solver_reported_cost": float(result.cost), "optimality": float(result.optimality),
        "success": bool(result.success), "status": result.status, "message": result.message,
        "metrics": problem.metrics(x),
    }
    if signed:
        report["signed_equivalence_final"] = signed_audit(problem, x)
    if nodes is not None:
        report["distortion_interpolation_nodes"] = nodes.tolist()
        report["initial_parameter_max_abs_difference"] = float(np.max(np.abs(to_original(z0)-problem.x0)))
    if double_observations:
        report["original_minus_float64_final_cost"] = report["metrics"]["total_cost"] - float(result.cost)
    return report, x


def save_json(path, obj):
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stage:
        stage_path = Path(stage.name)
        json.dump(obj, stage, indent=2, ensure_ascii=False)
        stage.write("\n")
    try:
        os.replace(stage_path, path)
    finally:
        stage_path.unlink(missing_ok=True)


def conditioning_report(problem, reference, out):
    """Inspect curvature and frame parameters along the LM to nodal-TRF comparison."""
    alternative = np.load(out / "trf_signed_nodes_params.npy")
    _, _, _, (Ks, _, dcs) = problem.cameras_at(alternative)
    _, _, _, (ref_Ks, _, ref_dcs) = problem.cameras_at(reference)
    k1_difference = (np.asarray(dcs) - np.asarray(ref_dcs))[:, 0]
    index = int(np.argmax(np.abs(k1_difference)))
    # Remove first-order effects of the other parameters before inspecting
    # the four-column distortion block. Column normalization removes units.
    J = approx_derivative(problem.residual, alternative, method="2-point", sparsity=problem.pattern).toarray()
    common = J[:, :-problem.distortion.size]
    distortion = J[:, -problem.distortion.size:]
    nuisance = np.linalg.lstsq(common, distortion, rcond=None)[0]
    profiled = distortion - common @ nuisance
    _, _, nodes = nodal_distortion(problem)
    at_nodes = profiled @ np.linalg.inv(np.vander(nodes))

    def singular_values(matrix):
        return np.linalg.svd(matrix / np.linalg.norm(matrix, axis=0), compute_uv=False).tolist()

    report = {
        "profiled_column_normalized_singular_values_monomial": singular_values(profiled),
        "profiled_column_normalized_singular_values_nodal": singular_values(at_nodes),
        "max_k1_frame_id": problem.frame_ids[index],
        "max_k1_frame_lm_focal_px": float(ref_Ks[index][0, 0]),
        "max_k1_frame_nodes_focal_px": float(Ks[index][0, 0]),
        "max_k1_frame_lm_k1": float(ref_dcs[index][0]),
        "max_k1_frame_nodes_k1": float(dcs[index][0]),
        "optimizer_parameter_path": [],
    }
    for fraction in (0., .25, .5, .75, 1.):
        residual = problem.residual(reference + fraction * (alternative - reference))
        report["optimizer_parameter_path"].append(dict(fraction=fraction, cost=float(.5*(residual @ residual))))
    save_json(out / "conditioning_diagnostics.json", report)


def straight_precision_probe(problem, out):
    """Measure undistorted-coordinate FD accuracy, keeping the measured pixels fixed."""
    step, central_step = 1.e-7, 1.e-5
    Ks, _, dcs = problem.cameras_at(problem.x0)[3]
    report = {}
    for dtype in (np.float32, np.float64):
        derivative, reference = [], []
        for K, dc, frame in zip(Ks, dcs, problem.kwargs["paired_lines_lst"]):
            for name, line in frame.items():
                if "circle" in name:
                    continue
                points = np.asarray(line["2d_pts"], dtype=dtype)
                points64 = points.astype(np.float64)
                perturbation = np.zeros_like(dc)
                perturbation[0] = step
                baseline = utils.undistort_2d_points(points, K, dc).astype(np.float64)
                perturbed = utils.undistort_2d_points(points, K, dc + perturbation).astype(np.float64)
                derivative.append(((perturbed - baseline) / step).ravel())
                perturbation[0] = central_step
                plus = utils.undistort_2d_points(points64, K, dc + perturbation)
                minus = utils.undistort_2d_points(points64, K, dc - perturbation)
                reference.append(((plus-minus)/(2 * central_step)).ravel())
        actual, expected = np.concatenate(derivative), np.concatenate(reference)
        report[np.dtype(dtype).name] = {
            "n": actual.size, "exact_zero": int(np.count_nonzero(actual == 0)),
            "relative_rms_derivative_difference_to_central64": float(
                np.linalg.norm(actual-expected)/np.linalg.norm(expected)),
        }
    save_json(out / "pixel_precision_probe.json", dict(k1_step=step, reference=dict(dtype="float64",
                                                      central_step=central_step), results=report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--variants", nargs="+", choices=["lm", "trf", "trf_signed", "trf_signed_nodes", "trf_fp64"],
                        default=["lm", "trf", "trf_signed"])
    parser.add_argument("--max-nfev", type=int, default=300)
    parser.add_argument("--verify-pattern", action="store_true")
    parser.add_argument("--conditioning-report-only", action="store_true",
                        help="Inspect a completed trf_signed_nodes run without solving again.")
    args = parser.parse_args()
    data = args.data.resolve()
    out = args.output or data / "joint_refine_result" / "analysis" / "solver_benchmark"
    saved = prepare_problem(data, out)
    problem = OfflineProblem(saved)
    reference_npz = np.load(data / "joint_refine_result" / "refined_result.npz")
    if reference_npz["frame_ids"].tolist() != problem.frame_ids:
        raise ValueError("The production result and input frames are not in the same order.")
    reference = np.concatenate([reference_npz[k].ravel() for k in ("camera_params", "tripod_params", "distort_params")])[problem.active]
    if args.conditioning_report_only:
        conditioning_report(problem, reference, out)
        straight_precision_probe(problem, out)
        return
    colors = group_columns(problem.pattern)
    summary = {
        "fingerprint": saved["fingerprint"], "numpy": np.__version__, "scipy": scipy.__version__,
        "python": sys.version.split()[0], "opencv": entry.cv2.__version__,
        "thread_environment": {name: os.environ.get(name) for name in
                               ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "frame_count": len(problem.frame_ids), "pair_count": len(problem.kwargs["loc_matching_dict"]),
        "rows_by_group": dict(Counter(problem.labels)), "jac_shape": list(problem.pattern.shape),
        "jac_nonzeros": problem.pattern.nnz, "finite_difference_groups": int(colors.max()+1),
        "max_nfev": args.max_nfev, "initial": problem.metrics(problem.x0), "production": problem.metrics(reference),
        "signed_equivalence_initial": signed_audit(problem, problem.x0),
    }
    if args.verify_pattern:
        summary["finite_difference_audit"] = finite_difference_audit(problem)
    elif (out / "setup.json").exists():
        previous = json.loads((out / "setup.json").read_text(encoding="utf-8"))
        if previous["fingerprint"] == saved["fingerprint"] and previous["numpy"] == np.__version__:
            if "finite_difference_audit" in previous:
                summary["finite_difference_audit"] = previous["finite_difference_audit"]
    save_json(out / "setup.json", summary)
    for variant in args.variants:
        report, x = run(problem, variant, args.max_nfev)
        report["vs_production_params"] = compare_params(problem, x, reference)
        np.save(out / f"{variant}_params.npy", x)
        save_json(out / f"{variant}.json", report)
        print(json.dumps({key: report[key] for key in ("variant","wall_s","residual_calls","nfev","njev","optimality","message")}), flush=True)


if __name__ == "__main__":
    main()
