"""Replay V3's measured lines through the production entry and fit one full boundary experiment."""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from unittest.mock import patch

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy
from scipy.optimize import least_squares

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
import joint_refine_estimate as entry
import utils
from joinestimate.solver.calibration_cache import CACHE_PATH, ESTIMATOR_FILES, input_fingerprint
from analysis.circle.refit_circle_normal import digest, identical
from joinestimate.solver.problem import OfflineProblem, nodal_distortion


def run(args):
    data, out = args.data.resolve(), args.out.resolve()
    base = data / "joint_refine_result_lower_v3"
    if out == base or base in out.parents or (out / "refined_frames.npy").exists():
        raise ValueError("Choose a fresh directory outside the reference calibration.")
    begin = time.perf_counter()
    original = np.load(base / CACHE_PATH, allow_pickle=True).item()
    recorded = json.loads((base / "run_record/run.json").read_text(encoding="utf-8"))
    if digest(base / CACHE_PATH) != recorded["solver_cache_sha256"]:
        raise ValueError("V3 cached measurements changed since publication.")
    if input_fingerprint(data, base / "run_record/fitted_source") != original["fingerprint"]:
        raise ValueError("Raw inputs differ from V3.")
    measurements = iter(original["estimate_kwargs"]["paired_lines_lst"])
    record = out / "run_record"
    snapshot = record / "fitted_source"
    snapshot.mkdir(parents=True, exist_ok=True)
    corner_path = base / "geometry/corner_readings.csv"
    if args.corners:
        shutil.copyfile(corner_path, record / "corner_readings.csv")
    elif args.corner_information != 1:
        raise ValueError("--corner-information requires --corners.")

    report = dict(baseline=str(base), frame_count=len(original["frame_ids"]),
                  use_corners=args.corners, tripod=args.tripod, solver="sparse_trf_nodal",
                  baseline_cache_sha256=digest(base / CACHE_PATH),
                  corner_sha256=digest(corner_path) if args.corners else None,
                  numpy=np.__version__, scipy=scipy.__version__)

    def sparse_fit(residual, x0, **options):
        cache = np.load(out / CACHE_PATH, allow_pickle=True).item()
        old = original["estimate_kwargs"]
        new = cache["estimate_kwargs"]
        assert original["frame_ids"] == cache["frame_ids"] and cache["lower_sampling"] == original["lower_sampling"]
        exceptions = {"distort_params_init", "update_tripod_params", "gb_matching_dict", "tripod_prior"}
        assert set(old) - exceptions == set(new) - exceptions
        for k in set(old) - exceptions:
            identical(old[k], new[k])
        np.testing.assert_allclose(new["distort_params_init"], old["distort_params_init"], atol=2e-15, rtol=0)
        expected = old["gb_matching_dict"]
        if args.corners:
            from joinestimate.solver.corner_constraints import read_corner_readings, replace_corner_observations
            rows = read_corner_readings(record / "corner_readings.csv")
            if args.corner_information == 1.:
                expected = replace_corner_observations(expected, cache["frame_ids"], rows)
            else:
                expected = replace_corner_observations(expected, cache["frame_ids"], rows,
                                                       information_multiplier=args.corner_information)
            report["corners_replaced"] = len(rows)
        else:
            report["corners_replaced"] = 0
        identical(new["gb_matching_dict"], expected)
        assert (new.get("tripod_prior") is not None) == (args.tripod == "soft")
        assert new["update_tripod_params"] == (args.tripod != "fixed")
        # OfflineProblem stores the whole state. Project both state and Jacobian onto
        # the free columns, while the production residual consumes only active slots.
        full = dict(cache, estimate_kwargs=dict(new, update_tripod_params=True))
        problem = OfflineProblem(full)
        z0, convert, _ = nodal_distortion(problem)
        active = np.ones(len(z0), dtype=bool)
        active_rows = np.ones(len(problem.labels), dtype=bool)
        if args.tripod == "fixed":
            active[problem.camera.size:problem.camera.size + problem.tripod.size] = False
            active_rows = problem.labels != "roll"  # Production omits its constant roll penalty.
        np.testing.assert_allclose(convert(z0)[active], x0, rtol=1e-13, atol=1e-13)
        def original_state(z):
            full_state = z0.copy()
            full_state[active] = z
            return convert(full_state)
        calls = 0
        def objective(z):
            nonlocal calls
            calls += 1
            return residual(original_state(z)[active], *options["args"])
        initial = objective(z0[active])
        np.testing.assert_array_equal(initial, problem.residual(convert(z0))[active_rows])
        start = time.perf_counter()
        solution = least_squares(objective, z0[active], method="trf", jac_sparsity=problem.pattern[active_rows][:, active],
                                 tr_solver="lsmr", x_scale="jac", max_nfev=100,
                                 tr_options=dict(atol=1e-10, btol=1e-10, maxiter=500))
        end = time.perf_counter()
        if not solution.success:
            raise RuntimeError(solution.message)
        full_state = original_state(solution.x)
        err = problem.residual(full_state)[active_rows]
        np.testing.assert_allclose(err, solution.fun, rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(0.5 * (err @ err), solution.cost, rtol=1e-10)
        report.update(solve_seconds=end-start, nfev=solution.nfev, residual_calls=calls,
                      cost=solution.cost, optimality=solution.optimality, termination=solution.message,
                      observations=dict(global_points=sum(map(len, new["gb_matching_dict"]["pts2d"])),
                                        sift_pairs=len(new["loc_matching_dict"]),
                                        sift_matches=sum(len(p) for p, _ in new["loc_matching_dict"].values()),
                                        white_line_points=sum(len(m["2d_pts"]) for frame in new["paired_lines_lst"]
                                                              for m in frame.values())))
        solution.x = full_state[active]
        return solution

    argv = [entry.__file__, "--data_dir", str(data / "warmup_frames_dir"), "--frame_dir", str(data / "warmup_frames"),
            "--match_result", str(data / "warmup_matching_result/match_result.npy"),
            "--tripod_path", str(data / "tripod_params_checkpoint2.npy"),
            "--update_distort", "--circle_residual", "image_normal", "--lower_sampling", "coherent",
            "--lower_residual", "ground", "--save_solver_cache", "--out_dir", str(out)]
    if args.corners:
        argv.extend(["--corner_readings", str(record / "corner_readings.csv")])
        if args.corner_information != 1.:
            argv.extend(["--corner_information_multiplier", str(args.corner_information)])
    report["corner_information_multiplier"] = args.corner_information
    if args.tripod == "soft":
        argv.extend(["--tripod_prior_sigma_m", *map(str, args.sigma_m), "--tripod_prior_sigma_deg",
                     str(args.sigma_deg), "--tripod_prior_weight_px", str(args.weight_px)])
    elif args.tripod == "fixed":
        argv.append("--fixed_tripod")
    with patch.object(sys, "argv", argv), patch.object(utils, "least_squares", sparse_fit), patch.object(
            entry, "SoccerLSD", return_value=lambda *unused: next(measurements)):
        entry.main()
    if next(measurements, None) is not None:
        raise ValueError("Unused cached frame observations.")
    for filename in ESTIMATOR_FILES:
        (snapshot / filename).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT / filename, snapshot / filename)
    cache = np.load(out / CACHE_PATH, allow_pickle=True).item()
    assert cache["fingerprint"] == input_fingerprint(data, snapshot)
    fitted = np.load(out / "refined_frames.npy", allow_pickle=True)
    assert [int(c["frame_id"]) for c in fitted] == list(cache["frame_ids"])
    report.update(entry_args=argv[1:], output_cache_sha256=digest(out / CACHE_PATH),
                  wall_seconds=time.perf_counter()-begin)
    (record / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("D:/work_data/virtualAds_data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--corners", action="store_true")
    parser.add_argument("--corner-information", type=float, default=1.)
    parser.add_argument("--tripod", choices=("free", "soft", "fixed"), default="free")
    parser.add_argument("--sigma-m", nargs=3, type=float, default=(.5, .5, .25))
    parser.add_argument("--sigma-deg", type=float, default=.15)
    parser.add_argument("--weight-px", type=float, default=10.)
    run(parser.parse_args())
