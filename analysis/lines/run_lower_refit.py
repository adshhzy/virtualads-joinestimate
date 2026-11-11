"""Prepare or fit a 52-frame calibration and verify the exact data used by lower-line validation."""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import scipy

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
import joint_refine_estimate as entry
import utils
from joinestimate.solver.calibration_cache import CACHE_PATH, ESTIMATOR_FILES, input_fingerprint
from analysis.circle.refit_circle_normal import identical
from joinestimate.solver.problem import OfflineProblem, nodal_distortion

TARGETS = {"Side line bottom", "Big rect. left bottom", "Big rect. right bottom"}


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def verify(base, candidate):
    old, new = [p["estimate_kwargs"] for p in (base, candidate)]
    assert base["frame_ids"] == candidate["frame_ids"] and new["circle_residual"] == old["circle_residual"] == "image_normal"
    ignored = {"lower_residual", "paired_lines_lst", "distort_params_init"}
    assert set(old)-ignored == set(new)-ignored
    for k in set(old)-ignored:
        identical(old[k], new[k])
    np.testing.assert_allclose(old["distort_params_init"], new["distort_params_init"], atol=2e-15, rtol=0)
    counts = {"arc": 0, "other_straight": 0, "lower_previous": 0, "lower_new": 0}
    for om, nm in zip(old["paired_lines_lst"], new["paired_lines_lst"], strict=True):
        assert om.keys()-TARGETS == nm.keys()-TARGETS
        for label in om.keys()-TARGETS:
            kind = "3d_circle" if label == "Middle circle" else "3d_line"
            identical(om[label][kind], nm[label][kind])
            identical(om[label]["2d_pts"], nm[label]["2d_pts"])
            counts["arc" if label == "Middle circle" else "other_straight"] += len(om[label]["2d_pts"])
        for marks, k in ((om, "lower_previous"), (nm, "lower_new")):
            counts[k] += sum(len(marks[label]["2d_pts"]) for label in marks.keys() & TARGETS)
    counts["global_points"] = sum(map(len, new["gb_matching_dict"]["pts3d"]))
    counts["sift_pairs"] = len(new["loc_matching_dict"])
    counts["sift_matches"] = sum(len(x) for x, _ in new["loc_matching_dict"].values())
    assert (counts["arc"], counts["other_straight"], counts["lower_previous"], counts["global_points"],
            counts["sift_pairs"], counts["sift_matches"]) == (220, 471, 339, 823, 92, 7429)
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "fit"])
    p.add_argument("--data", type=Path, default=Path("D:/work_data/virtualAds_data"))
    p.add_argument("--out", type=Path)
    p.add_argument("--lower-residual", choices=["ground", "weighted_normal", "unit_normal"], default="ground")
    p.add_argument("--solver", choices=["lm", "sparse_trf"], default="lm")
    args = p.parse_args()
    data = args.data.resolve()
    old = data/"joint_refine_result_circle_normal"
    out = (args.out or data/"joint_refine_result_lower_v3").resolve()
    if out == old or (out/"refined_frames.npy").exists():
        raise ValueError("Use a new directory to preserve existing calibrations.")
    record = out/"run_record"
    record.mkdir(parents=True, exist_ok=True)
    base = np.load(old/CACHE_PATH, allow_pickle=True).item()
    protected = [old/CACHE_PATH, old/"refined_frames.npy", old/"refined_result.npz", old/"summary.json",
                 old/"straight_line_review/points.csv", old/"lower_line_diagnosis/raw_transects/transects.csv",
                 old/"holdout/manifest.json", old/"holdout/arc_manifest.json"]
    hashes = {str(path.relative_to(old)):sha(path) for path in protected}
    prepared = record/"prepared_problem.npy"
    fit = args.mode == "fit"
    previous = np.load(prepared, allow_pickle=True).item() if fit else None
    if fit and (previous["fingerprint"] != input_fingerprint(data) or previous["lower_sampling"] != "coherent"):
        raise ValueError("Calibration inputs or source changed after preparation. Prepare the observations again.")
    history = {}
    real_lm = utils.least_squares

    def measured_lm(function, x0, *a, **kw):
        candidate = np.load(out/CACHE_PATH, allow_pickle=True).item()
        history.update(counts=verify(base, candidate), fingerprint=candidate["fingerprint"])
        assert candidate["fingerprint"] == previous["fingerprint"] == input_fingerprint(data)
        same = dict(candidate["estimate_kwargs"])
        assert same.pop("lower_residual") == args.lower_residual
        prior = dict(previous["estimate_kwargs"])
        prior.pop("lower_residual")
        identical(prior, same)
        assert kw.get("method") == "lm"
        start = last = time.perf_counter()
        calls = 0
        def counted(x, *ar, **kwa):
            nonlocal calls, last
            value = function(x, *ar, **kwa)
            calls += 1
            if time.perf_counter()-last > 30:
                last = time.perf_counter()
                print(f"LM {last-start:.0f}s, {calls} residual evaluations", flush=True)
            return value
        if args.solver == "lm":
            result = real_lm(counted, x0, *a, **kw)
        else:
            problem = OfflineProblem(candidate)
            z0, convert, _ = nodal_distortion(problem)
            np.testing.assert_allclose(convert(z0), x0, atol=1e-13, rtol=1e-13)
            objective_args = kw["args"]
            result = real_lm(lambda z: counted(convert(z), *objective_args), z0, method="trf",
                             jac_sparsity=problem.pattern, tr_solver="lsmr", x_scale="jac",
                             max_nfev=kw["max_nfev"], tr_options=dict(atol=1.e-10, btol=1.e-10, maxiter=500))
            result.x = convert(result.x)
            residual = function(result.x, *objective_args)
            np.testing.assert_allclose(.5 * (residual @ residual), result.cost, rtol=1.e-10)
        history.update(solve_seconds=time.perf_counter()-start, residual_calls=calls, nfev=result.nfev,
                       success=bool(result.success), termination=result.message, cost=float(result.cost),
                       optimality=float(result.optimality), method=args.solver, lower_residual=args.lower_residual)
        if not result.success:
            raise RuntimeError(result.message)
        return result

    argv = [entry.__file__, "--data_dir", str(data/"warmup_frames_dir"), "--frame_dir", str(data/"warmup_frames"),
            "--match_result", str(data/"warmup_matching_result/match_result.npy"),
            "--tripod_path", str(data/"tripod_params_checkpoint2.npy"), "--update_distort",
            "--circle_residual", "image_normal", "--lower_sampling", "coherent", "--lower_residual", args.lower_residual,
            "--save_solver_cache", "--out_dir", str(out)]
    if not fit:
        argv.append("--prepare_only")
    with ExitStack() as context:
        context.enter_context(patch.object(sys, "argv", argv))
        context.enter_context(patch.object(utils, "least_squares", measured_lm))
        if fit:
            # Replay the exact validated measurements through the production CLI and writer.
            # The data fingerprint includes the 52 source images, warmup files and estimator.
            expected = iter(previous["estimate_kwargs"]["paired_lines_lst"])
            def cached_line_measurements(*unused):
                return next(expected)
            context.enter_context(patch.object(entry, "SoccerLSD", return_value=cached_line_measurements))
        entry.main()
        if fit and next(expected, None) is not None:
            raise ValueError("Unused frame observations after refit")
    candidate = np.load(out/CACHE_PATH, allow_pickle=True).item()
    counts = verify(base, candidate)
    snapshot = record/"fitted_source"
    snapshot.mkdir(exist_ok=True)
    for name in ESTIMATOR_FILES:
        (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT/name, snapshot/name)
    assert candidate["fingerprint"] == input_fingerprint(data, snapshot)
    assert hashes == {str(path.relative_to(old)):sha(path) for path in protected}
    if not fit:
        shutil.copyfile(out/CACHE_PATH, prepared)
    history.update(counts=counts, baseline_and_reference_sha256=hashes, solver_cache_sha256=sha(out/CACHE_PATH),
                   numpy=np.__version__, scipy=scipy.__version__)
    (record/("run.json" if fit else "input_audit.json")).write_text(json.dumps(history, indent=2),encoding="utf-8")
    print(counts, flush=True)


if __name__ == "__main__":
    main()
