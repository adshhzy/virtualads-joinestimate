"""Rerun the production LM from V2's exact observations and initial state, with circle pixels only."""
import argparse
import hashlib
import importlib.util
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

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
import joint_refine_estimate as entry
import utils
from joinestimate.solver.calibration_cache import input_fingerprint
from joinestimate.solver.problem import residual_row_structure
from joinestimate.solver.calibration_cache import ESTIMATOR_FILES


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identical(x, y):
    if isinstance(x, dict):
        assert list(x) == list(y), "Observation keys/order changed"
        for key in x:
            identical(x[key], y[key])
    elif isinstance(x, (list, tuple)):
        assert type(x) is type(y) and len(x) == len(y)
        for xx, yy in zip(x, y):
            identical(xx, yy)
    else:
        a, b = np.asarray(x), np.asarray(y)
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--out", type=Path)
    opt = p.parse_args()
    data = opt.data.resolve()
    old = (opt.baseline or data / "joint_refine_result_circle_v2").resolve()
    out = (opt.out or data / "joint_refine_result_circle_normal").resolve()
    if out == old or out in old.parents or old in out.parents or (out / "refined_frames.npy").exists():
        raise ValueError("Choose a new output directory; an existing calibration is never overwritten")
    record = out / "run_record"
    snapshot = record / "fitted_source"
    snapshot.mkdir(parents=True, exist_ok=True)
    for name in ESTIMATOR_FILES:
        if (PROJECT / name).is_file():
            (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(PROJECT / name, snapshot / name)
    source_hash = input_fingerprint(data)
    assert input_fingerprint(data, snapshot) == source_hash
    key_files = ("refined_frames.npy", "refined_result.npz", "summary.json", "analysis/solver_benchmark/problem.npy")
    old_hashes = {x: digest(old / x) for x in key_files}
    base = np.load(old / key_files[-1], allow_pickle=True).item()
    assert base["fingerprint"] == input_fingerprint(data, old / "run_record/fitted_source")
    frozen = base["estimate_kwargs"]
    active = dict(frozen, circle_residual="image_normal")
    _, labels = residual_row_structure(frozen)
    keys = ["camera_params", "tripod_params", "distort_params"]
    initial = np.concatenate([frozen[k + "_init"].ravel() for k in keys])
    with np.load(old / "refined_result.npz") as params:
        v2 = np.concatenate([params[k].ravel() for k in keys])
    spec = importlib.util.spec_from_file_location("frozen_v2_loss", old / "run_record/fitted_source/utils.py")
    old_utils = importlib.util.module_from_spec(spec)
    with patch.object(sys, "path", [str(old / "run_record/fitted_source"), *sys.path]):
        spec.loader.exec_module(old_utils)
    ignore = {"max_nfev", "online", "verbose"}
    loss_args = {k: v for k, v in frozen.items() if k not in ignore}

    def common_check(x):
        legacy = old_utils.loss_func_offline(x, **loss_args)
        pixels = utils.loss_func_offline(x, **loss_args, circle_residual="image_normal")
        assert legacy.shape == pixels.shape == labels.shape
        np.testing.assert_array_equal(legacy[labels != "arc"], pixels[labels != "arc"])
        assert np.isfinite(pixels).all()
        arc = pixels[labels == "arc"]
        return dict(identical_nonarc_rows=int((labels != "arc").sum()), circle_rows=len(arc),
                    pixel_arc_mae=float(abs(arc).mean()), pixel_arc_rms=float(np.sqrt(np.mean(arc*arc))),
                    pixel_objective_cost=float(pixels @ pixels / 2))

    report = dict(baseline_sha256=old_hashes, fingerprint=source_hash, frames=len(base["frame_ids"]),
                  objective="signed distorted-image normal distance; 1 residual unit per native pixel",
                  initializer="unchanged original V2 initial values; not the fitted V2 parameters",
                  numpy=np.__version__, scipy=scipy.__version__)
    load_data, real_lm = entry.load_warmup_data, utils.least_squares
    actual_ids = []

    def collect(*a, **kw):
        rows = load_data(*a, **kw)
        actual_ids.extend(int(row["index"]) for row in rows)
        return rows

    def fit(**reconstructed):
        assert actual_ids == list(base["frame_ids"])
        assert reconstructed.pop("lower_residual", "ground") == "ground"
        assert set(reconstructed) == set(active) and reconstructed["circle_residual"] == "image_normal"
        # Check exactly what enters the LM (diagnostic-only LSD support arrays are not energy terms).
        for k in ("resolution", "gb_matching_dict", "loc_matching_dict", "camera_params_init",
                  "tripod_params_init", "update_camera_params", "update_tripod_params", "update_distort_params",
                  "max_nfev", "verbose", "online", "line_points_total_weights"):
            identical(reconstructed[k], frozen[k])
        np.testing.assert_allclose(reconstructed["distort_params_init"], frozen["distort_params_init"],
                                   rtol=0, atol=2.e-15)
        for prev, new in zip(frozen["paired_lines_lst"], reconstructed["paired_lines_lst"], strict=True):
            assert list(prev) == list(new)
            for name, m in prev.items():
                kind = "3d_circle" if "circle" in name else "3d_line"
                identical(m["2d_pts"], new[name]["2d_pts"])
                identical(m[kind], new[name][kind])
        cache = out / key_files[-1]
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, dict(fingerprint=source_hash, frame_ids=actual_ids, estimate_kwargs=active))
        report["identical_data"] = dict(global_observations=int((labels == "global").sum() // 2),
                                       sift_pairs=len(frozen["loc_matching_dict"]),
                                       sift_matches=int((labels == "local").sum() // 4),
                                       straight_points=int((labels == "straight").sum()),
                                       circle_points=int((labels == "arc").sum()))
        report["initial"] = common_check(initial)
        report["baseline_fit"] = common_check(v2)
        print("Frozen input validation:", report["identical_data"], report["baseline_fit"], flush=True)
        (record / "validated_inputs.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return utils.estimate(**active)

    def measure(fun, x0, *a, **kw):
        start = last = time.perf_counter()
        calls = 0
        def timed(x, *args, **kwargs):
            nonlocal calls, last
            calls += 1
            v = fun(x, *args, **kwargs)
            if time.perf_counter() - last > 30:
                last = time.perf_counter()
                print(f"LM {last-start:.0f}s: {calls} residual evaluations", flush=True)
            return v
        if kw["method"] != "lm":
            raise ValueError("Expected the unchanged dense production LM")
        sol = real_lm(timed, x0, *a, **kw)
        report.update(solve_seconds=time.perf_counter()-start, method=kw["method"], nfev=sol.nfev,
                      actual_residual_calls=calls, success=bool(sol.success), message=sol.message,
                      optimality=sol.optimality, cost=float(sol.cost), final=common_check(sol.x))
        np.testing.assert_allclose(report["final"]["pixel_objective_cost"], sol.cost, rtol=1e-12)
        (record / "run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol

    argv = [entry.__file__, "--data_dir", str(data/"warmup_frames_dir"), "--frame_dir", str(data/"warmup_frames"),
            "--tripod_path", str(data/"tripod_params_checkpoint2.npy"), "--update_distort",
            "--circle_residual", "image_normal", "--lower_sampling", "legacy", "--out_dir", str(out)]
    with patch.object(sys, "argv", argv), patch.object(entry, "load_warmup_data", collect), \
         patch.object(entry, "estimate", fit), patch.object(utils, "least_squares", measure):
        entry.main()
    assert {x: digest(old / x) for x in key_files} == old_hashes
    print("Results:", out, flush=True)


if __name__ == "__main__":
    main()
