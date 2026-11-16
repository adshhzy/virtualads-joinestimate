"""Validate the per-evaluation camera cache against the preserved production code.

No optimization is run and no saved calibration is replaced. Complete weighted
residuals and grouped numerical Jacobians are compared, including shared pitch
geometry, nodal lens coordinates, near-line scales, and SIFT scales.
"""
import argparse
import difflib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter
from unittest.mock import patch

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
import cv2
import numpy as np
import scipy
from scipy.optimize._numdiff import approx_derivative
from analysis.performance.profile_cached_solver import SavedObjective
from joinestimate.solver.problem import nodal_distortion
from joinestimate.solver.shared_pitch_width import file_digest
import utils


def legacy_module(path):
    spec = importlib.util.spec_from_file_location("camera_cache_reference_utils", path)
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, "path", [str(path.parent), *sys.path]):
        spec.loader.exec_module(module)
    return module


class ModuleObjective:
    def __init__(self, obj, module):
        self.obj, self.module = obj, module
        self.calls = 0

    def __call__(self, z):
        self.calls += 1
        self.obj.geometry.set_dimensions(z[-2], z[-1])
        params = self.obj.convert(z[:self.obj.camera_size])
        return self.module.loss_func_offline(params, **self.obj.problem.kwargs) * self.obj.scale


def parse_count(fn, z):
    module = fn.module
    original = module.parse_params
    calls = 0
    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)
    with patch.object(module, "parse_params", counted):
        fn(z)
    return calls


def compare_state(obj, original, optimized, name, z):
    old = original(z)
    new = optimized(z)
    np.testing.assert_array_equal(new, old)
    before = original.calls, optimized.calls
    start = perf_counter()
    old_jac = approx_derivative(original, z, method="2-point", f0=old,
                                sparsity=(obj.pattern, obj.groups))
    original_jac_seconds = perf_counter() - start
    start = perf_counter()
    new_jac = approx_derivative(optimized, z, method="2-point", f0=new,
                                sparsity=(obj.pattern, obj.groups))
    optimized_jac_seconds = perf_counter() - start
    np.testing.assert_array_equal(new_jac.indptr, old_jac.indptr)
    np.testing.assert_array_equal(new_jac.indices, old_jac.indices)
    np.testing.assert_array_equal(new_jac.data, old_jac.data)
    # Restoring z also exercises resetting the cache after grouped perturbations.
    np.testing.assert_array_equal(optimized(z), original(z))
    result = dict(state=name, residual_count=len(old), residual_exact_equal=True,
                  residual_max_abs_difference=float(np.max(np.abs(new-old))),
                  weighted_cost=.5*float(old@old),
                  jacobian_exact_equal=True, jacobian_nnz=old_jac.nnz,
                  jacobian_max_abs_difference=float(np.max(np.abs(new_jac.data-old_jac.data))),
                  original_jacobian_seconds=original_jac_seconds,
                  optimized_jacobian_seconds=optimized_jac_seconds,
                  jacobian_original_residual_calls=original.calls-before[0]-1,
                  jacobian_optimized_residual_calls=optimized.calls-before[1]-1)
    print(json.dumps(result), flush=True)
    return result


def interleaved_benchmark(original, optimized, z, repetitions):
    rows = []
    # Exclude first-use import/cache effects; numerical results were already checked.
    original(z)
    optimized(z)
    for iteration in range(repetitions):
        row = {}
        order = (("original", original), ("optimized", optimized))
        if iteration % 2:
            order = order[::-1]
        for name, objective in order:
            start = perf_counter()
            objective(z)
            row[name] = perf_counter() - start
        rows.append(row)
    medians = {name: statistics.median(row[name] for row in rows)
               for name in ("original", "optimized")}
    return dict(interleaved_pairs=rows, original_median_s=medians["original"],
                optimized_median_s=medians["optimized"],
                speedup=medians["original"]/medians["optimized"],
                time_reduction_fraction=1-medians["optimized"]/medians["original"],
                original_parse_calls=parse_count(original,z),
                optimized_parse_calls=parse_count(optimized,z))


def validate_case(root, case, stage, reference, out, repetitions):
    obj = SavedObjective(root/case/stage)
    original, optimized = ModuleObjective(obj,reference), ModuleObjective(obj,utils)
    initial, _, _ = nodal_distortion(obj.problem)
    initial = np.r_[initial, obj.report["width_start_m"], obj.report["length_start_m"]]
    rng = np.random.default_rng(20261110)
    ptz = obj.z.copy()
    ptz[:obj.problem.camera.size] += (rng.normal(size=obj.problem.camera.shape)*[.0008,.002,.0015]).ravel()
    shared = obj.z.copy()
    camera_end = obj.problem.camera.size
    shared[camera_end:camera_end+4] += [.35,-.4,.2,.03]
    shared[camera_end+4:obj.camera_size] += [.001,-.0015,.002,-.0005]
    shared[-2:] += [.3,-.6]
    states = [("initial",initial),("final",obj.z),("perturbed_per_frame_ptz",ptz),
              ("perturbed_shared_tripod_lens_width_length",shared)]
    validations = [compare_state(obj,original,optimized,name,z) for name,z in states]
    np.testing.assert_allclose(validations[1]["weighted_cost"],obj.report["cost"],rtol=1e-10,atol=1e-5)
    timings = interleaved_benchmark(original,optimized,obj.z,repetitions)
    result = dict(case=case,stage=stage,validations=validations,final_state_benchmark=timings,
                  reported_cost=obj.report["cost"],
                  numpy=np.__version__,numpy_file=np.__file__,scipy=scipy.__version__,opencv=cv2.__version__,
                  sparse_color_groups=int(obj.groups.max()+1),
                  note="Exact equality includes all weighted residual rows and every stored sparse Jacobian element. No fit was run.")
    folder=out/case/stage
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"validation.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(dict(case=case,stage=stage,benchmark=timings)),flush=True)
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("D:/work_data/virtualAds_data/joint_refine_result_cached_sift"))
    parser.add_argument("--out",type=Path,default=Path("D:/work_data/virtualAds_data/runtime_optimization/solver_validation"))
    parser.add_argument("--repetitions",type=int,default=15)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    reference_path=args.root/"run_record/utils.py"
    reference=legacy_module(reference_path)
    reference_hash=file_digest(reference_path)
    for case in ("raw_original","mount_plus"):
        for stage in ("stage1","stage2"):
            report=json.loads((args.root/case/stage/"model.json").read_text())
            assert report["solver_sources_sha256"]["utils.py"]==reference_hash
    diff="".join(difflib.unified_diff(inspect.getsource(reference.loss_func_offline).splitlines(True),
                                    inspect.getsource(utils.loss_func_offline).splitlines(True),
                                    fromfile="preserved/loss_func_offline",tofile="optimized/loss_func_offline"))
    (args.out/"loss_func_offline.diff").write_text(diff,encoding="utf-8")
    results=[validate_case(args.root,case,stage,reference,args.out,args.repetitions)
             for case in ("raw_original","mount_plus") for stage in ("stage1","stage2")]
    report=dict(reference_utils=str(reference_path),reference_sha256=reference_hash,
                optimized_sha256=file_digest(Path(utils.__file__)),
                threads={name:os.environ.get(name) for name in
                         ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")},
                results=results,
                limitations=["Final-state microbenchmarks are not complete optimization timings.",
                             "No model, loss, weight, parameter, sparsity or calibrated output was changed."])
    (args.out/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
