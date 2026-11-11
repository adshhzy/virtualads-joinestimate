"""Read-only timings of the saved cached-SIFT solver objectives and sparse Jacobians.

This does not call least_squares or replace any fitted result. Timings are at the
saved final state, and are diagnostics rather than a rerun of the solve.
"""
import argparse
import cProfile
import csv
import json
import os
from pathlib import Path
import pstats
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
from scipy.optimize._numdiff import approx_derivative, group_columns
from scipy.sparse import csr_matrix, hstack

from joinestimate.solver.problem import OfflineProblem, nodal_distortion
from joinestimate.solver.shared_pitch_width import WidthGeometry, local_row_scales, file_digest
import utils


def timed_samples(fn, repetitions):
    values = []
    for _ in range(repetitions):
        start = perf_counter()
        fn()
        values.append(perf_counter() - start)
    return dict(samples_s=values, median_s=statistics.median(values),
                min_s=min(values), max_s=max(values), mean_s=statistics.mean(values))


class SavedObjective:
    def __init__(self, folder):
        self.folder = folder
        self.saved = np.load(folder / "analysis/solver_benchmark/problem.npy", allow_pickle=True).item()
        self.report = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        result = np.load(folder / "refined_result.npz")
        self.problem = OfflineProblem(self.saved)
        self.geometry = WidthGeometry(self.problem, self.report["length_start_m"], joint_length=True)
        self.geometry.set_dimensions(self.report["width_start_m"], self.report["length_start_m"])
        z0, self.convert, nodes = nodal_distortion(self.problem)
        self.camera_size = len(z0)
        polynomial = result["distort_params"]
        self.z = np.r_[result["camera_params"].ravel(), result["tripod_params"].ravel(),
                       (polynomial @ np.vander(nodes).T).ravel(),
                       result["pitch_width_m"], result["pitch_length_m"]]
        self.scale = np.ones(len(self.problem.labels))
        factors, self.histogram = local_row_scales(self.problem.kwargs["loc_matching_dict"],
                                                   self.saved["loc_residual_weights"])
        self.scale[self.problem.labels == "local"] = factors
        with (folder / "near_weights.csv").open(encoding="utf-8-sig", newline="") as fp:
            for row in csv.DictReader(fp):
                self.scale[int(row["residual_row"])] = float(row["residual_multiplier"])
        self.pattern = hstack((self.problem.pattern,
                               csr_matrix(self.geometry.width_rows[:, None]),
                               csr_matrix(self.geometry.length_rows[:, None])), format="csr")
        self.groups = group_columns(self.pattern)
        self.calls = 0

    def __call__(self, z):
        self.calls += 1
        self.geometry.set_dimensions(z[-2], z[-1])
        return self.problem.residual(self.convert(z[:self.camera_size])) * self.scale


def export_profile(profiler, folder, stem):
    profiler.dump_stats(str(folder / (stem + ".pstats")))
    stats = pstats.Stats(profiler)
    rows = []
    for (filename, line, name), (primitive, total, self_s, cumulative_s, _) in stats.stats.items():
        rows.append(dict(file=filename, line=line, function=name, primitive_calls=primitive,
                         total_calls=total, self_seconds=self_s, cumulative_seconds=cumulative_s))
    rows.sort(key=lambda row: row["cumulative_seconds"], reverse=True)
    with (folder / (stem + ".csv")).open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    selected = [row for row in rows if row["function"] in {
        "__call__", "loss_func_offline", "parse_params", "get_tripod_camera_w2c",
        "unproject", "project", "normal_pixel_distance", "stencil", "evaluate", "inv",
        "undistort_2d_points", "set_dimensions", "global_world", "segment_world",
        "circle_world", "to_original", "batch_point_line_distance_3d",
        "minimize_scalar", "_minimize_scalar_bounded", "signed_pixel_normal"}]
    return dict(total_seconds=stats.total_tt, total_calls=stats.total_calls,
                functions=selected, top_cumulative=rows[:25],
                note="Cumulative times are nested; do not add them together.")


def category_timing(obj, repetitions):
    # These functions form separate outer blocks of loss_func_offline. Native
    # linear algebra and NumPy called inside each belong to that block.
    names = ["parse_params", "unproject", "project", "normal_pixel_distance",
             "batch_point_line_distance_3d"]
    elapsed, counts = {name: 0. for name in names}, {name: 0 for name in names}
    originals = {name: getattr(utils, name) for name in names}

    def wrapper(name):
        def run(*args, **kwargs):
            start = perf_counter()
            try:
                return originals[name](*args, **kwargs)
            finally:
                elapsed[name] += perf_counter() - start
                counts[name] += 1
        return run

    patches = [patch.object(utils, name, wrapper(name)) for name in names]
    for manager in patches:
        manager.start()
    try:
        overall = timed_samples(lambda: obj(obj.z), repetitions)
    finally:
        for manager in reversed(patches):
            manager.stop()
    total = sum(overall["samples_s"])
    rows = {name: dict(seconds_per_residual=elapsed[name] / repetitions,
                       calls_per_residual=counts[name] / repetitions,
                       fraction_of_wrapped_objective=elapsed[name] / total)
            for name in names}
    rows["other_including_geometry_and_assembly"] = dict(
        seconds_per_residual=(total - sum(elapsed.values())) / repetitions,
        fraction_of_wrapped_objective=(total - sum(elapsed.values())) / total)
    return dict(overall=overall, blocks=rows,
                note="Disjoint outer-block wall times with lightweight wrappers; instrumentation adds overhead.")


def cache_opportunity(obj, repetitions=10):
    """Benchmark an ephemeral per-evaluation parse cache; never install it in the solver."""
    original = utils.parse_params
    cache = {}
    counts = dict(requests=0, constructions=0)

    def parsed(resolution, camera_params, tripod_params, distort_params=None):
        # Shared parameters are fixed during one residual evaluation. Reset for
        # every evaluation, so no state can leak across optimizer perturbations.
        key = np.asarray(camera_params).tobytes()
        counts["requests"] += 1
        if key not in cache:
            counts["constructions"] += 1
            cache[key] = original(resolution, camera_params, tripod_params, distort_params)
        return cache[key]

    baseline = obj(obj.z)
    def cached():
        cache.clear()
        return obj(obj.z)
    with patch.object(utils, "parse_params", parsed):
        test = cached()
        np.testing.assert_array_equal(test, baseline)
    paired = []
    for iteration in range(repetitions):
        measurements = {}
        order = ("baseline", "cached") if iteration % 2 == 0 else ("cached", "baseline")
        for mode in order:
            if mode == "cached":
                with patch.object(utils, "parse_params", parsed):
                    start = perf_counter()
                    cached()
                    measurements[mode] = perf_counter() - start
            else:
                start = perf_counter()
                obj(obj.z)
                measurements[mode] = perf_counter() - start
        paired.append(measurements)
    cached_values = [row["cached"] for row in paired]
    baseline_values = [row["baseline"] for row in paired]
    timing = dict(samples_s=cached_values, median_s=statistics.median(cached_values),
                  min_s=min(cached_values), max_s=max(cached_values),
                  mean_s=statistics.mean(cached_values))
    points_by_camera = {i: [] for i in range(len(obj.problem.frame_ids))}
    for (i, j), (p, q) in obj.problem.kwargs["loc_matching_dict"].items():
        points_by_camera[i].append(p)
        points_by_camera[j].append(q)
    endpoint_counts, unique_counts = [], []
    for arrays in points_by_camera.values():
        if arrays:
            joined = np.concatenate(arrays)
            endpoint_counts.append(len(joined))
            unique_counts.append(len(np.unique(joined, axis=0)))
    return dict(ephemeral_parse_cache=timing, exact_residual_equal=True,
                baseline_median_s=statistics.median(baseline_values),
                cached_median_s=statistics.median(cached_values),
                speedup=statistics.median(baseline_values)/statistics.median(cached_values),
                median_time_reduction_fraction=1-statistics.median(cached_values)/statistics.median(baseline_values),
                interleaved_pairs=paired,
                parse_requests_per_residual=counts["requests"]/(repetitions+1),
                constructions_per_residual=counts["constructions"]/(repetitions+1),
                sift_endpoint_observations=sum(endpoint_counts),
                sift_unique_per_frame_pixel_coordinates=sum(unique_counts),
                sift_endpoint_repeat_factor=sum(endpoint_counts)/sum(unique_counts),
                caveat="Only an in-memory final-state parse-cache microbenchmark; no solve or calibrated result changed.")


def profile_stage(folder, out, repetitions):
    out.mkdir(parents=True, exist_ok=True)
    obj = SavedObjective(folder)
    reference = obj(obj.z)
    cost = .5 * float(reference @ reference)
    np.testing.assert_allclose(cost, obj.report["cost"], rtol=1e-10, atol=1e-5)
    block_costs = {label: .5 * float(np.sum(reference[obj.problem.labels == label] ** 2))
                   for label in np.unique(obj.problem.labels)}
    for label, value in block_costs.items():
        np.testing.assert_allclose(value, obj.report["block_costs"][label], rtol=1e-9, atol=1e-5)
    light = timed_samples(lambda: obj(obj.z), repetitions)
    category = category_timing(obj, 5)
    profiler = cProfile.Profile()
    start = perf_counter()
    profiler.enable()
    for _ in range(3):
        obj(obj.z)
    profiler.disable()
    profiled_seconds = perf_counter() - start
    profile = export_profile(profiler, out, "residual")

    before = obj.calls
    start = perf_counter()
    jac = approx_derivative(obj, obj.z, method="2-point", f0=reference,
                            sparsity=(obj.pattern, obj.groups))
    jac_seconds = perf_counter() - start
    jac_calls = obj.calls - before
    obj(obj.z)  # Restore solver-owned geometry to the saved physical dimensions.
    profiler = cProfile.Profile()
    before = obj.calls
    start = perf_counter()
    profiler.enable()
    jac_profiled = approx_derivative(obj, obj.z, method="2-point", f0=reference,
                                     sparsity=(obj.pattern, obj.groups))
    profiler.disable()
    profiled_jac_seconds = perf_counter() - start
    profiled_jac_calls = obj.calls - before
    jac_profile = export_profile(profiler, out, "sparse_jacobian")
    np.testing.assert_allclose(jac_profiled.toarray(), jac.toarray(), rtol=1e-8, atol=1e-6)
    obj(obj.z)

    # Width/length updates skip unchanged values; measure changed dimensions too.
    width, length = obj.z[-2:]
    def update_geometry():
        obj.geometry.set_dimensions(width + 1.e-5, length + 1.e-5)
        obj.geometry.set_dimensions(width, length)
    geometry = timed_samples(update_geometry, 30)
    r = obj.report
    expected_solver_calls = r["nfev"] + r["njev"] * int(obj.groups.max() + 1)
    result = dict(stage=folder.name, input_folder=str(folder),
                  numpy=np.__version__, scipy=scipy.__version__, opencv=cv2.__version__,
                  numpy_file=np.__file__, threads={name: os.environ.get(name) for name in
                      ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                  fitted_cost=cost, reported_cost=r["cost"], cost_difference=cost-r["cost"],
                  block_costs=block_costs,
                  actual_solve=dict(solve_seconds=r["solve_seconds"], nfev=r["nfev"], njev=r["njev"],
                                    residual_calls_in_saved_report=r["residual_calls"],
                                    expected_solver_residual_calls=expected_solver_calls,
                                    postsolve_reporting_calls=r["residual_calls"]-expected_solver_calls),
                  dimensions=dict(parameters=len(obj.z), residuals=len(reference),
                                  jacobian_nnz=jac.nnz, sparse_color_groups=int(obj.groups.max()+1),
                                  sift_edges=len(obj.problem.kwargs["loc_matching_dict"]),
                                  sift_correspondences=sum(len(p) for p,q in obj.problem.kwargs["loc_matching_dict"].values()),
                                  block_rows={label:int(np.count_nonzero(obj.problem.labels==label))
                                              for label in np.unique(obj.problem.labels)}),
                  unprofiled_residual=light, category_timing=category,
                  cprofile=dict(repetitions=3, wall_seconds=profiled_seconds,
                                slowdown_vs_light_median=profiled_seconds/(3*light["median_s"]), **profile),
                  sparse_numeric_jacobian=dict(wall_seconds=jac_seconds, residual_calls=jac_calls,
                                              base_residual_precomputed=True,
                                              profiled_wall_seconds=profiled_jac_seconds,
                                              profiled_residual_calls=profiled_jac_calls,
                                              cprofile_slowdown=profiled_jac_seconds/jac_seconds,
                                              profile=jac_profile),
                  geometry_changed_dimensions_two_updates=geometry,
                  cache_opportunity=cache_opportunity(obj),
                  source_hash_matches={name:file_digest(PROJECT/name)==digest
                                       for name,digest in r["solver_sources_sha256"].items()},
                  limitations=["No least_squares rerun. Historical solve timings and counts are read from model.json.",
                               "Final-state residual timings do not exactly reconstruct all solver trial states or LSMR cost.",
                               "The sparse Jacobian measurement excludes its already computed base residual.",
                               "cProfile and timing wrappers add overhead; cumulative profile times must not be summed."])
    (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(dict(stage=folder.name, cost=cost,
                          source_hash_mismatches=[name for name,ok in result["source_hash_matches"].items() if not ok],
                          actual_solve=result["actual_solve"], dimensions=result["dimensions"],
                          residual_median_s=light["median_s"],
                          category_blocks=category["blocks"], sparse_jacobian_s=jac_seconds,
                          sparse_jacobian_calls=jac_calls,
                          cprofile_slowdown=result["cprofile"]["slowdown_vs_light_median"])), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=Path(
        "D:/work_data/virtualAds_data/joint_refine_result_cached_sift/raw_original"))
    parser.add_argument("--out", type=Path, default=Path(
        "D:/work_data/virtualAds_data/cached_sift_runtime_profile/solver"))
    parser.add_argument("--repetitions", type=int, default=15)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    summaries = [profile_stage(args.case/stage, args.out/stage, args.repetitions)
                 for stage in ("stage1", "stage2")]
    (args.out / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    (args.out / "camera_cache_microbenchmark.json").write_text(
        json.dumps({row["stage"]: row["cache_opportunity"] for row in summaries}, indent=2),
        encoding="utf-8")
