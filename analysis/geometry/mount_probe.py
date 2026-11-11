"""Checkpoint mount component freezes and a shared zoom-dependent axial optical-center probe."""
import argparse
import ctypes
import json
import os
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.optimize import least_squares
from scipy.optimize._numdiff import approx_derivative
from scipy.sparse import csr_matrix, hstack, vstack

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analysis.geometry.geometry_probe_common import DATA, load_cache, solve_cache, write_fit
from joinestimate.solver.problem import OfflineProblem, nodal_distortion
import utils

FIXED = {"checkpoint": (0, 1, 2, 3), "z_fixed": (2,), "xy_fixed": (0, 1),
         "roll_fixed": (3,), "yz_fixed": (1, 2)}
MAX_OFFSET_M = .20
PRIOR_PX = 10.


def pin(core):
    if sys.platform == "win32":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), 1 << core):
            raise ctypes.WinError(ctypes.get_last_error())


class ZoomMount:
    def __init__(self, cache):
        self.problem = OfflineProblem(cache)
        self.z0, self.convert, self.nodes = nodal_distortion(self.problem)
        q = .5 / np.tan(.5 * self.problem.camera[:, 0])
        self.low, self.high = float(min(q)), float(max(q))
        self.physical = dict(self.problem.kwargs, loc_matching_dict=None)
        self.local = dict(self.problem.kwargs, gb_matching_dict=None, paired_lines_lst=None)
        self.local_rows = self.problem.labels == "local"
        self.parse = utils.parse_params
        self.calls = 0

    def offset(self, fovy, slope):
        q = .5 / np.tan(.5 * fovy)
        fraction = np.clip(2 * (q - self.low) / (self.high - self.low) - 1, -1., 1.)
        return float(slope * fraction)

    def parse_shift(self, resolution, params, tripod, distortion, slope):
        return self.parse(resolution, params, np.r_[tripod, self.offset(params[0], slope)], distortion)

    def residual(self, z):
        # Keep the original SIFT unit-depth rays about a common center. Using a translated
        # pose for these rays would silently assign a one-metre depth to every feature.
        x = self.convert(z[:-1])
        slope = z[-1]
        self.calls += 1
        camera_cache = {}

        def shifted(resolution, params, tripod, distortion):
            key = params.tobytes()
            if key not in camera_cache:
                camera_cache[key] = self.parse_shift(resolution, params, tripod, distortion, slope)
            return camera_cache[key]

        with patch.object(utils, "parse_params", shifted):
            physical = utils.loss_func_offline(x, **self.physical)
        camera_cache.clear()

        def shared(resolution, params, tripod, distortion):
            key = params.tobytes()
            if key not in camera_cache:
                camera_cache[key] = self.parse(resolution, params, tripod, distortion)
            return camera_cache[key]

        with patch.object(utils, "parse_params", shared):
            local = utils.loss_func_offline(x, **self.local)
        # Both calls include the shared roll prior. Keep its physical copy exactly once.
        assert self.problem.labels[-1] == "roll" and len(local) == np.sum(self.local_rows) + 1
        result = np.empty(len(self.problem.labels) + 1)
        result[:-1][~self.local_rows] = physical
        result[:-1][self.local_rows] = local[:-1]
        result[-1] = slope * PRIOR_PX / MAX_OFFSET_M
        return result

    def fit(self, out, metadata):
        z0 = np.r_[self.z0, 0.]
        initial = self.residual(z0)
        native = self.problem.residual(self.convert(self.z0))
        zero_offset_max_delta = float(np.max(np.abs(initial[:-1] - native)))
        np.testing.assert_allclose(initial[:-1], native, rtol=0., atol=1.e-8)
        allow_slope = np.isin(self.problem.labels, ("global", "arc", "straight"))[:, None]
        pattern = hstack((self.problem.pattern, csr_matrix(allow_slope)), format="csr")
        pattern = vstack((pattern, csr_matrix(([True], ([0], [len(self.z0)])),
                                              shape=(1, len(z0)))), format="csr")
        bounds = (np.r_[np.full(len(self.z0), -np.inf), -MAX_OFFSET_M],
                  np.r_[np.full(len(self.z0), np.inf), MAX_OFFSET_M])
        start = perf_counter()
        fit = least_squares(self.residual, z0, jac_sparsity=pattern, tr_solver="lsmr",
                            method="trf", x_scale="jac", bounds=bounds, max_nfev=100,
                            tr_options=dict(atol=1.e-10, btol=1.e-10, maxiter=500))
        seconds = perf_counter() - start
        if not fit.success:
            raise RuntimeError(fit.message)
        x = self.convert(fit.x[:-1])
        cameras, tripod, distortion, _ = self.problem.cameras_at(x)
        slope = float(fit.x[-1])
        parsed = [self.parse_shift(self.problem.kwargs["resolution"], row, tripod, distortion, slope)
                  for row in cameras]
        ks, poses, dcs = tuple(zip(*parsed, strict=True))
        labels = np.append(self.problem.labels, "offset_prior")
        cost_by_block = {k: float(.5 * np.sum(fit.fun[labels == k]**2)) for k in np.unique(labels)}
        # Curvature for slope after projecting out PTZ, shared tripod and k1. The
        # last row is its explicit prior, so this number reflects image rows alone.
        gram = (fit.jac[:-1].T @ fit.jac[:-1]).toarray()
        scale = np.sqrt(np.maximum(np.diag(gram), 1.e-20))
        corr = gram / np.outer(scale, scale)
        projected = corr[-1, -1] - corr[-1, :-1] @ np.linalg.pinv(corr[:-1, :-1], rcond=1.e-12) @ corr[:-1, -1]
        curvature = float(max(0, projected) * gram[-1, -1])
        ids = list(self.problem.frame_ids)
        offsets = np.array([self.offset(c[0], slope) for c in cameras])
        meta = dict(metadata, model="zoom_axis", width_m=68., tripod_params=tripod.tolist(),
                    distort_params=distortion.tolist(), nodes=self.nodes.tolist(), cost=float(fit.cost),
                    data_cost=float(fit.cost - cost_by_block["offset_prior"]), block_costs=cost_by_block,
                    solve_seconds=seconds, nfev=fit.nfev, calls=self.calls, optimality=fit.optimality,
                    termination=fit.message, active_bound=bool(fit.active_mask[-1]), offset_half_range_m=slope,
                    offset_minmax_m=[float(min(offsets)), float(max(offsets))],
                    offset_39934_m=float(offsets[ids.index(39934)]), offset_prior_scale_m=MAX_OFFSET_M,
                    offset_hard_bound_m=MAX_OFFSET_M, offset_prior_px=PRIOR_PX,
                    initial_zero_offset_max_residual_delta=zero_offset_max_delta,
                    initial_focal_over_height_minmax=[self.low, self.high],
                    slope_profiled_image_curvature_per_m2=curvature,
                    slope_prior_curvature_per_m2=(PRIOR_PX / MAX_OFFSET_M)**2,
                    sift_model="Original unit-depth rays compared around a common center, equivalent to rotation-only.")
        write_fit(out, ids, cameras, ks, poses, dcs, meta)
        np.savez(out / "refined_result.npz", frame_ids=ids, camera_params=cameras,
                 tripod_params=tripod, distort_params=distortion, axial_offsets_m=offsets,
                 axial_half_range_m=slope)


def run(data, condition, tag):
    cache = load_cache(condition, data=data)
    kwargs = cache["estimate_kwargs"]
    out = data / "joint_refine_result_39934_diagnosis" / "mount" / tag / condition
    meta = dict(width_m=68., condition=condition, model=tag, heldout_audit=cache.get("heldout_audit"))
    if tag == "zoom_axis":
        ZoomMount(cache).fit(out, meta)
    else:
        checkpoint = np.load(data / "tripod_params_checkpoint2.npy")
        np.testing.assert_array_equal(kwargs["tripod_params_init"], checkpoint)
        axes = FIXED[tag]
        fixed = [kwargs["camera_params_init"].size + axis for axis in axes]
        meta.update(fixed_mount_axes=[("x", "y", "z", "roll")[i] for i in axes],
                    checkpoint=checkpoint.tolist())
        solve_cache(cache, out, meta, fixed_columns=fixed)


def mount_curvature(data, condition):
    """Weighted objective's local mount coupling after the PTZ/k1 parameters can adjust."""
    output = data / "joint_refine_result_39934_diagnosis"
    result = np.load(output / "control/nominal" / condition / "refined_result.npz")
    prob = OfflineProblem(load_cache(condition, data=data))
    _, convert, nodes = nodal_distortion(prob)
    n = prob.camera.size
    z = np.r_[result["camera_params"].ravel(), result["tripod_params"],
              (result["distort_params"] @ np.vander(nodes).T).ravel()]
    # Macroscopic two-sided steps avoid single-precision rounding in ground-line
    # undistortion. Repeat at half steps to quantify its influence on correlation.
    nominal_step = np.r_[np.full(n, 4.e-6), [.001, .001, .001, .0001], np.full(len(nodes), 1.e-5)]
    tests = []
    for factor in (1., .5):
        jac = approx_derivative(lambda a: prob.residual(convert(a)), z, method="3-point",
                                abs_step=nominal_step * factor, sparsity=prob.pattern)
        gram = (jac.T @ jac).toarray()
        scale = np.sqrt(np.diag(gram))
        h = gram / np.outer(scale, scale)
        h_inv = np.linalg.pinv(h, rcond=1.e-12, hermitian=True)
        cov = h_inv[n:n+4, n:n+4] / np.outer(scale[n:n+4], scale[n:n+4])
        axes_scale = np.sqrt(np.diag(cov))
        # Cost is one half squared weighted error. A unit cost budget is an
        # objective-space sensitivity convention, not a sampling confidence interval.
        tests.append(dict(step_factor=factor, corr_xyz_roll=(cov / np.outer(axes_scale, axes_scale)).tolist(),
                          fixed_other_axes_profile_unit_cost_scales=(np.sqrt(2 / np.diag(np.linalg.inv(cov)))).tolist(),
                          profiled_unit_cost_scales=(np.sqrt(2) * axes_scale).tolist(),
                          scaled_gram_min_eigenvalue=float(np.linalg.eigvalsh(h).min())))
    out = output / "mount" / ("profile_" + condition + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(condition=condition, axes=["x_m", "y_m", "z_m", "roll_deg"],
                                   nominal=nominal_step[[0, n, n+3, n+4]].tolist(), tests=tests),
                              indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--conditions", nargs="+", choices=("full", "held"), default=("full", "held"))
    parser.add_argument("--tags", nargs="+", choices=(*FIXED, "zoom_axis"), default=(*FIXED, "zoom_axis"))
    parser.add_argument("--core", choices=(26, 27), type=int, default=26)
    parser.add_argument("--profile", action="store_true",
                        help="Also profile mount-axis curvature at the nominal control.")
    args = parser.parse_args()
    pin(args.core)
    for condition in args.conditions:
        for tag in args.tags:
            print(f"Starting mount/{tag}/{condition}", flush=True)
            run(args.data, condition, tag)
        if args.profile:
            mount_curvature(args.data, condition)
