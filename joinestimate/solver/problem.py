"""Offline PTZ parameter layout, residual rows and zoom coordinates."""
import time

import numpy as np
from scipy.sparse import csr_matrix

from .. import utils
from ..geometry.pitch_geometry import PENALTY_ARC_LABELS
from ..geometry.paint_observations import float64_paint_frames
from ..geometry.distortion_curve import distortion_abscissa, validate_distortion_variable
from .observations import loc_reproj_error


def active_parameter_columns(kwargs):
    """Match the parameter blocks packed by utils.estimate for this offline run."""
    return np.concatenate([
        np.full(kwargs[initial].size, kwargs.get(update, True), dtype=bool)
        for initial, update in (("camera_params_init", "update_camera_params"),
                                ("tripod_params_init", "update_tripod_params"),
                                ("distort_params_init", "update_distort_params"))
    ])


def marking_layout(label):
    """Residual block, geometry field, and rows per native paint measurement."""
    if label in PENALTY_ARC_LABELS:
        return "arc", "3d_circle", 2
    if "circle" in label:
        return "arc", "3d_circle", 1
    return "straight", "3d_line", 1


def residual_row_structure(kwargs):
    """Describe the exact row order in utils.loss_func_offline for the sparse PTZ solver."""
    camera = kwargs["camera_params_init"]
    tripod = kwargs["tripod_params_init"]
    shared_width = tripod.size + kwargs["distort_params_init"].size
    blocks = []
    for index, points in enumerate(kwargs["gb_matching_dict"]["pts3d"]):
        blocks.append(("global", 2 * len(points), [index]))
    for (first, second), (points, _) in (kwargs["loc_matching_dict"] or {}).items():
        blocks.append(("local", 4 * len(points), [first, second]))
    for index, observations in enumerate(kwargs.get("paired_lines_lst") or ()):
        for label, item in observations.items():
            kind, geometry, components = marking_layout(label)
            if item["2d_pts"] is not None and item[geometry] is not None:
                blocks.append((kind, components * len(item["2d_pts"]), [index]))
    # All measurement blocks can depend on every shared parameter. The final roll
    # penalty depends only on the fourth element of the tripod vector.
    if tripod.shape != (4,) or camera.shape[1] != 3:
        raise ValueError("The sparse PTZ solver expects the offline four-parameter tripod and three PTZ parameters.")
    if kwargs.get("update_tripod_params", True):
        blocks.append(("roll", 1, []))
        if kwargs.get("tripod_prior") is not None:
            blocks.append(("tripod_prior", 4, []))
    width = camera.size + shared_width
    mask = np.zeros((sum(count for _, count, _ in blocks), width), dtype=bool)
    labels = []
    offset = 0
    for kind, count, cameras in blocks:
        rows = slice(offset, offset + count)
        if kind == "roll":
            mask[rows, camera.size + 3] = True
        elif kind == "tripod_prior":
            for axis in range(4):
                mask[offset + axis, camera.size + axis] = True
        else:
            mask[rows, camera.size:] = True
            for index in cameras:
                mask[rows, 3*index:3*index+3] = True
        labels.extend([kind] * count)
        offset += count
    return csr_matrix(mask[:, active_parameter_columns(kwargs)]), np.asarray(labels)


class OfflineProblem:
    def __init__(self, saved):
        self.kwargs = saved["estimate_kwargs"].copy()
        self.distortion_variable = validate_distortion_variable(
            self.kwargs.get("distortion_variable", "focal_over_height"))
        for name in ("max_nfev", "verbose", "online"):
            self.kwargs.pop(name, None)
        if "paired_lines_lst" in self.kwargs:
            self.kwargs["paired_lines_lst"] = float64_paint_frames(self.kwargs["paired_lines_lst"])
        self.frame_ids = saved["frame_ids"]
        self.camera = self.kwargs["camera_params_init"]
        self.tripod = self.kwargs["tripod_params_init"]
        self.distortion = self.kwargs["distort_params_init"]
        self.initial_state = np.concatenate([self.camera.ravel(), self.tripod.ravel(), self.distortion.ravel()])
        self.active = active_parameter_columns(self.kwargs)
        self.x0 = self.initial_state[self.active]
        self.pattern, self.labels = residual_row_structure(self.kwargs)
        self.sift_batch = utils.prepare_sift_batch(self.kwargs["loc_matching_dict"])
        self.calls = 0
        self.eval_seconds = 0.

    def residual(self, x):
        start = time.perf_counter()
        residual = utils.loss_func_offline(x, **self.kwargs, sift_batch=self.sift_batch)
        self.eval_seconds += time.perf_counter() - start
        self.calls += 1
        return residual

    def cameras_at(self, x):
        state = self.initial_state.copy()
        state[self.active] = x
        cam_end = self.camera.size
        tripod_end = cam_end + self.tripod.size
        camera = state[:cam_end].reshape(self.camera.shape)
        tripod = state[cam_end:tripod_end]
        distortion = state[tripod_end:].reshape(self.distortion.shape)
        parsed = [utils.parse_params(self.kwargs["resolution"], row, tripod, distortion,
                                    distortion_variable=self.distortion_variable) for row in camera]
        return camera, tripod, distortion, tuple(zip(*parsed))

    def metrics(self, x):
        camera, tripod, distortion, (Ks, poses, dcs) = self.cameras_at(x)
        geometry = self.kwargs["gb_matching_dict"]
        residual = self.residual(x)
        block_cost = {
            kind: .5 * float(np.sum(residual[self.labels == kind]**2))
            for kind in np.unique(self.labels)}
        return {
            "total_cost": .5 * float(residual @ residual), "block_cost": block_cost,
            "global_reprojection_px": float(utils.compute_reprojection_error(
                Ks, poses, dcs, geometry["pts3d"], geometry["pts2d"])),
            "local_rotation_only_px": float(loc_reproj_error(
                self.kwargs["loc_matching_dict"] or {}, Ks, poses, dcs, rotation_only=True)),
            "tripod": tripod.tolist(), "distortion_polynomial": distortion.tolist(),
            "distortion_variable": self.distortion_variable,
            "focal_range_px": [float(min(K[0, 0] for K in Ks)), float(max(K[0, 0] for K in Ks))],
            "k1_range": [float(min(dc[0] for dc in dcs)), float(max(dc[0] for dc in dcs))],
        }


def nodal_distortion(problem):
    """Express k1 by its values across the observed zooms; polynomial degree stays fixed."""
    focal_units = distortion_abscissa(problem.camera[:, 0], problem.distortion_variable)
    degree = problem.distortion.shape[1] - 1
    if not problem.kwargs.get("update_distort_params", True):
        raise ValueError("Nodal distortion coordinates require an optimizable distortion polynomial.")
    if degree < 1 or focal_units.max() <= focal_units.min():
        raise ValueError("Nodal distortion coordinates need at least two distinct focal lengths.")
    cosines = np.cos(np.arange(degree + 1) * np.pi / degree)
    nodes = focal_units.min() + .5*(1 + cosines)*(focal_units.max() - focal_units.min())
    evaluation = np.vander(nodes)
    interpolation = np.linalg.inv(evaluation)
    prefix = len(problem.x0) - problem.distortion.size
    z0 = np.concatenate([problem.x0[:prefix], (problem.distortion @ evaluation.T).ravel()])

    def to_original(z):
        coefficients = z[prefix:].reshape(problem.distortion.shape) @ interpolation.T
        return np.concatenate([z[:prefix], coefficients.ravel()])

    return z0, to_original, nodes
