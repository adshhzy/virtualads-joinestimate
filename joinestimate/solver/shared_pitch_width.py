"""Fit shared symmetric pitch dimensions jointly with the offline camera and lens parameters."""
import csv
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix, hstack, vstack

from ..detection.lower_line_sampling import TOUCHLINE
from ..geometry.pitch_geometry import (BOUNDARY_IDS, LENGTH_BOUNDS, LENGTH_DEPENDENT_IDS,
                            NOMINAL_LENGTH_M, NOMINAL_WIDTH_M, PENALTY_ARC_KEYPOINT_IDS,
                            PENALTY_ARC_LABELS, PENALTY_ARC_OFFSET_BOUNDS, PITCH_GEOMETRY_VERSION,
                            TANGENT_IDS, WIDTH_BOUNDS, WIDTH_DEPENDENT_IDS, arc_angles, circle_world,
                            global_world, segment_world, validate_pitch_length)
from ..sources import SOLVER_SOURCES, file_digest
from ..geometry.pitch_result import NOMINAL_CIRCLES
from ..utils import loss_weights, parse_params, unproject
from .lower_line_residual import LOWER_MARKINGS, paint_weights
from .problem import OfflineProblem, marking_layout, nodal_distortion
from .projected_circle import CURVE_KEYPOINT_IDS

BOUNDARY_LINES = {"Side line top", TOUCHLINE, "Side line left", "Side line right", "Middle line"}
NEAR_GAINS = {"base": 0., "moderate": 1., "strong": 2., "high": 4.}
SOURCE_FILES = SOLVER_SOURCES


def frozen_near_rows(saved):
    """Compute reliability and local px/m once on raw training cameras, before any holdout."""
    kw = saved["estimate_kwargs"]
    result = []
    for i, marks in enumerate(kw.get("paired_lines_lst") or ()):
        item = marks.get(TOUCHLINE)
        if item is None or item.get("2d_pts") is None:
            continue
        points = np.asarray(item["2d_pts"], dtype=np.float64)
        if not len(points):
            continue
        # Legacy observations have no native three-transect localization/spatial support.
        coherent = (saved.get("lower_sampling") == "coherent" and item.get("support_bin_count", 0) >= 3
                    and all(k in item for k in ("paint_sigma_px", "independent_span_px", "paint_contrast")))
        if coherent:
            pixel_weights = paint_weights(item)
            spans = np.asarray(item["independent_span_px"], dtype=float)
            contrast = np.asarray(item["paint_contrast"], dtype=float)
            if contrast.shape != (len(points),) or not np.isfinite(contrast).all():
                raise ValueError("Invalid contrast on coherent near paint.")
            mass = np.clip(spans / 60., 0, 1)
            mass *= min(1., 4. / max(float(mass.sum()), 1e-12))
        else:
            pixel_weights = mass = np.zeros(len(points))
        camera = parse_params(kw["resolution"], kw["camera_params_init"][i], kw["tripod_params_init"],
                              kw["distort_params_init"],
                              distortion_variable=kw.get("distortion_variable", "focal_over_height"))
        grad = []
        valid = np.ones(len(points), dtype=bool)
        for direction in np.eye(2):
            plus, ok1 = unproject(points + 0.5 * direction, *camera, grounding=True)
            minus, ok2 = unproject(points - 0.5 * direction, *camera, grounding=True)
            grad.append(plus[:, 1] - minus[:, 1])
            valid &= ok1 & ok2
        slope = np.linalg.norm(np.column_stack(grad), axis=1)
        valid &= np.isfinite(slope) & (slope > 1e-12)
        for j, xy in enumerate(points):
            reliable = bool(coherent and valid[j] and mass[j] > 0 and contrast[j] > 0)
            result.append(dict(frame_id=int(saved["frame_ids"][i]), x=float(xy[0]), y=float(xy[1]),
                coherent_reliable=reliable, raw_px_per_m=float(1. / slope[j]) if valid[j] else None,
                support_bins=int(item.get("support_bin_count", 0)), independent_mass=float(mass[j]),
                support_span_px=float(spans[j]) if coherent else None,
                paint_sigma_px=float(item["paint_sigma_px"][j]) if coherent else None,
                paint_contrast=float(contrast[j]) if coherent else None,
                paint_weight=float(pixel_weights[j]) if reliable else 0.))
    return result


def key(row):
    return row["frame_id"], row["x"], row["y"]


def stage2_problem(saved, first, report, marks):
    """Warm-start the second fit without copying or modifying the first fit's observations."""
    _, _, _, cameras, tripod, polynomial = first
    warm = dict(saved,
                estimate_kwargs=dict(saved["estimate_kwargs"], camera_params_init=cameras,
                                     tripod_params_init=tripod, distort_params_init=polynomial,
                                     paired_lines_lst=marks),
                pitch_width_options=dict(saved["pitch_width_options"], length_m=report["length_m"],
                                         width_m=report["width_m"]))
    warm["near_weight_reference"] = frozen_near_rows(warm)
    return warm


def _global_rows(gb):
    """Flatten nominal GB geometry once, retaining frame slices even for empty frames."""
    frame_ids, frame_points, counts = [], [], []
    for ids, world in zip(gb["kpidx"], gb["pts3d"], strict=True):
        ids = np.asarray(ids).ravel()
        points = np.asarray(world)
        if not len(ids):
            ids = np.empty(0, dtype=int)
            if not points.size:
                points = np.empty((0, 3))
        if points.shape != (len(ids), 3):
            raise ValueError("Expected one nominal global xyz row per keypoint ID in each frame.")
        frame_ids.append(ids)
        frame_points.append(points)
        counts.append(len(ids))
    return np.concatenate(frame_ids), np.concatenate(frame_points), counts


class WidthGeometry:
    """Install solver-owned physical geometry in residual order, from immutable nominal rows."""
    def __init__(self, problem, length_m=NOMINAL_LENGTH_M, joint_length=False, curve_keypoint_normals=False):
        self.length_m = validate_pitch_length(length_m)
        kw = problem.kwargs
        if kw.get("enable_circle_point_correction", False):
            raise ValueError("Shared pitch geometry requires frozen per-frame curve observations.")
        gb = kw["gb_matching_dict"]
        self.global_counts = Counter()
        self.tangent_counts = Counter()
        self.line_counts = Counter()
        self.touch_count = 0
        self.length_marking_counts = Counter()
        self.length_observed = False
        width_rows, length_rows = [], []
        self.global_ids, self.global_source, counts = _global_rows(gb)
        self.arc_offset_rows = np.zeros((len(problem.labels), 2), dtype=bool)
        self.arc_sample_counts = np.zeros(2, dtype=int)
        self.penalty_arc_center_offsets_m = (0., 0.)
        self.global_points = global_world(self.global_source, self.global_ids, NOMINAL_WIDTH_M, self.length_m)
        new_points = []
        offset = 0
        for frame, count in enumerate(counts):
            ids = self.global_ids[offset:offset + count]
            active = (np.ones(count, dtype=bool) if gb.get("observation_weights") is None
                      else np.asarray(gb["observation_weights"][frame]) != 0.)
            self.global_counts.update(map(int, ids[active & np.isin(ids, BOUNDARY_IDS)]))
            width_sensitive = np.isin(ids, WIDTH_DEPENDENT_IDS)
            if curve_keypoint_normals:
                # A measurement of the fixed middle circle cannot constrain pitch width.
                width_sensitive = np.isin(ids, BOUNDARY_IDS)
            else:
                self.tangent_counts.update(map(int, ids[active & np.isin(ids, TANGENT_IDS)]))
            new_points.append(self.global_points[offset:offset + count])
            for side, arc_ids in enumerate(PENALTY_ARC_KEYPOINT_IDS):
                self.arc_offset_rows[2*offset:2*(offset+count), side] = np.repeat(active & np.isin(ids, arc_ids), 2)
            offset += count
            width_rows.extend(np.repeat(active & width_sensitive, 2))
            moving = active & np.isin(ids, LENGTH_DEPENDENT_IDS)
            length_rows.extend(np.repeat(moving, 2))
            self.length_observed |= bool(moving.any())
        kw["gb_matching_dict"] = dict(gb, pts3d=new_points)
        width_rows.extend([False] * int(np.count_nonzero(problem.labels == "local")))
        length_rows.extend([False] * int(np.count_nonzero(problem.labels == "local")))
        near_indices = []
        new_frames = []
        line_source, line_targets = [], []
        self.circles = {}
        self.arc_intervals = {}
        if curve_keypoint_normals:
            # Include arcs even in frames where the paint detector yielded no samples.
            # Full and partial evaluations read these same mutable trial geometries.
            kw["global_curve_geometry"] = {
                name: self._register_circle(name, NOMINAL_CIRCLES[name]) for name in CURVE_KEYPOINT_IDS
            }
        for i, marks in enumerate(kw.get("paired_lines_lst") or ()):
            frame = dict(marks)
            for label, item in marks.items():
                kind, field, components = marking_layout(label)
                geom = item.get(field)
                points = item.get("2d_pts")
                if geom is None:
                    continue
                target = dict(item)
                frame[label] = target
                boundary = False
                length_dependent = length_evidence = False
                if kind == "arc":
                    # Frames often share the same penalty-arc or center-circle definition.
                    # Share solver-owned centers so every frame sees a trial length together.
                    target[field], interval = self._register_circle(label, geom)
                    center, radius = target[field]
                    if interval is not None:
                        target["arc_angle_interval"] = interval
                    if joint_length:
                        shifted, _ = circle_world(geom, NOMINAL_WIDTH_M, self.length_m + 1.)
                        length_dependent = length_evidence = np.any(center != shifted)
                else:
                    nominal = segment_world(geom, NOMINAL_WIDTH_M, self.length_m)
                    shifted = segment_world(geom, NOMINAL_WIDTH_M + 1., self.length_m)
                    boundary = np.any(nominal != shifted)
                    if joint_length:
                        shifted = segment_world(geom, NOMINAL_WIDTH_M, self.length_m + 1.)
                        delta = shifted - nominal
                        length_dependent = np.any(delta != 0.)
                        # Ground distance is to an infinite line: moving endpoints along
                        # its direction (e.g. a touchline) cannot identify the length.
                        finite_mark = label in LOWER_MARKINGS and kw.get("lower_residual", "ground") != "ground"
                        length_evidence = length_dependent and (finite_mark or
                            np.any(abs(np.cross(nominal[1] - nominal[0], delta)) > 1.e-10))
                    line_source.append(geom)
                    line_targets.append(target)
                if points is None or not len(points):
                    continue
                if kind == "arc" and geom[0][0] != 0.:
                    side = int(geom[0][0] > 0.)
                    start = len(width_rows)
                    self.arc_offset_rows[start:start + components * len(points), side] = True
                    if label in PENALTY_ARC_LABELS:
                        self.arc_sample_counts[side] += len(points)
                if boundary:
                    self.line_counts[label] += 1
                    if np.isclose(nominal[0, 1], nominal[1, 1], rtol=0., atol=1.e-8):
                        self.touch_count += 1
                if label == TOUCHLINE:
                    near_indices.extend((len(width_rows) + j, int(problem.frame_ids[i]), float(x), float(y))
                                        for j, (x, y) in enumerate(points))
                width_rows.extend([boundary] * (components * len(points)))
                length_rows.extend([length_dependent] * (components * len(points)))
                if length_evidence:
                    self.length_marking_counts[label] += 1
            new_frames.append(frame)
        self.line_source = np.array(line_source, dtype=float).reshape(-1, 2, 3)
        self.lines = segment_world(self.line_source, NOMINAL_WIDTH_M, self.length_m)
        for item, line in zip(line_targets, self.lines, strict=True):
            item["3d_line"] = line
        if kw.get("paired_lines_lst") is not None:
            kw["paired_lines_lst"] = new_frames
        self.width = NOMINAL_WIDTH_M
        width_rows.extend([False] * np.count_nonzero(np.isin(problem.labels, ["roll", "tripod_prior"])))
        length_rows.extend([False] * np.count_nonzero(np.isin(problem.labels, ["roll", "tripod_prior"])))
        self.width_rows = np.asarray(width_rows, dtype=bool)
        self.length_rows = np.asarray(length_rows, dtype=bool)
        self.near_indices = near_indices
        if self.width_rows.shape != problem.labels.shape or self.length_rows.shape != problem.labels.shape:
            raise ValueError("Offline residual row layout changed.")

    def _register_circle(self, label, geometry):
        spec = tuple(geometry[0]), float(geometry[1])
        if spec not in self.circles:
            self.circles[spec] = circle_world(geometry, NOMINAL_WIDTH_M, self.length_m)
        if label in PENALTY_ARC_LABELS and spec not in self.arc_intervals:
            self.arc_intervals[spec] = np.array(arc_angles(*self.circles[spec]))
        return self.circles[spec], self.arc_intervals.get(spec)

    def set_width(self, width):
        self.set_dimensions(width, self.length_m)

    def set_dimensions(self, width, length, penalty_arc_center_offsets_m=None):
        offsets = (self.penalty_arc_center_offsets_m if penalty_arc_center_offsets_m is None
                   else tuple(penalty_arc_center_offsets_m))
        dims_changed = (width, length) != (self.width, self.length_m)
        offsets_changed = offsets != self.penalty_arc_center_offsets_m
        if not (dims_changed or offsets_changed):
            return
        self.global_points[:] = global_world(self.global_source, self.global_ids, width, length, offsets)
        if dims_changed:
            self.lines[:] = segment_world(self.line_source, width, length)
        if length != self.length_m or offsets_changed:
            for spec, (center, _) in self.circles.items():
                center[:] = circle_world(spec, width, length, offsets)[0]
        if offsets_changed:
            for spec, interval in self.arc_intervals.items():
                center, radius = self.circles[spec]
                interval[:] = arc_angles(center, radius, offsets[int(center[0] > 0.)])
        self.width, self.length_m = width, length
        self.penalty_arc_center_offsets_m = offsets


def local_row_scales(graph, weights):
    """Match loss_func_offline's edge blocks: all forward xy, then all reverse xy."""
    if set(graph) != set(weights):
        raise ValueError("Expected SIFT weights for exactly the installed edges.")
    scales = []
    histogram = Counter()
    for edge, (p, q) in graph.items():
        factors = np.asarray(weights[edge], dtype=float)
        if (len(p) != len(q) or factors.shape != (len(p),) or not np.isfinite(factors).all()
                or np.any(factors < 0)):
            raise ValueError(f"Invalid residual multipliers on SIFT edge {edge}")
        scales.append(np.tile(np.repeat(factors, 2), 2))
        histogram.update(map(float, factors))
    return np.concatenate(scales) if scales else np.empty(0), histogram


def fit(saved, mode="joint", width_m=68., near_weight="base", max_nfev=100, reference_rows=None,
        length_m=NOMINAL_LENGTH_M, length_mode="fixed", partial_jacobian=False,
        estimate_penalty_arc_center_offsets=True, curve_keypoint_normals=False, *, lens_regularization=None):
    if not isinstance(curve_keypoint_normals, (bool, np.bool_)):
        raise ValueError("curve_keypoint_normals must be a boolean.")
    if not isinstance(estimate_penalty_arc_center_offsets, (bool, np.bool_)):
        raise ValueError("estimate_penalty_arc_center_offsets must be a boolean.")
    if mode not in ("fixed", "joint") or not WIDTH_BOUNDS[0] <= width_m <= WIDTH_BOUNDS[1]:
        raise ValueError("Choose a fixed or joint pitch width in [60, 75] metres.")
    length_m = validate_pitch_length(length_m)
    if length_mode not in ("fixed", "joint"):
        raise ValueError("Choose a fixed or joint pitch length.")
    joint_width, joint_length = mode == "joint", length_mode == "joint"
    if joint_length and not LENGTH_BOUNDS[0] <= length_m <= LENGTH_BOUNDS[1]:
        raise ValueError(f"Joint pitch length start must be in {LENGTH_BOUNDS} metres.")
    gain = NEAR_GAINS[near_weight]
    problem = OfflineProblem(saved)
    kw = problem.kwargs
    if gain and kw.get('straight_residual', 'ground') != 'ground':
        raise ValueError('Unified pixel weights replace the near-only ground gain. Use near_weight=base.')
    if gain and kw.get("lower_residual", "ground") != "ground":
        raise ValueError("Near-touchline ground weight requires the ground residual.")
    geometry = WidthGeometry(problem, length_m, joint_length=joint_length, curve_keypoint_normals=curve_keypoint_normals)
    geometry.set_width(width_m)
    z0 = problem.x0
    convert = lambda z: z
    nodes = None
    if (kw.get("update_distort_params", True) and problem.distortion.shape[1] > 1
            and np.ptp(problem.camera[:, 0]) > 1.e-12):
        z0, convert, nodes = nodal_distortion(problem)
    frozen = reference_rows if reference_rows is not None else saved.get("near_weight_reference")
    if frozen is None:
        frozen = frozen_near_rows(saved)
    lookup = {key(row): row for row in frozen}
    base_slope = 8. * kw.get("line_points_total_weights", 1.)
    if not np.isfinite(base_slope) or base_slope < 0:
        raise ValueError("Line weight must be finite and nonnegative.")
    rows = []
    scale = np.ones(len(problem.labels))
    graph = kw["loc_matching_dict"] or {}
    histogram = {1.: sum(len(p) for p, _ in graph.values())}
    if "loc_residual_weights" in saved:
        factors, histogram = local_row_scales(graph, saved["loc_residual_weights"])
        scale[problem.labels == "local"] = factors
    for i, fid, x, y in geometry.near_indices:
        row = dict(lookup[fid, x, y])
        calibrated = gain * row["paint_weight"] * (row["raw_px_per_m"] or 0.)
        multiple = np.hypot(1., calibrated / 2.)
        scale[i] = multiple
        row.update(residual_row=int(i), weight_mode=near_weight, base_units_per_m=base_slope,
                   effective_units_per_m=float(base_slope * multiple), residual_multiplier=float(multiple))
        rows.append(row)
    camera_size = len(z0)
    pattern = problem.pattern
    width_col = length_col = None
    if joint_width:
        if not (geometry.global_counts or geometry.tangent_counts or (geometry.touch_count and base_slope > 0.)):
            raise ValueError("No boundary or tangent observations constrain shared pitch width.")
        width_col = len(z0)
        z0 = np.r_[z0, width_m]
        pattern = hstack((pattern, csr_matrix(geometry.width_rows[:, None])), format="csr")
    if joint_length:
        if not (geometry.length_observed or (geometry.length_marking_counts and base_slope > 0.)):
            raise ValueError("No goal-side observations constrain shared pitch length.")
        length_col = len(z0)
        z0 = np.r_[z0, length_m]
        pattern = hstack((pattern, csr_matrix(geometry.length_rows[:, None])), format="csr")
    # A side becomes adjustable only after its finite D supplies measured paint.
    # Once enabled, its painted samples and all affected global landmarks share one column.
    arc_active = (geometry.arc_sample_counts > 0) & estimate_penalty_arc_center_offsets & (base_slope > 0.)
    arc_start = len(z0)
    if arc_active.any():
        z0 = np.r_[z0, np.zeros(np.count_nonzero(arc_active))]
        pattern = hstack((pattern, csr_matrix(geometry.arc_offset_rows[:, arc_active])), format="csr")
    lower, upper = np.full(z0.size, -np.inf), np.full(z0.size, np.inf)
    if joint_width:
        lower[width_col], upper[width_col] = WIDTH_BOUNDS
    if joint_length:
        lower[length_col], upper[length_col] = LENGTH_BOUNDS
    lower[arc_start:], upper[arc_start:] = PENALTY_ARC_OFFSET_BOUNDS

    def unpack(z):
        width = z[width_col] if joint_width else width_m
        length = z[length_col] if joint_length else length_m
        if len(z) > arc_start:
            offsets = np.zeros(2)
            offsets[arc_active] = z[arc_start:]
            geometry.set_dimensions(width, length, offsets)
        else:
            geometry.set_dimensions(width, length)
        return convert(z[:camera_size])

    def objective(z):
        return problem.residual(unpack(z)) * scale

    start = perf_counter()
    jac = '2-point'
    if partial_jacobian:
        from .partial_numeric_jacobian import PartialNumericJacobian
        jac = PartialNumericJacobian(problem, pattern, scale, (lower, upper), unpack)
        objective = jac.objective
    solver_jac, solver_pattern = jac, pattern
    lens_prior = None
    if lens_regularization is not None:
        from scipy.optimize._numdiff import approx_derivative
        from .lens_regularization import LensRegularization

        if problem.distortion.shape != (1, 4) or not kw.get("update_distort_params", True):
            raise ValueError("Lens regularization requires an optimizable single-k1 cubic polynomial")
        coefficient_map = np.eye(4) if nodes is None else np.linalg.inv(np.vander(nodes))
        lens_prior = LensRegularization(kw["resolution"], problem.distortion_variable,
                                        lens_regularization, coefficient_map=coefficient_map)
        lens_columns = slice(camera_size-4, camera_size)
        observation_objective = objective
        observation_jacobian = jac

        def objective(z):
            return np.r_[observation_objective(z), lens_prior.residual(z[lens_columns])]

        def solver_jac(z):
            if callable(observation_jacobian):
                observation = observation_jacobian(z)
            else:
                try:
                    observation = approx_derivative(observation_objective, z, method="2-point",
                                                    bounds=(lower, upper), sparsity=pattern)
                finally:
                    unpack(z)
            extra = hstack((csr_matrix((lens_prior.row_count, lens_columns.start)),
                            csr_matrix(lens_prior.jacobian(z[lens_columns])),
                            csr_matrix((lens_prior.row_count, len(z)-lens_columns.stop))), format="csr")
            return vstack((observation, extra), format="csr")

        extra_pattern = hstack((csr_matrix((lens_prior.row_count, lens_columns.start), dtype=bool),
                                csr_matrix(np.ones((lens_prior.row_count, 4), dtype=bool)),
                                csr_matrix((lens_prior.row_count, len(z0)-lens_columns.stop), dtype=bool)), format="csr")
        solver_pattern = vstack((pattern, extra_pattern), format="csr")
    solution = least_squares(objective, z0, jac=solver_jac, method="trf", jac_sparsity=solver_pattern, tr_solver="lsmr",
                             x_scale="jac", tr_options=dict(atol=1.e-10, btol=1.e-10, maxiter=500),
                             bounds=(lower, upper), max_nfev=max_nfev)
    seconds = perf_counter() - start
    if not solution.success:
        raise RuntimeError(solution.message)
    residual = objective(solution.x)
    np.testing.assert_allclose(residual, solution.fun, rtol=1e-10, atol=1e-8)
    prior_report = None
    if lens_prior is not None:
        prior_report = lens_prior.audit(solution.x[lens_columns])
        lens_prior.require_inverse_coverage(prior_report)
        residual = residual[:len(problem.labels)]
    fitted_width = float(geometry.width)
    params = convert(solution.x[:camera_size])
    cams, tripod, poly, (Ks, Ws, Ds) = problem.cameras_at(params)
    if prior_report is not None:
        domain = prior_report["config"]["fovy_domain_rad"]
        prior_report["observed_fovy_range_rad"] = [float(cams[:, 0].min()), float(cams[:, 0].max())]
        prior_report["observed_fovy_outside_deployment_domain_count"] = int(np.count_nonzero(
            (cams[:, 0] < domain[0]) | (cams[:, 0] > domain[1])))
    costs = {label: float(.5 * np.sum(residual[problem.labels == label]**2)) for label in np.unique(problem.labels)}
    near_by_frame = {}
    for row in rows:
        group = near_by_frame.setdefault(row["frame_id"], {"n": 0, "reliable": 0, "independent_mass": 0.})
        group["n"] += 1
        group["reliable"] += int(row["coherent_reliable"])
        group["independent_mass"] += row["independent_mass"]
    metrics = problem.metrics(params)
    report = dict(width_mode=mode, width_m=fitted_width, width_start_m=float(width_m),
                  length_mode=length_mode, length_m=float(geometry.length_m), length_start_m=length_m,
                  length_bounds_m=list(LENGTH_BOUNDS) if joint_length else None,
                  length_active_bound=int(solution.active_mask[length_col]) if joint_length else None,
                  estimate_penalty_arc_center_offsets=bool(estimate_penalty_arc_center_offsets),
                  penalty_arc_center_offsets_m=list(geometry.penalty_arc_center_offsets_m),
                  penalty_arc_center_offsets_active=arc_active.tolist(),
                  penalty_arc_center_offset_bounds_m=list(PENALTY_ARC_OFFSET_BOUNDS),
                  penalty_arc_sample_counts=geometry.arc_sample_counts.tolist(),
                  curve_keypoint_normals=bool(curve_keypoint_normals),
                  pitch_geometry_version=PITCH_GEOMETRY_VERSION,
                  width_bounds_m=list(WIDTH_BOUNDS), width_active_bound=int(solution.active_mask[width_col]) if joint_width else None,
                  near_weight=near_weight, near_gain=gain, near_by_frame=near_by_frame,
                  cost=float(solution.cost), block_costs=costs, near_cost=float(.5 * sum(residual[i]**2 for i, *_ in geometry.near_indices)),
                  global_reprojection_px=metrics["global_reprojection_px"],
                  sift_bidirectional_px=metrics["local_rotation_only_px"],
                  nfev=int(solution.nfev), njev=int(solution.njev),
                  residual_calls=problem.calls + (jac.partial_evaluations if partial_jacobian else 0),
                  jacobian_mode='partial_two_point' if partial_jacobian else 'full_two_point',
                  partial_jacobian_stats=jac.statistics() if partial_jacobian else None,
                  sift_residual_weight_counts=dict(histogram),
                  sift_information_mass=float(sum(factor**2 * n for factor, n in histogram.items())),
                  solve_seconds=seconds, optimality=float(solution.optimality), termination=solution.message,
                  parameter_count=len(z0), residual_count=len(residual), width_jacobian_rows=int(geometry.width_rows.sum()),
                  length_jacobian_rows=int(geometry.length_rows.sum()) if joint_length else 0,
                  length_jacobian_rows_by_block=dict(Counter(problem.labels[geometry.length_rows])) if joint_length else {},
                  length_marking_instances=dict(geometry.length_marking_counts),
                  boundary_global_counts=dict(geometry.global_counts), tangent_global_counts=dict(geometry.tangent_counts),
                  boundary_line_instances=dict(geometry.line_counts),
                  tripod_params=tripod.tolist(), distort_params=poly.tolist(),
                  distortion_variable=problem.distortion_variable,
                  nodal_abscissae=None if nodes is None else nodes.tolist(), scipy=scipy.__version__, numpy=np.__version__)
    if prior_report is not None:
        report["lens_regularization"] = prior_report
        report["observation_residual_count"] = len(residual)
        report["residual_count"] = len(solution.fun)
        report["block_costs"].update(lens_physical=prior_report["physical_cost"],
                                     lens_smoothness=prior_report["smoothness_cost"])
    if curve_keypoint_normals:
        gb = kw["gb_matching_dict"]
        weights = loss_weights[geometry.global_ids].copy()
        if gb.get("observation_weights") is not None:
            weights *= np.concatenate(gb["observation_weights"])
        active = weights > 0.
        distances = np.linalg.norm(residual[problem.labels == "global"].reshape(-1, 2)[active], axis=1)
        report["global_active_residual_px"] = float(np.mean(distances / weights[active])) if active.any() else None
        report["curve_keypoint_counts"] = {
            name: int(np.count_nonzero(active & np.isin(geometry.global_ids, ids)))
            for name, ids in CURVE_KEYPOINT_IDS.items()
        }
    return (Ks, Ws, Ds, cams, tripod, poly), report, rows


def write_fit(out, saved, fitted, report, rows):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    Ks, poses, dcs, cams, tripod, poly = fitted
    ids = saved["frame_ids"]
    if len(set(ids)) != len(ids) or not all(np.isfinite(a).all() for a in (Ks, poses, dcs, cams, tripod, poly)):
        raise ValueError("Invalid or incomplete calibrated frames.")
    frames = [dict(frame_id=int(fid), K=K, w2c=pose, dist_coeffs=dc, camera_params=cam)
              for fid, K, pose, dc, cam in zip(ids, Ks, poses, dcs, cams, strict=True)]
    kw = saved["estimate_kwargs"]
    global_ids, world, counts = _global_rows(kw["gb_matching_dict"])
    arc_offsets = report.get("penalty_arc_center_offsets_m", (0., 0.))
    physical_world = global_world(world, global_ids, report["width_m"], report["length_m"], arc_offsets)
    np.savez(out / "refined_result.npz", frame_ids=ids, camera_params=cams, tripod_params=tripod, distort_params=poly,
             distortion_variable=report.get("distortion_variable", "focal_over_height"),
             init_tripod_params=kw["tripod_params_init"], init_distort_params=kw["distort_params_init"],
             pitch_width_m=report["width_m"], pitch_length_m=report["length_m"],
             penalty_arc_center_offsets_m=arc_offsets,
             estimate_penalty_arc_center_offsets=report.get("estimate_penalty_arc_center_offsets", False),
             penalty_arc_center_offsets_active=report.get("penalty_arc_center_offsets_active", (False, False)),
             pitch_width_mode=report["width_mode"], pitch_length_mode=report["length_mode"],
             pitch_width_start_m=report["width_start_m"], pitch_length_start_m=report["length_start_m"],
             pitch_width_bounds_m=report["width_bounds_m"], pitch_length_bounds_m=report["length_bounds_m"] or [],
             pitch_geometry_version=report["pitch_geometry_version"],
             gb_frame_ids=np.repeat(ids, counts),
             gb_kpidx=global_ids, gb_world_xyz=physical_world)
    np.save(out / "refined_frames.npy", np.array(frames, dtype=object))
    with (out / "near_weights.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        if rows:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out / "model.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
