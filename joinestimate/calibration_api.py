"""Production two-stage PTZ calibration for an in-memory batch of keyframes."""
from collections.abc import Sequence
from os import PathLike
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike

from .detection.parallel_paint_detection import TWO_STAGE_DETECTOR, measure_frames, validate_workers
from .frames import (
    CalibrationResult, FrameCamera, KeyframeInput, MatchFrameInput, ReviewedCorner, SiftMatch,
    _array, _frame_id, _global_observations, _prepare_frame, _prepare_frames,
)
from .geometry.pitch_geometry import LENGTH_BOUNDS, WIDTH_BOUNDS, global_world
from .matching.keyframes import (
    _filter_matches, _match_features, _select_superpoint_features, _superpoint_regions,
    extract_masked_superpoint_features, match_keyframes, prepare_superpoint_features,
)
from .solver.corner_constraints import replace_corner_observations
from .solver.observations import build_loc_matching_dict, build_loc_residual_weights
from .solver.shared_pitch_width import fit, stage2_problem
from .solver.stage1_consensus import (
    GLOBAL_REJECT_1080P, GLOBAL_THRESHOLD_1080P, SIFT_THRESHOLD_1080P, reweight_stage1_observations,
)
from .utils import compute_reprojection_error, project


def _shared_camera_initializers(batch, height, tripod_init, distort_init):
    """The mount uses metres and roll degrees. Lens coefficients are descending powers of fx / height."""
    if tripod_init is None:
        center = np.mean([np.linalg.inv(f["w2c"])[:3, 3] for f in batch], axis=0)
        tripod_init = np.r_[center, 0.]
    tripod = _array(tripod_init, "tripod_init [x_m, y_m, z_m, roll_deg]", (4,))
    if distort_init is None:
        focal = np.array([f["K"][0, 0] / height for f in batch])
        degree = min(3, len(np.unique(focal)) - 1)
        polynomial = np.polyfit(focal, [f["dist_coeffs"][0] for f in batch], degree)[None]
    else:
        polynomial = np.asarray(distort_init, dtype=np.float64)
        if (polynomial.ndim != 2 or polynomial.shape[0] not in (1, 2) or polynomial.shape[1] < 1
                or not np.isfinite(polynomial).all()):
            raise ValueError("distort_init must be a finite (1 or 2, degree+1) coefficient matrix")
    return tripod, polynomial


def _fitted_cameras(ids, solution, report, original, final, marks, auto_junctions, curve_keypoint_normals):
    """Return cameras by original frame ID and report errors against both measured and refined landmarks."""
    intrinsics, poses, distortions, ptz, _, _ = solution
    width, length = report["width_m"], report["length_m"]
    offsets = report["penalty_arc_center_offsets_m"]
    cameras = {}
    active_distances = []
    for i, fid in enumerate(ids):
        xyz = global_world(original["pts3d"][i], original["kpidx"][i], width, length, offsets)
        camera = FrameCamera(
            frame_id=fid, K=intrinsics[i], w2c=poses[i], dist_coeffs=distortions[i], camera_params=ptz[i],
            gbpts_3d=xyz, observation_weights=final["observation_weights"][i],
            line_samples={label: marking["2d_pts"] for label, marking in marks[i].items()},
        )
        cameras[fid] = camera
        if auto_junctions:
            camera["stage2_global_xy"] = final["pts2d"][i]
            normals = camera["stage2_global_normals"] = final["image_normals"][i]
            if not curve_keypoint_normals:
                # A single visible paint edge constrains just its image normal. Two edges constrain x and y.
                delta = project(xyz, intrinsics[i], poses[i], distortions[i]) - final["pts2d"][i]
                distance = np.linalg.norm(delta, axis=1)
                single = np.any(normals != 0., axis=1)
                distance[single] = np.abs(np.sum(delta[single] * normals[single], axis=1))
                active_distances.extend(distance[camera["observation_weights"] > 0])
    if auto_junctions:
        if not curve_keypoint_normals:
            report["global_active_residual_px"] = float(np.mean(active_distances)) if active_distances else None
        report["global_reprojection_px"] = float(compute_reprojection_error(
            intrinsics, poses, distortions, [camera["gbpts_3d"] for camera in cameras.values()], original["pts2d"]))
    return cameras


def calibrate_keyframes(
    frames: Sequence[KeyframeInput], *, tripod_init: ArrayLike | None = None,
    matches: Sequence[SiftMatch] | None = None, distort_init: ArrayLike | None = None,
    reviewed_corners: Sequence[ReviewedCorner] = (), pitch_length_m: float = 105.,
    pitch_width_m: float = 68., detection_workers: int = 4, device: str | None = None,
    matcher=None, export_dir: str | PathLike[str] | None = None,
    visualization_dir: str | PathLike[str] | None = None,
    auto_junctions: bool = False,
    estimate_penalty_arc_center_offsets: bool = True,
    curve_keypoint_normals: bool = False,
    post_stage1_filter: bool = True, post_stage1_global_px: float = GLOBAL_THRESHOLD_1080P,
    post_stage1_sift_px: float = SIFT_THRESHOLD_1080P, post_stage1_global_reject_px: float | None = GLOBAL_REJECT_1080P,
) -> CalibrationResult:
    """Fit a batch from one PTZ mount and optionally export a visualization snapshot.

    Supply native image_bgr on each warmup record and either matches or cached loc_feats.
    Results are keyed by the original frame ID.
    post_stage1_filter applies a single geometric consistency check to global and local
    observations before stage two. Returned matches retain their input multipliers for replay.
    A finite post_stage1_global_reject_px allows hard rejection of a high-error global
    point when visible pitch geometry contradicts it. None keeps soft weighting only.
    auto_junctions reviews T/L landmarks on the native images after stage one and
    applies two-axis, line-normal, retained or zero-weight measurements in stage two.
    estimate_penalty_arc_center_offsets fits a longitudinal offset (in metres) for each
    observed penalty arc in stage two. Positive shifts point toward midfield. The
    penalty spots and penalty-area fronts retain their dimensions from each goal line.
    curve_keypoint_normals uses signed image-normal distances for perimeter landmarks
    in stage two. The center spot and halfway-line intersections keep both pixel axes.
    export_dir writes calibration_viz.zip for viz_compare_frames.py --export_dir after fitting.
    visualization_dir renders the complete comparison gallery there before returning.
    Omitting it performs no visualization I/O. Export time is reported separately from fit time.
    """
    start = perf_counter()
    validate_workers(detection_workers, None)
    for name, value in (
        ("auto_junctions", auto_junctions),
        ("estimate_penalty_arc_center_offsets", estimate_penalty_arc_center_offsets),
        ("curve_keypoint_normals", curve_keypoint_normals),
        ("post_stage1_filter", post_stage1_filter),
    ):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be a boolean")
    if not (LENGTH_BOUNDS[0] <= pitch_length_m <= LENGTH_BOUNDS[1]
            and WIDTH_BOUNDS[0] <= pitch_width_m <= WIDTH_BOUNDS[1]):
        raise ValueError(f"Initial pitch length/width must be in {LENGTH_BOUNDS}/{WIDTH_BOUNDS} m")
    batch, masks = _prepare_frames(frames)
    ids = list(masks)
    resolution = batch[0]["image_bgr"].shape[:2]
    gb = _global_observations(frames, ids)
    if len(reviewed_corners):
        gb = replace_corner_observations(gb, ids, reviewed_corners, resolution, information_multiplier=2.)
    tripod, polynomial = _shared_camera_initializers(batch, resolution[0], tripod_init, distort_init)

    matching_start = perf_counter()
    clean = _match_features(batch, masks, device, matcher) if matches is None else _filter_matches(matches, masks)
    positions = {fid: i for i, fid in enumerate(ids)}
    graph = build_loc_matching_dict(clean, positions)
    weights = build_loc_residual_weights(clean, positions, graph)
    matching_seconds = perf_counter() - matching_start

    kw = dict(resolution=resolution, gb_matching_dict=gb, loc_matching_dict=graph,
              camera_params_init=np.stack([f["camera"] for f in batch]), tripod_params_init=tripod,
              distort_params_init=polynomial, update_camera_params=True, update_tripod_params=True,
              update_distort_params=True, paired_lines_lst=[{} for _ in batch],
              circle_residual="image_normal", lower_residual="ground", line_points_total_weights=.25)
    options = dict(mode="joint", length_mode="joint", width_m=pitch_width_m, length_m=pitch_length_m,
                   near_weight="strong", partial_jacobian=True, max_nfev=100,
                   estimate_penalty_arc_center_offsets=False)
    saved = dict(frame_ids=ids, estimate_kwargs=kw, loc_residual_weights=weights, lower_sampling="coherent",
                 pitch_width_options=options, near_weight_reference=[])
    # Fit shared geometry from the network landmarks and cross-frame matches before looking for paint.
    first, stage1, _ = fit(saved, **options)

    # Search the original BGR frames around markings projected with the fitted field dimensions.
    detection_start = perf_counter()
    jobs = ((f["index"], K, pose, dc, f["bboxes"], f["image_bgr"], masks[f["index"]], masks[f["index"]])
            for f, K, pose, dc in zip(batch, *first[:3], strict=True))
    marks = [mark for mark, _, _ in measure_frames(jobs, None, TWO_STAGE_DETECTOR, stage1["width_m"],
                                                   stage1["length_m"], workers=detection_workers)]
    detection_seconds = perf_counter() - detection_start

    # The same paint measurements inform outlier decisions and the second solve.
    stage2_input = saved
    filter_report = {"enabled": False}
    filter_seconds = 0.
    if post_stage1_filter:
        filter_start = perf_counter()
        stage2_input, filter_report = reweight_stage1_observations(
            saved, first, stage1, global_threshold_px=post_stage1_global_px, sift_threshold_px=post_stage1_sift_px,
            global_reject_px=post_stage1_global_reject_px, paint_marks=marks,
            reviewed_corners=reviewed_corners, occlusion_masks=masks)
        filter_report = dict(filter_report, enabled=True)
        filter_seconds = perf_counter() - filter_start
    warm = stage2_problem(stage2_input, first, stage1, marks)
    warm["pitch_width_options"]["estimate_penalty_arc_center_offsets"] = bool(estimate_penalty_arc_center_offsets)
    if curve_keypoint_normals:
        warm["pitch_width_options"]["curve_keypoint_normals"] = True
    if auto_junctions:
        from .solver.junction_observations import prepare_auto_junctions

        junction_start = perf_counter()
        warm, junction_report = prepare_auto_junctions(warm, first, stage1, batch, masks, reviewed_corners)
        junction_seconds = perf_counter() - junction_start
    del masks
    second, stage2, _ = fit(warm, **warm["pitch_width_options"])

    cameras = _fitted_cameras(ids, second, stage2, gb, warm["estimate_kwargs"]["gb_matching_dict"],
                              marks, auto_junctions, curve_keypoint_normals)
    if auto_junctions:
        stage2["auto_junctions"] = junction_report
    counts = dict(global_points=sum(map(len, gb["kpidx"])), sift_pairs=len(clean),
                  sift_matches=sum(row["num_matches"] for row in clean))
    stage1["observations"] = dict(counts, line_points=0)
    stage2["observations"] = dict(counts, line_points=sum(len(pts) for c in cameras.values()
                                                          for pts in c["line_samples"].values()))
    stage2["post_stage1_filter"] = filter_report
    for edge in clean:
        key = positions[edge["frame_id_i"]], positions[edge["frame_id_j"]]
        edge["stage2_residual_weights"] = warm["loc_residual_weights"][key]
    timing = dict(matching_seconds=matching_seconds, stage1_solve_seconds=stage1["solve_seconds"],
                  post_stage1_filter_seconds=filter_seconds,
                  detection_wall_seconds=detection_seconds, stage2_solve_seconds=stage2["solve_seconds"],
                  total_wall_seconds=perf_counter()-start)
    if auto_junctions:
        timing["auto_junction_seconds"] = junction_seconds
    result = CalibrationResult(
        cameras=cameras, pitch_length_m=stage2["length_m"], pitch_width_m=stage2["width_m"],
        tripod_params=second[4], distort_params=second[5], matches=clean, stage1=stage1, stage2=stage2,
        timing=timing, penalty_arc_center_offsets_m=tuple(stage2["penalty_arc_center_offsets_m"]),
    )
    if export_dir is not None or visualization_dir is not None:
        from .viz_export import _export_and_render
        _export_and_render(export_dir, visualization_dir, batch, saved, warm, result)
    return result
