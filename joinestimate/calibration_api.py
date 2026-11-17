"""In-memory keyframe SIFT matching and two-stage PTZ calibration."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from time import perf_counter
from typing import Any, NotRequired, TypedDict

import numpy as np
from numpy.typing import ArrayLike

from .detection.parallel_paint_detection import TWO_STAGE_DETECTOR, measure_frames, validate_workers
from .solver.corner_constraints import replace_corner_observations
from .solver.observations import build_loc_matching_dict, build_loc_residual_weights, camera_params_from_K_w2c
from .geometry.pitch_geometry import LENGTH_BOUNDS, WIDTH_BOUNDS, PITCH_GEOMETRY_VERSION, global_world
from .geometry.pitch_result import ResultPitch
from .solver.shared_pitch_width import fit, stage2_problem
from .solver.stage1_consensus import (GLOBAL_REJECT_1080P, GLOBAL_THRESHOLD_1080P,
                                                  SIFT_THRESHOLD_1080P, reweight_stage1_observations)
from .matching.sift_occlusions import bbox_mask, clean_match_records
from .utils import compute_reprojection_error, correct_legacy_keypoint_51, project


class MatchFrameInput(TypedDict):
    image_bgr: np.ndarray
    K: ArrayLike
    w2c: ArrayLike
    dist_coeffs: ArrayLike
    index: NotRequired[int]
    frame_id: NotRequired[int]
    bboxes: NotRequired[ArrayLike | None]
    bbox: NotRequired[ArrayLike | None]
    sift_mask: NotRequired[np.ndarray | None]
    loc_feats: NotRequired[Mapping[str, Any]]
    loc_feat: NotRequired[Mapping[str, Any]]
    pan_deg: NotRequired[float]


class KeyframeInput(MatchFrameInput):
    kpidx: ArrayLike
    pts3d: NotRequired[ArrayLike]
    gbpts_3d: NotRequired[ArrayLike]
    pts2d: NotRequired[ArrayLike]
    gbpts_2d: NotRequired[ArrayLike]
    observation_weights: NotRequired[ArrayLike]


class SiftMatch(TypedDict):
    frame_id_i: int
    frame_id_j: int
    pts_cur: ArrayLike
    pts_nb: ArrayLike
    residual_weights: NotRequired[ArrayLike]
    stage2_residual_weights: NotRequired[ArrayLike]
    num_matches: NotRequired[int]


class ReviewedCorner(TypedDict):
    frame: int
    key_id: int
    target: ArrayLike
    paint: ArrayLike


class FrameCamera(TypedDict):
    frame_id: int
    K: np.ndarray
    w2c: np.ndarray
    dist_coeffs: np.ndarray
    camera_params: np.ndarray
    gbpts_3d: np.ndarray
    observation_weights: np.ndarray
    line_samples: dict[str, np.ndarray]
    stage2_global_xy: NotRequired[np.ndarray]
    stage2_global_normals: NotRequired[np.ndarray]


@dataclass
class CalibrationResult:
    cameras: dict[int, FrameCamera]
    pitch_length_m: float
    pitch_width_m: float
    tripod_params: np.ndarray
    distort_params: np.ndarray
    matches: list[SiftMatch]
    stage1: dict
    stage2: dict
    timing: dict[str, float]
    penalty_arc_center_offsets_m: tuple[float, float] = (0., 0.)

    @property
    def pitch(self) -> ResultPitch:
        """Field geometry for subsequent online landmarks, markings and rendering."""
        return ResultPitch(self.pitch_width_m, self.pitch_length_m, PITCH_GEOMETRY_VERSION,
                           penalty_arc_center_offsets_m=self.penalty_arc_center_offsets_m)


def _frame_id(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"Expected a nonnegative integer frame ID, got {value!r}")
    return int(value)


def _array(value, name, shape):
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != shape or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite with shape {shape}, got {arr.shape}")
    return arr


def _prepare_frame(row):
    fid = _frame_id(row.get("index", row.get("frame_id")))
    if "frame_id" in row and _frame_id(row["frame_id"]) != fid:
        raise ValueError(f"Conflicting index and frame_id for {fid}")
    image = row["image_bgr"]
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3
            or image.shape[2] != 3 or min(image.shape[:2]) < 1):
        raise ValueError(f"Frame {fid}: image_bgr must be a native HxWx3 uint8 BGR array")
    h, w = image.shape[:2]
    K = _array(row["K"], f"Frame {fid} K", (3, 3))
    pose = _array(row["w2c"], f"Frame {fid} w2c", (4, 4))
    if min(K[0, 0], K[1, 1]) <= 0 or not np.allclose(pose[3], [0., 0., 0., 1.]):
        raise ValueError(f"Frame {fid}: invalid camera focal length or homogeneous w2c")
    dc = np.asarray(row["dist_coeffs"], dtype=np.float64).reshape(-1)
    if not 1 <= dc.size <= 5 or not np.isfinite(dc).all():
        raise ValueError(f"Frame {fid}: expected 1 to 5 finite OpenCV distortion coefficients")
    boxes = row.get("bboxes")
    if boxes is None:
        boxes = row.get("bbox")
    if boxes is not None:
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        if not np.isfinite(boxes).all() or np.any(boxes[:, 2:] < boxes[:, :2]):
            raise ValueError(f"Frame {fid}: expected finite ordered xyxy boxes")
    blocked = bbox_mask(w, h, boxes).astype(bool)
    extra = row.get("sift_mask")
    if extra is not None:
        extra = np.asarray(extra)
        if extra.shape != (h, w) or extra.dtype.kind not in "bui":
            raise ValueError(f"Frame {fid}: sift_mask must be an HxW integer or boolean raster")
        np.logical_or(blocked, extra, out=blocked)
    camera = camera_params_from_K_w2c(K, pose, h)
    return dict(index=fid, image_bgr=image, K=K, w2c=pose, dist_coeffs=dc, bboxes=boxes,
                height=h, width=w, camera=camera,
                pan_deg=float(row.get("pan_deg", -np.rad2deg(camera[1]))),
                loc_feats=row.get("loc_feats", row.get("loc_feat"))), blocked


def _prepare_frames(frames):
    if len(frames) < 2:
        raise ValueError("At least two keyframes are required")
    batch, masks = [], {}
    for row in frames:
        frame, blocked = _prepare_frame(row)
        fid = frame["index"]
        if fid in masks or (batch and frame["image_bgr"].shape != batch[0]["image_bgr"].shape):
            raise ValueError(f"Frame {fid}: duplicate ID or inconsistent image resolution")
        batch.append(frame)
        masks[fid] = blocked
    return batch, masks


def _global_observations(frames, frame_ids):
    gb = dict(pts3d=[], pts2d=[], kpidx=[], observation_weights=[])
    for row, fid in zip(frames, frame_ids, strict=True):
        ids = np.asarray(row["kpidx"]).reshape(-1)
        if ids.size and (ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() > 56):
            raise ValueError(f"Frame {fid}: kpidx must contain integer PnL IDs 0..56")
        ids = ids.astype(np.intp, copy=False)
        xyz = _array(row.get("pts3d", row.get("gbpts_3d")), f"Frame {fid} pts3d", (len(ids), 3))
        xy = _array(row.get("pts2d", row.get("gbpts_2d")), f"Frame {fid} pts2d", (len(ids), 2))
        weights = _array(row.get("observation_weights", np.ones(len(ids))), "observation_weights", (len(ids),))
        if np.any(weights < 0):
            raise ValueError(f"Frame {fid}: negative global observation weight")
        gb["pts3d"].append(correct_legacy_keypoint_51(xyz, ids)[0])
        gb["pts2d"].append(xy)
        gb["kpidx"].append(ids)
        gb["observation_weights"].append(weights)
    return gb


def _match_features(frames, masks, device, matcher):
    for f in frames:
        if f["loc_feats"] is None:
            raise ValueError(f"Frame {f['index']}: supply loc_feats or precomputed matches")
    import torch
    from .matching.match_frames import camera_neighbor_pairs, make_sift_matcher, match_camera_neighbors
    from .matching.match_spatial_frames import match_pitch_views
    from .matching.hybrid import hybrid_records, select_hybrid_edges

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if matcher is None:
        matcher = make_sift_matcher(device)
    neighbors = camera_neighbor_pairs(frames, 3, 5.)
    legacy = match_camera_neighbors(frames, neighbors, masks, matcher, device)
    spatial, *_ = match_pitch_views(frames, (f["image_bgr"] for f in frames), masks, matcher, device,
                                    supplement=False)
    graphs = [{(r["frame_id_i"], r["frame_id_j"]): r for r in records if r["num_matches"] >= 10}
              for records in (legacy, spatial)]
    selected, _, _ = select_hybrid_edges(*graphs)
    return _filter_matches(hybrid_records(selected), masks)


def _filter_matches(records, masks):
    edges = set()
    normalized = []
    for row in records:
        a, b = _frame_id(row["frame_id_i"]), _frame_id(row["frame_id_j"])
        edge = tuple(sorted((a, b)))
        if a not in masks or b not in masks or a == b or edge in edges:
            raise ValueError(f"Unknown frame, self-match or duplicate SIFT edge {a}/{b}")
        edges.add(edge)
        p, q = (np.asarray(row[k], dtype=np.float64) for k in ("pts_cur", "pts_nb"))
        if p.ndim != 2 or p.shape[1] != 2 or q.shape != p.shape:
            raise ValueError(f"SIFT edge {a}/{b} requires aligned Mx2 endpoints")
        weights = _array(row.get("residual_weights", np.ones(len(p))), "residual_weights", (len(p),))
        if np.any(weights < 0):
            raise ValueError(f"SIFT edge {a}/{b} has a negative residual weight")
        normalized.append(dict(frame_id_i=a, frame_id_j=b, pts_cur=p, pts_nb=q, residual_weights=weights))
    clean = clean_match_records(normalized, masks, min_matches=10)
    if not clean:
        raise ValueError("No SIFT edge has 10 valid correspondences after masking both endpoints")
    return clean


def match_keyframes(
    frames: Sequence[MatchFrameInput], *, device: str | None = None, matcher=None,
) -> list[SiftMatch]:
    """Match cached SIFT in optical-axis neighbors and overlapping pitch views.

    Each frame supplies its ID, native image_bgr, K, w2c, dist_coeffs and loc_feats.
    bbox/bboxes and the optional native sift_mask exclude occluded endpoints.
    Pass the returned list directly to calibrate_keyframes(frames, matches=...).
    """
    batch, masks = _prepare_frames(frames)
    return _match_features(batch, masks, device, matcher)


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
    Results are keyed by the original frame ID. See docs/INTEGRATION.md for units and schemas.
    post_stage1_filter applies a single geometric consistency check to global and SIFT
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
    if not isinstance(auto_junctions, (bool, np.bool_)):
        raise ValueError("auto_junctions must be a boolean")
    if not isinstance(estimate_penalty_arc_center_offsets, (bool, np.bool_)):
        raise ValueError("estimate_penalty_arc_center_offsets must be a boolean")
    if not isinstance(curve_keypoint_normals, (bool, np.bool_)):
        raise ValueError("curve_keypoint_normals must be a boolean")
    if not isinstance(post_stage1_filter, (bool, np.bool_)):
        raise ValueError("post_stage1_filter must be a boolean")
    if not (LENGTH_BOUNDS[0] <= pitch_length_m <= LENGTH_BOUNDS[1]
            and WIDTH_BOUNDS[0] <= pitch_width_m <= WIDTH_BOUNDS[1]):
        raise ValueError(f"Initial pitch length/width must be in {LENGTH_BOUNDS}/{WIDTH_BOUNDS} m")
    batch, masks = _prepare_frames(frames)
    ids = list(masks)
    resolution = batch[0]["image_bgr"].shape[:2]
    gb = _global_observations(frames, ids)
    if len(reviewed_corners):
        gb = replace_corner_observations(gb, ids, reviewed_corners, resolution, information_multiplier=2.)
    if tripod_init is None:
        center = np.mean([np.linalg.inv(f["w2c"])[:3, 3] for f in batch], axis=0)
        tripod_init = np.r_[center, 0.]
    tripod = _array(tripod_init, "tripod_init [x_m, y_m, z_m, roll_deg]", (4,))
    focal = np.array([f["K"][0, 0] / resolution[0] for f in batch])
    if distort_init is None:
        degree = min(3, len(np.unique(focal)) - 1)
        polynomial = np.polyfit(focal, [f["dist_coeffs"][0] for f in batch], degree)[None]
    else:
        polynomial = np.asarray(distort_init, dtype=np.float64)
        if (polynomial.ndim != 2 or polynomial.shape[0] not in (1, 2) or polynomial.shape[1] < 1
                or not np.isfinite(polynomial).all()):
            raise ValueError("distort_init must be a finite (1 or 2, degree+1) coefficient matrix")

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
    first, stage1, _ = fit(saved, **options)
    detection_start = perf_counter()
    jobs = ((f["index"], K, pose, dc, f["bboxes"], f["image_bgr"], masks[f["index"]])
            for f, K, pose, dc in zip(batch, *first[:3], strict=True))
    marks = [mark for mark, _, _ in measure_frames(jobs, None, TWO_STAGE_DETECTOR, stage1["width_m"],
                                                   stage1["length_m"], workers=detection_workers)]
    detection_seconds = perf_counter() - detection_start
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
    Ks, poses, distortions, params, tripod, polynomial = second
    length, width = stage2["length_m"], stage2["width_m"]
    offsets = tuple(stage2["penalty_arc_center_offsets_m"])
    cameras = {}
    for i, fid in enumerate(ids):
        cameras[fid] = FrameCamera(frame_id=fid, K=Ks[i], w2c=poses[i], dist_coeffs=distortions[i],
                                   camera_params=params[i], gbpts_3d=global_world(gb["pts3d"][i], gb["kpidx"][i], width, length, offsets),
                                   observation_weights=warm["estimate_kwargs"]["gb_matching_dict"]["observation_weights"][i],
                                   line_samples={k: v["2d_pts"] for k, v in marks[i].items()})
    if auto_junctions:
        final = warm["estimate_kwargs"]["gb_matching_dict"]
        active_distances = []
        for i, (fid, cam) in enumerate(cameras.items()):
            cam["stage2_global_xy"] = final["pts2d"][i]
            normals = cam["stage2_global_normals"] = final["image_normals"][i]
            delta = project(cam["gbpts_3d"], Ks[i], poses[i], distortions[i]) - final["pts2d"][i]
            distance = np.linalg.norm(delta, axis=1)
            single = np.any(normals != 0., axis=1)
            distance[single] = np.abs(np.sum(delta[single] * normals[single], axis=1))
            active_distances.extend(distance[cam["observation_weights"] > 0])
        if not curve_keypoint_normals:
            stage2["global_active_residual_px"] = float(np.mean(active_distances)) if active_distances else None
        stage2["global_reprojection_px"] = float(compute_reprojection_error(
            Ks, poses, distortions, [cam["gbpts_3d"] for cam in cameras.values()], gb["pts2d"]))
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
    result = CalibrationResult(cameras=cameras, pitch_length_m=length, pitch_width_m=width,
                               tripod_params=tripod, distort_params=polynomial, matches=clean,
                               stage1=stage1, stage2=stage2, timing=timing, penalty_arc_center_offsets_m=offsets)
    if export_dir is not None or visualization_dir is not None:
        from contextlib import nullcontext
        from tempfile import TemporaryDirectory
        from .viz_export import write_viz_export

        snapshot = nullcontext(export_dir) if export_dir is not None else TemporaryDirectory()
        with snapshot as directory:
            export_start = perf_counter()
            write_viz_export(directory, batch, saved, warm, result)
            timing["export_seconds"] = perf_counter() - export_start
            if visualization_dir is not None:
                from .visualization.render_joint_frames import render_exported_frames

                render_start = perf_counter()
                render_exported_frames(directory, visualization_dir)
                timing["visualization_seconds"] = perf_counter() - render_start
    return result
