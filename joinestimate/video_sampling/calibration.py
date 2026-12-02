"""End-to-end video expansion around an existing in-memory calibration."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..calibration_api import calibrate_keyframes
from ..frames import CalibrationResult, _array, _frame_id, _global_observations, _prepare_frames
from ..detection.parallel_paint_detection import validate_workers
from ..geometry.pitch_geometry import LENGTH_BOUNDS, WIDTH_BOUNDS
from ..geometry.distortion_curve import validate_distortion_variable
from .features import ReferenceMatcher
from .pipeline import ScanConfig, _write_json, load_selected_frames, scan_video
from .selection import coverage_summary, select_keyframes


@dataclass
class VideoCalibrationResult:
    calibration: CalibrationResult
    selected_frame_ids: list[int]
    coverage: dict
    scan_directory: Path


def _validate_matches(matches, frame_ids):
    """Check the graph contract without modifying coordinates or residual weights."""
    seen = set()
    for edge in matches:
        a, b = (_frame_id(edge[key]) for key in ("frame_id_i", "frame_id_j"))
        pair = tuple(sorted((a, b)))
        if a not in frame_ids or b not in frame_ids or a == b or pair in seen:
            raise ValueError(f"Unknown frame, self-match or duplicate SIFT edge {a}/{b}")
        seen.add(pair)
        p, q = (np.asarray(edge[key], dtype=float) for key in ("pts_cur", "pts_nb"))
        if p.ndim != 2 or p.shape[1] != 2 or q.shape != p.shape:
            raise ValueError(f"SIFT edge {a}/{b} requires aligned Mx2 endpoints")
        for key in ("residual_weights", "stage2_residual_weights"):
            if key in edge:
                weights = _array(edge[key], key, (len(p),))
                if np.any(weights < 0):
                    raise ValueError(f"SIFT edge {a}/{b}: {key} cannot be negative")


def _reference_inputs(reference_frames, reference_matches, calibration):
    camera_ids = {_frame_id(fid) for fid in calibration.cameras}
    sources = list(reference_frames)
    ids = [_frame_id(row.get("index", row.get("frame_id"))) for row in sources]
    if len(set(ids)) != len(ids) or set(ids) != camera_ids:
        raise ValueError("Reference camera IDs must match distinct supplied reference frame IDs")
    records = []
    for fid, source in zip(ids, sources, strict=True):
        camera = calibration.cameras[fid]
        if "frame_id" in camera and _frame_id(camera["frame_id"]) != fid:
            raise ValueError(f"Reference camera {fid} has a conflicting frame_id")
        records.append(dict(source, **{key: camera[key] for key in ("K", "w2c", "dist_coeffs")}))
    # Validate through the same contract as the final solver, preserving the original
    # nominal landmarks and all match rows for the actual call below.
    _prepare_frames(records)
    _global_observations(records, ids)
    matches = list(reference_matches)
    _validate_matches(matches, camera_ids)
    return records, matches


def _initial_curve(calibration, records, degree):
    _validate_reference_curve_variable(calibration)
    polynomial = np.asarray(calibration.distort_params, dtype=float)
    if (polynomial.ndim != 2 or polynomial.shape[0] not in (1, 2) or polynomial.shape[1] < 1
            or not np.isfinite(polynomial).all()):
        raise ValueError("Reference distortion must be a finite (1 or 2, degree+1) coefficient matrix")
    old_degree = polynomial.shape[1]-1
    if degree < old_degree:
        z = np.array([row["K"][0, 0]/row["image_bgr"].shape[0] for row in records])
        if len(np.unique(z)) <= degree:
            raise ValueError("Reference focal coverage is insufficient for the requested reduced polynomial")
        return np.array([np.polyfit(z, np.polyval(row, z), degree) for row in polynomial])
    return np.pad(polynomial, ((0, 0), (degree-old_degree, 0)))


def _validate_reference_curve_variable(calibration):
    """The video scanner currently consumes only the production f/H model."""
    for stage in (calibration.stage1, calibration.stage2):
        variable = validate_distortion_variable(stage.get("distortion_variable", "focal_over_height"))
        if variable != "focal_over_height":
            raise ValueError("Video calibration does not support fovy_rad distortion coefficients; "
                             "use a focal_over_height reference calibration")


def calibrate_video_keyframes(video_path, reference_frames, reference_matches, reference_calibration,
                              *, output_dir, mask_provider, scan_config=None, fit_config=None,
                              matcher=None, reference_mode="reextract", max_new_frames=300, distortion_degree=3,
                              detection_workers=4, device="cuda", auto_junctions=False,
                              curve_keypoint_normals=False, estimate_penalty_arc_center_offsets=True,
                              export_dir=None, visualization_dir=None):
    """Sample a recording, select complementary views, and jointly recalibrate.

    Every reference ID and SIFT edge must already use zero-based frame indices
    of this recording. Reference global points remain in the nominal pitch.
    The returned calibration contains the reference and selected new frames.
    reference_mode configures the default ReferenceMatcher only; supply a matcher
    to control extraction density and retrieval settings explicitly.
    """
    if (isinstance(distortion_degree, bool) or not isinstance(distortion_degree, (int, np.integer))
            or distortion_degree < 0):
        raise ValueError("distortion_degree must be a nonnegative integer")
    if (isinstance(max_new_frames, bool) or not isinstance(max_new_frames, (int, np.integer))
            or max_new_frames < 1):
        raise ValueError("max_new_frames must be a positive integer")
    if not isinstance(reference_calibration, CalibrationResult):
        raise TypeError("reference_calibration must be a CalibrationResult")
    _validate_reference_curve_variable(reference_calibration)
    validate_workers(detection_workers, None)
    for key, value in (("auto_junctions", auto_junctions), ("curve_keypoint_normals", curve_keypoint_normals),
                       ("estimate_penalty_arc_center_offsets", estimate_penalty_arc_center_offsets)):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{key} must be a boolean")
    if not callable(mask_provider):
        raise TypeError("mask_provider must be callable")
    if reference_mode not in ("cached", "reextract"):
        raise ValueError("Unknown reference_mode")
    _array(reference_calibration.tripod_params, "Reference tripod [x_m, y_m, z_m, roll_deg]", (4,))
    if not (LENGTH_BOUNDS[0] <= reference_calibration.pitch_length_m <= LENGTH_BOUNDS[1]
            and WIDTH_BOUNDS[0] <= reference_calibration.pitch_width_m <= WIDTH_BOUNDS[1]):
        raise ValueError("Reference pitch dimensions are outside the supported calibration range")
    records, reference_matches = _reference_inputs(reference_frames, reference_matches, reference_calibration)
    polynomial = _initial_curve(reference_calibration, records, int(distortion_degree))
    if matcher is None:
        matcher = ReferenceMatcher(records, device=device,
                                   pitch_length_m=reference_calibration.pitch_length_m,
                                   pitch_width_m=reference_calibration.pitch_width_m,
                                   reference_mode=reference_mode)
    folder = Path(output_dir)
    rows = scan_video(video_path, records, reference_calibration.tripod_params,
                      reference_calibration.distort_params, matcher=matcher, mask_provider=mask_provider,
                      output_dir=folder, config=scan_config or ScanConfig(), fit_config=fit_config)
    selected = select_keyframes(rows, max_frames=max_new_frames,
                                excluded_frame_ids=reference_calibration.cameras)
    if not selected:
        raise ValueError("The scan produced no accepted new frames; inspect candidates.jsonl")
    new_frames, new_matches = load_selected_frames(video_path, folder, selected)
    selected_ids = [row["frame_id"] for row in selected]
    new_ids = [_frame_id(row.get("index", row.get("frame_id"))) for row in new_frames]
    if len(new_ids) != len(selected_ids) or set(new_ids) != set(selected_ids):
        raise ValueError("Reloaded frame IDs differ from the selected recording frames")
    combined = records+new_frames
    all_matches = reference_matches+new_matches
    _prepare_frames(combined)
    _global_observations(combined, [row.get("index", row.get("frame_id")) for row in combined])
    _validate_matches(all_matches, set(reference_calibration.cameras) | set(new_ids))
    coverage = coverage_summary(selected)
    _write_json(folder/"selection.json", dict(coverage=coverage, selected=selected))
    result = calibrate_keyframes(combined, matches=all_matches,
                                 tripod_init=reference_calibration.tripod_params, distort_init=polynomial,
                                 pitch_length_m=reference_calibration.pitch_length_m,
                                 pitch_width_m=reference_calibration.pitch_width_m,
                                 detection_workers=detection_workers, device=device, auto_junctions=auto_junctions,
                                 curve_keypoint_normals=curve_keypoint_normals,
                                 estimate_penalty_arc_center_offsets=estimate_penalty_arc_center_offsets,
                                 export_dir=export_dir, visualization_dir=visualization_dir)
    return VideoCalibrationResult(result, selected_ids, coverage, folder)
