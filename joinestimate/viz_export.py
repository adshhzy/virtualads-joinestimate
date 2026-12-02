"""Portable inputs for a before/after rendering of one in-memory calibration."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np

from .geometry.pitch_geometry import PITCH_GEOMETRY_VERSION
from .geometry.distortion_curve import validate_distortion_variable


ARCHIVE_NAME = "calibration_viz.zip"
FORMAT = "joinestimate.calibration-viz.v1"
CAMERA_FIELDS = ("K", "w2c", "dist_coeffs", "camera_params")
MARK_FIELDS = ("2d_pts", "3d_line", "3d_circle", "paint_sigma_px", "independent_span_px",
               "paint_contrast", "support_bin_count")


def _json_array(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__} in calibration visualization data")


def write_viz_export(export_dir, batch, initial, warm, result):
    """Publish metadata and native PNGs together, leaving an earlier export intact on failure."""
    original = initial["estimate_kwargs"]
    solve = warm["estimate_kwargs"]
    initial_variable = validate_distortion_variable(original.get("distortion_variable", "focal_over_height"))
    final_variable = validate_distortion_variable(solve.get("distortion_variable", "focal_over_height"))
    for report, variable in ((result.stage1, initial_variable), (result.stage2, final_variable)):
        if report.get("distortion_variable", variable) != variable:
            raise ValueError("Visualization coefficients and solver report use different distortion variables")
    global_points = solve["gb_matching_dict"]
    frame_ids = warm["frame_ids"]
    frames = []
    for i, row in enumerate(batch):
        fid = row["index"]
        fitted = result.cameras[fid]
        marks = solve["paired_lines_lst"][i]
        frames.append({
            "frame_id": fid,
            "initial": dict(K=row["K"], w2c=row["w2c"], dist_coeffs=row["dist_coeffs"],
                            camera_params=original["camera_params_init"][i]),
            "refined": {field: fitted[field] for field in CAMERA_FIELDS},
            "global": {field: global_points[field][i]
                       for field in ("pts3d", "pts2d", "kpidx", "observation_weights")},
            "input_observation_weights": original["gb_matching_dict"]["observation_weights"][i],
            "gbpts_3d": fitted["gbpts_3d"],
            "marks": {name: {key: mark[key] for key in MARK_FIELDS if key in mark}
                      for name, mark in marks.items()},
        })
        if "auto_junctions" in result.stage2:
            frames[-1]["global"]["image_normals"] = global_points["image_normals"][i]
            frames[-1]["initial_global_xy"] = original["gb_matching_dict"]["pts2d"][i]
            frames[-1]["auto_junctions"] = result.stage2["auto_junctions"]["frames"][fid]
    matches = []
    for (i, j), (p, q) in solve["loc_matching_dict"].items():
        matches.append(dict(frame_id_i=frame_ids[i], frame_id_j=frame_ids[j], pts_cur=p, pts_nb=q,
                            residual_weights=warm["loc_residual_weights"][i, j],
                            input_residual_weights=initial["loc_residual_weights"][i, j]))
    options = initial["pitch_width_options"]
    metadata = dict(format=FORMAT, resolution=solve["resolution"], frames=frames, matches=matches,
                    post_stage1_filter=result.stage2["post_stage1_filter"],
                    initial_model=dict(width_m=options["width_m"], length_m=options["length_m"],
                                       pitch_geometry_version=PITCH_GEOMETRY_VERSION,
                                       tripod_params=original["tripod_params_init"],
                                       distort_params=original["distort_params_init"],
                                       distortion_variable=initial_variable),
                    final_model=dict(**result.pitch.as_model(),
                                     tripod_params=result.tripod_params, distort_params=result.distort_params,
                                     distortion_variable=final_variable))

    folder = Path(export_dir)
    folder.mkdir(parents=True, exist_ok=True)
    stage = NamedTemporaryFile(dir=folder, prefix=".calibration_viz-", suffix=".tmp", delete=False)
    try:
        with stage, ZipFile(stage, "w") as archive:
            archive.writestr("observations.json", json.dumps(metadata, default=_json_array, allow_nan=False,
                                                            separators=(",", ":")), compress_type=ZIP_DEFLATED)
            for row in batch:
                fid = row["index"]
                ok, pixels = cv2.imencode(".png", row["image_bgr"], [cv2.IMWRITE_PNG_COMPRESSION, 1])
                if not ok:
                    raise OSError(f"Could not encode native frame {fid}")
                archive.writestr(f"frames/{fid:05d}.png", pixels.tobytes())
        os.replace(stage.name, folder / ARCHIVE_NAME)
    finally:
        Path(stage.name).unlink(missing_ok=True)


def _export_and_render(export_dir, visualization_dir, batch, saved, warm, result):
    """Use a temporary snapshot when only the gallery is requested."""
    from time import perf_counter
    from contextlib import nullcontext
    from tempfile import TemporaryDirectory

    snapshot = nullcontext(export_dir) if export_dir is not None else TemporaryDirectory()
    with snapshot as directory:
        export_start = perf_counter()
        write_viz_export(directory, batch, saved, warm, result)
        result.timing["export_seconds"] = perf_counter() - export_start
        if visualization_dir is not None:
            from .visualization.render_joint_frames import render_exported_frames

            render_start = perf_counter()
            render_exported_frames(directory, visualization_dir)
            result.timing["visualization_seconds"] = perf_counter() - render_start
