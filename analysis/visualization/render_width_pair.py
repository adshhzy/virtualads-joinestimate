"""Render the two full-data pitch-width fits with their actual fitted observations.

Run from joinestimate with python -m analysis.render_width_pair.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from analysis.geometry.geometry_probe_common import BASE, CACHE, DATA, DEST, load_cache
from analysis.geometry.pitch_width_probe import apply_width, resized_world
from joinestimate.visualization.render_joint_frames import PITCH, draw_marker, solver_matches
from joint_refine_estimate import find_frame_path
from joinestimate.geometry.pitch_result import physical_wireframe
from utils import CENTER_CIRCLE_RADIUS_M, draw_field, line_world_coords_3D, project, undistort_2d_points
from joinestimate.visualization.overlays import camera_readout, camera_text_lines, draw_global_keypoints, draw_sift_points


SIDES = ("before", "after")
WIDTHS = (68., 65.5)
VIEWS = ("distorted", "undistorted")
LAYER_SUFFIXES = ("", "_no_sift")
GUIDE_COLOR = (186, 167, 142)  # BGR
GUIDE_OFFSETS = (2., 4., 6.)


def relative_path(target, out):
    return Path(os.path.relpath(target, out)).as_posix()


def field_segments(width, pitch=None):
    """Sample field paint using the recorded geometry of the fit."""
    if pitch is not None and pitch.version:
        return physical_wireframe(pitch)[0]
    paths = []
    moved = 0
    for line in np.asarray(line_world_coords_3D):
        if (abs(line[:, 1]) > 34.).any():
            # The template includes three auxiliary guides outside the playing surface.
            continue
        mask = np.isclose(abs(line[:, 1]), 34., atol=1e-8, rtol=0)
        moved += int(mask.any())
        p, q = resized_world(line, mask, width)
        paths.append(np.linspace(p, q, max(2, int(np.ceil(np.linalg.norm(q - p) / .25)) + 1)))
    if moved != 5:
        raise ValueError(f"Expected five physical lines touching the sidelines, got {moved}")
    # Densely sample the analytic arcs to avoid the pixel-scale chord error of the old overview.
    radius = CENTER_CIRCLE_RADIUS_M
    half_arc = np.arccos(5.5 / radius)
    for x, lo, hi in ((0., 0., 2*np.pi), (-41.5, -half_arc, half_arc),
                      (41.5, np.pi-half_arc, np.pi+half_arc)):
        angle = np.linspace(lo, hi, int(np.ceil((hi-lo) / (np.pi/360))) + 1)
        paths.append(np.column_stack((x + radius*np.cos(angle), radius*np.sin(angle), np.zeros(len(angle)))))
    return np.concatenate([np.stack((p[:-1], p[1:]), axis=1) for p in paths])


def outfield_guides(width, pitch=None):
    """Dash the V4 guides at their original offsets from each model's far touchline."""
    nominal = np.asarray(line_world_coords_3D)
    guides = nominal[(nominal[:, :, 1] < -34.).all(axis=1)]
    np.testing.assert_array_equal(-34.-guides[:, 0, 1], GUIDE_OFFSETS)
    dashed = []
    for line in guides:
        if pitch is not None and pitch.version:
            p, q = pitch.segment(line)
            y = p[1]
        else:
            p, q = line
            y = p[1] + (68.-width)/2
        extent = q[0] - p[0]
        for start in np.arange(0., extent, 1.6):
            x = p[0] + np.linspace(start, min(start+.85, extent), 5)
            dash = np.column_stack((x, np.full_like(x, y), np.zeros_like(x)))
            dashed.append(np.stack((dash[:-1], dash[1:]), axis=1))
    return np.concatenate(dashed)


def load_fit(folder, ids):
    records = np.load(folder / "refined_frames.npy", allow_pickle=True)
    cameras = {int(r["frame_id"]): r for r in records}
    with np.load(folder / "refined_result.npz") as fit:
        if len(cameras) != len(ids) or set(cameras) != set(ids) or set(fit["frame_ids"]) != set(ids):
            raise ValueError(f"Frame IDs differ for {folder}")
        tripod, polynomial = fit["tripod_params"], fit["distort_params"]
        for fid, params in zip(fit["frame_ids"], fit["camera_params"], strict=True):
            np.testing.assert_array_equal(cameras[int(fid)]["camera_params"], params)
    return cameras, tripod, polynomial


def verify_sift_source(pairs, gallery):
    with (gallery / "sift_correspondences.csv").open(encoding="utf-8-sig", newline="") as stream:
        actual = csv.DictReader(stream)
        expected = (
            (p["frame_id_i"], p["frame_id_j"], idx, *xy, *uv)
            for p in pairs for idx, (xy, uv) in enumerate(zip(p["pts_cur"], p["pts_nb"], strict=True))
        )
        for row, values in zip(actual, expected, strict=True):
            if tuple(map(float, row.values())) != values:
                raise ValueError("Published SIFT correspondences differ from the fitted V4 cache.")
    if not (gallery / "sift_pairs.html").is_file():
        raise FileNotFoundError(gallery / "sift_pairs.html")


def validate_pixels(points, size, context):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if not np.isfinite(points).all() or not ((points >= 0) & (points < size)).all():
        raise ValueError(f"Out-of-sensor observation in {context}")
    return points


def readout(image, title, camera_info, error, counts, x):
    lines = camera_text_lines(camera_info)
    lines[1] = f"frame k1 {camera_info['dist_coeffs'][0]:.7g}"
    text = [title, *lines, f"anchors {counts['global_count']}   straight {counts['straight']}   "
            f"arc {counts['arc']}   SIFT endpoints {counts['sift_observations']} ({counts['sift_unique']} locations)"]
    text[0] += f"   |   anchor mean {error:.2f} px (native)"
    scales = [.80] + [.63] * (len(text)-1)
    widths = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, s, 1)[0][0] for t, s in zip(text, scales)]
    x = max(0, min(x, image.shape[1] - 8 - 22 - max(widths)))
    roi = image[8:17+24*len(text), x:x+22+max(widths)]
    cv2.addWeighted(roi, .23, np.full_like(roi, (34, 33, 25)), .77, 0, roi)
    for i, (line, scale) in enumerate(zip(text, scales)):
        cv2.putText(image, line, (x+10, 32+24*i), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (246, 245, 234), 1, cv2.LINE_AA)


def write_jpeg(path, panels):
    stage = path.with_suffix(".stage.jpg")
    if not cv2.imwrite(str(stage), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(f"Failed to write {path}")
    stage.replace(path)


def render_views(image, out, row, models, observed, worlds, markings, unique_sift, fields,
                 *, widths=WIDTHS, lengths=(None, None), side_points=None, side_counts=None, model_labels=("", ""), supplemental=None,
                 side_markings=None):
    # Both panels share a top-row readout position, choosing the least populated top region.
    all_points = np.concatenate([observed, unique_sift, *markings.values()])
    def covered(x):
        return np.count_nonzero((all_points[:, 0] >= x) & (all_points[:, 0] < x+810) & (all_points[:, 1] < 161))
    hud_x = min((8, (1920-810)//2, 1920-818), key=covered)
    for view in VIEWS:
        undistorted = view == "undistorted"
        panels = {suffix: [] for suffix in LAYER_SUFFIXES}
        for side, width, length, model, field, world, label in zip(SIDES, widths, lengths, models, fields, worlds, model_labels, strict=True):
            cam = model[0][row["frame_id"]]
            K, dist = cam["K"], cam["dist_coeffs"]
            base = cv2.undistort(image, K, np.pad(dist, (0, 5-len(dist))), None, K) if undistorted else image.copy()
            lens = None if undistorted else dist
            physical, guides = field
            draw_field(base, K, cam["w2c"], lens, guides, color=GUIDE_COLOR, thickness=1, draw_ellipse=False)
            draw_field(base, K, cam["w2c"], lens, physical, color=PITCH, thickness=2, draw_ellipse=False)
            def convert(points):
                return undistort_2d_points(points, K, dist) if undistorted and len(points) else points
            measured, projected = convert(observed), project(world, K, cam["w2c"], lens)
            loc = convert(unique_sift if side_points is None else side_points[side])
            visible_marks = markings if side_markings is None else side_markings[side]
            line_pixels = [(name, convert(pts)) for name, pts in visible_marks.items()]
            title = f"{row['frame_id']:05d}   |   {width:.3f} m   |   {view.upper()}   {label}" if label else (
                f"{row['frame_id']:05d}   |   {width:g} m   |   {view.upper()}")
            if length is not None:
                title = f"{row['frame_id']:05d}   |   L {length:g} x W {width:.3f} m   |   {view.upper()}   {label}"
            readout(base, title, row["camera_info"][side], row[side+"_px"], row if side_counts is None else side_counts[side], hud_x)
            # Paint every measurement on top of the camera readout so it remains inspectable.
            for suffix in LAYER_SUFFIXES:
                overlay = base.copy()
                if not suffix:
                    draw_sift_points(overlay, loc)
                    if supplemental is not None and len(supplemental[side]):
                        draw_sift_points(overlay, convert(supplemental[side]), color=(30, 196, 255))
                for name, pts in line_pixels:
                    for point in pts:
                        draw_marker(overlay, point, "circle" in name)
                draw_global_keypoints(overlay, measured, projected)
                panels[suffix].append(overlay)
        fid = row["frame_id"]
        name = f"{fid:05d}_{'undistort_' if undistorted else ''}compare.jpg"
        for suffix, halves in panels.items():
            key = view + suffix
            row[key] = f"{key}/{name}"
            write_jpeg(out / row[key], halves)


def write_csv(path, headers, rows):
    stage = path.with_suffix(".stage.csv")
    with stage.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)
    stage.replace(path)


def render(data, out):
    cv2.setNumThreads(1)
    base = data / BASE.name
    slim = data / DEST.name / "width/w65.5/full"
    v4_gallery = base / "visualization_52"
    cache = load_cache("full", data)
    ids = list(map(int, cache["frame_ids"]))
    kwargs = cache["estimate_kwargs"]
    before_globals = kwargs["gb_matching_dict"]
    audit = apply_width(cache, WIDTHS[1])
    slim_record = json.loads((slim / "model.json").read_text(encoding="utf-8"))
    if (slim_record["width_m"] != WIDTHS[1] or slim_record["condition"] != "full"
            or json.loads(json.dumps(audit)) != slim_record["geometry_audit"]):
        raise ValueError("The candidate's recorded geometry differs from the fitted template.")
    after_globals = kwargs["gb_matching_dict"]
    v4 = json.loads((v4_gallery / "frames.json").read_text(encoding="utf-8"))
    published_rows = {f["frame_id"]: f for f in v4["frames"]}
    if cache["fingerprint"] != v4["input_fingerprint"] or set(ids) != set(published_rows):
        raise ValueError("Published V4 visualization and solver cache have different inputs.")
    models = [load_fit(folder, ids) for folder in (base, slim)]
    fields = [(field_segments(width), outfield_guides(width)) for width in WIDTHS]
    pairs, endpoints = solver_matches(cache, set(ids))
    verify_sift_source(pairs, v4_gallery)
    pair_url = relative_path(v4_gallery / "sift_pairs.html", out)
    for view in VIEWS:
        for suffix in LAYER_SUFFIXES:
            (out / (view+suffix)).mkdir(exist_ok=True, parents=True)
    rows, line_rows, global_rows, log = [], [], [], []
    height, width = kwargs["resolution"]
    if (height, width) != (1080, 1920):
        raise ValueError("Expected native 1920 × 1080 calibration inputs.")
    for i, fid in enumerate(tqdm(ids, desc="Native width comparison")):
        source = find_frame_path(str(data / "warmup_frames"), fid)
        if source is None:
            raise FileNotFoundError(f"No source image for {fid}")
        image = cv2.imread(str(source))
        if image is None or image.shape[:2] != (height, width):
            raise ValueError(f"Missing or unexpected image size: {source}")
        markings = {}
        for name, item in kwargs["paired_lines_lst"][i].items():
            geom = "3d_circle" if "circle" in name else "3d_line"
            if item.get(geom) is None or item.get("2d_pts") is None:
                continue
            pts = validate_pixels(item["2d_pts"], (width, height), (fid, name))
            if len(pts):
                markings[name] = pts
                line_rows.extend((fid, name, j, *pt) for j, pt in enumerate(pts))
        counts = {name: len(pts) for name, pts in markings.items()}
        arc = sum(n for name, n in counts.items() if "circle" in name)
        loc = np.concatenate(endpoints[fid]) if endpoints[fid] else np.empty((0, 2))
        unique_sift = np.unique(loc, axis=0)
        observed = validate_pixels(before_globals["pts2d"][i], (width, height), fid)
        worlds = [gb["pts3d"][i] for gb in (before_globals, after_globals)]
        projections = []
        row = dict(frame_id=fid, straight=sum(counts.values())-arc, arc=arc, markings=counts,
                   global_count=len(observed), sift_unique=len(unique_sift), sift_observations=len(loc),
                   camera_info={}, pair_view=f"{pair_url}?frame={fid}" if len(loc) else None,
                   original=relative_path(source, out))
        for side, pitch_width, model, world in zip(SIDES, WIDTHS, models, worlds, strict=True):
            cams, tripod, poly = model
            camera = cams[fid]
            info = camera_readout(camera["K"], camera["camera_params"], camera["dist_coeffs"], tripod, poly)
            info.update(camera_params_rad=camera["camera_params"].tolist(), K=camera["K"].tolist(),
                        w2c=camera["w2c"].tolist(), width_m=pitch_width)
            row["camera_info"][side] = info
            projected = project(world, camera["K"], camera["w2c"], camera["dist_coeffs"])
            errors = np.linalg.norm(observed-projected, axis=1)
            row[side+"_px"] = float(np.mean(errors))
            projections.append(np.column_stack((projected, errors)))
            log.append(f"{fid:05d}  {pitch_width:g} m | anchors {len(observed)}  "
                       f"mean {np.mean(errors):.4f} px | " + " | ".join(camera_text_lines(info)))
        v4_row = published_rows[fid]
        for key in ("markings", "global_count", "sift_unique", "sift_observations"):
            if row[key] != v4_row[key]:
                raise ValueError(f"Published V4 {fid} discrepancy: {key}")
        np.testing.assert_allclose(row["before_px"], v4_row["after_px"], rtol=1e-10)
        ids_global = before_globals["kpidx"][i].ravel()
        weights = before_globals["observation_weights"][i].ravel()
        for j, (kid, weight, uv, w0, w1, p0, p1) in enumerate(
                zip(ids_global, weights, observed, *worlds, *projections, strict=True)):
            global_rows.append((fid, j, kid, weight, *uv, *w0, *w1, *p0, *p1))
        render_views(image, out, row, models, observed, worlds, markings, unique_sift, fields)
        rows.append(row)
    totals = dict(frames=len(rows), global_anchors=len(global_rows), line_points=len(line_rows),
                  straight_points=sum(r["straight"] for r in rows), circle_points=sum(r["arc"] for r in rows),
                  sift_matches=sum(len(p["pts_cur"]) for p in pairs), sift_pairs=len(pairs))
    if totals != dict(frames=52, global_anchors=823, line_points=931, straight_points=711, circle_points=220,
                      sift_matches=7429, sift_pairs=92):
        raise ValueError(f"Unexpected V4 constraint inventory: {totals}")
    write_csv(out / "line_observations.csv", ("frame_id", "marking", "sample_index", "x_distorted_px",
              "y_distorted_px"), line_rows)
    headers = ["frame_id", "sample_index", "keypoint_id", "observation_weight", "observed_x_px", "observed_y_px"]
    headers.extend(f"{side}_world_{dim}_m" for side in SIDES for dim in "xyz")
    headers.extend(f"{side}_{key}_px" for side in SIDES for key in ("projected_x", "projected_y", "error"))
    write_csv(out / "global_observations.csv", headers, global_rows)
    (out / "camera_parameters.txt").write_text("\n".join(log)+"\n", encoding="utf-8")
    meta = dict(input_fingerprint=cache["fingerprint"], totals=totals, panel_size_px=[width, height],
                pair_size_px=[2*width, height], error_units="Mean Euclidean error of fitted anchors in native distorted pixels",
                fit_paths={side: relative_path(folder/"refined_frames.npy", out)
                           for side, folder in zip(SIDES, (base, slim))},
                solver_cache=relative_path(base/CACHE, out),
                outfield_guides=dict(far_touchline_offsets_m=GUIDE_OFFSETS, color="#8ea7ba", style="dashed",
                                     fitted=False, world_y_m={side: [-w/2-d for d in GUIDE_OFFSETS]
                                                               for side, w in zip(SIDES, WIDTHS)}),
                sift_correspondences=relative_path(v4_gallery/"sift_correspondences.csv", out),
                sift_pair_view=pair_url, frames=sorted(rows, key=lambda r: r["frame_id"]))
    manifest = out / "frames.stage.json"
    manifest.write_text(json.dumps(meta, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    manifest.replace(out / "frames.json")
    print(json.dumps(totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=DEST/"width_comparison_52")
    args = parser.parse_args()
    render(args.data, args.out)
