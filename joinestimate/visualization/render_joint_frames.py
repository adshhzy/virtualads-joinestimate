"""Render both camera solutions with the fixed line and SIFT observations used by the solver."""

import csv
from hashlib import sha256
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from tqdm import tqdm

from ..solver.calibration_cache import input_fingerprint
from ..geometry.pitch_result import ResultPitch
from ..geometry.distortion_curve import validate_distortion_variable
from ..utils import (
    draw_field,
    project,
    undistort_2d_points,
)
from .overlays import (
    camera_params_from_K_w2c,
    camera_readout,
    camera_text_lines,
    draw_frame_readout,
    draw_global_keypoints,
    draw_sift_points,
    fitted_anchors,
    fitted_wireframe,
)


# BGR colors. Hollow markers keep the underlying image visible at the observed pixel.
PITCH = (202, 74, 235)
STRAIGHT = (17, 163, 255)
ARC = (247, 226, 39)
OUTLINE = (34, 32, 26)


def draw_marker(image, xy, is_arc):
    x, y = np.rint(xy).astype(int)
    if not (-8 <= x < image.shape[1] + 8 and -8 <= y < image.shape[0] + 8):
        return
    if is_arc:
        vertices = np.array(
            [(x, y - 8), (x + 8, y), (x, y + 8), (x - 8, y)], dtype=np.int32
        )
        for color, thickness in ((OUTLINE, 4), (ARC, 2)):
            cv2.polylines(image, [vertices], True, color, thickness, cv2.LINE_AA)
    else:
        for color, thickness in ((OUTLINE, 4), (STRAIGHT, 2)):
            cv2.circle(image, (x, y), 7, color, thickness, cv2.LINE_AA)


def _solver_pairs(cache):
    ids = cache["frame_ids"]
    weights = cache.get("loc_residual_weights") or {}
    return (
        dict(frame_id_i=ids[i], frame_id_j=ids[j], pts_cur=first, pts_nb=second,
             residual_weights=weights.get((i, j)))
        for (i, j), (first, second) in (cache["estimate_kwargs"]["loc_matching_dict"] or {}).items()
    )


def solver_matches(cache, selected_ids):
    """Keep solver pair order and sample order, using source frame IDs in all exports."""
    return _match_views(_solver_pairs(cache), selected_ids, cache["estimate_kwargs"]["resolution"])


def _match_views(records, selected_ids, resolution):
    height, width = resolution
    pairs = []
    endpoints = {fid: [] for fid in selected_ids}
    for record in records:
        fid, neighbor = int(record["frame_id_i"]), int(record["frame_id_j"])
        if fid not in selected_ids and neighbor not in selected_ids:
            continue
        xy, uv = np.asarray(record["pts_cur"]), np.asarray(record["pts_nb"])
        if xy.ndim != 2 or xy.shape[1] != 2 or uv.shape != xy.shape:
            raise ValueError(f"Unpaired SIFT observations for {fid}, {neighbor}")
        if record.get("residual_weights") is not None:
            active = np.asarray(record["residual_weights"]) > 0
            xy, uv = xy[active], uv[active]
            if not len(xy):
                continue
        for frame_id, points in ((fid, xy), (neighbor, uv)):
            if (
                not np.isfinite(points).all()
                or not ((points >= 0) & (points < [width, height])).all()
            ):
                raise ValueError(f"Invalid SIFT pixel for {frame_id}")
            if frame_id in endpoints:
                endpoints[frame_id].append(points)
        pairs.append(
            dict(
                frame_id_i=fid,
                frame_id_j=neighbor,
                pts_cur=xy.tolist(),
                pts_nb=uv.tolist(),
            )
        )
    return pairs, endpoints


def _read_image_file(frame_dir, fid):
    from ..joint_refine_estimate import find_frame_path

    source = find_frame_path(str(frame_dir), fid)
    if source is None:
        raise FileNotFoundError(f"Missing original image for frame {fid}")
    path = Path(source)
    return path.name, path.read_bytes()


def export_pair_gallery(out, frame_dir, pairs, *, load_image=None):
    from .sift_pair_gallery import write_pair_gallery

    images = {}
    (out / "original_frames").mkdir(exist_ok=True)
    pair_ids = {p[key] for p in pairs for key in ("frame_id_i", "frame_id_j")}
    for fid in sorted(pair_ids):
        name, pixels = load_image(fid) if load_image is not None else _read_image_file(frame_dir, fid)
        relative = Path("original_frames") / name
        (out / relative).write_bytes(pixels)
        images[fid] = relative.as_posix()
    with (out / "sift_correspondences.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "frame_id_i",
                "frame_id_j",
                "match_index",
                "x_i_px",
                "y_i_px",
                "x_j_px",
                "y_j_px",
            )
        )
        for pair in pairs:
            for index, (xy, uv) in enumerate(zip(pair["pts_cur"], pair["pts_nb"])):
                writer.writerow(
                    (pair["frame_id_i"], pair["frame_id_j"], index, *xy, *uv)
                )
    write_pair_gallery(out, pairs, images)


def field_view(frame, camera, undistorted, pitch_width=68., *, pitch=None):
    K = camera["K"]
    dist = np.asarray(camera["dist_coeffs"], dtype=float).ravel()
    image = (
        cv2.undistort(frame, K, np.pad(dist, (0, 5 - len(dist))), None, K)
        if undistorted
        else frame.copy()
    )
    return draw_field(
        image,
        K,
        camera["w2c"],
        None if undistorted else dist,
        fitted_wireframe(pitch or ResultPitch(pitch_width)),
        color=PITCH,
        thickness=2,
        draw_ellipse=False,
    )


def render_cached_frames(args):
    data_dir, frame_dir = Path(args.data_dir), Path(args.frame_dir)
    out = Path(args.out_dir)
    cache = np.load(args.solver_cache, allow_pickle=True).item()
    result_root = Path(args.refined).parent
    match_path = None
    snapshot = result_root / "run_record/fitted_source"
    model_path = result_root / 'model.json'
    model = json.loads(model_path.read_text(encoding='utf-8')) if model_path.is_file() else {}
    if "pitch_width_options" in cache:
        from ..solver.shared_pitch_width import file_digest
        if model["solver_cache_sha256"] != file_digest(args.solver_cache):
            raise ValueError("Width calibration and solver measurement cache differ.")
        # Replays retain V4's raw-data fingerprint. Its recorded estimator and original
        # graph identify those inputs; the model checksum verifies the installed graph.
        source_cache = cache.get("width_input_provenance", {}).get("source_cache")
        if source_cache:
            snapshot = Path(source_cache).parents[2] / "run_record/fitted_source"
        else:
            match_path = model.get("match_result")
    sift_mask_dir = cache.get("sift_mask_dir")
    if input_fingerprint(data_dir.parent, match_path=match_path, sift_mask_dir=sift_mask_dir) != cache["fingerprint"]:
        if not snapshot.is_dir() or input_fingerprint(data_dir.parent, snapshot, match_path, sift_mask_dir) != cache["fingerprint"]:
            raise ValueError(
                "Solver cache does not match calibration inputs and current or recorded estimator source."
            )
    summary_path = Path(args.refined).with_name("summary.json")
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        lines = summary.get("white_lines", {})
        cached_mode = cache["estimate_kwargs"].get("circle_residual", "ground")
        if lines.get("circle_residual", "ground") != cached_mode:
            raise ValueError("Solver cache and final calibration use different center-circle objectives.")
        if lines.get("lower_sampling", "legacy") != cache.get("lower_sampling", "legacy") or (
            lines.get("lower_residual", "ground") != cache["estimate_kwargs"].get("lower_residual", "ground")
        ):
            raise ValueError("Solver cache and final calibration use different lower-line settings.")
        if summary.get("corner_readings") != cache.get("corner_readings"):
            raise ValueError("Solver cache and final calibration use different reviewed corner readings.")
        if summary.get("tripod_prior") != cache["estimate_kwargs"].get("tripod_prior"):
            raise ValueError("Solver cache and final calibration use different shared tripod priors.")
    ids = list(map(int, cache["frame_ids"]))
    observations = cache["estimate_kwargs"]["paired_lines_lst"]
    if observations is None:
        observations = [{} for _ in ids]
    gb = cache["estimate_kwargs"]["gb_matching_dict"]
    global_by_id = dict(
        zip(ids, zip(gb["pts3d"], gb["pts2d"], gb.get("kpidx", [None] * len(ids)), strict=True), strict=True)
    )
    refined = {int(r["frame_id"]): r for r in np.load(args.refined, allow_pickle=True)}
    init_tripod = cache["estimate_kwargs"]["tripod_params_init"]
    init_poly = cache["estimate_kwargs"]["distort_params_init"]
    init_variable = validate_distortion_variable(cache["estimate_kwargs"].get("distortion_variable", "focal_over_height"))
    final_variable = validate_distortion_variable(model.get("distortion_variable", "focal_over_height"))
    final_tripod = final_poly = None
    pitch = ResultPitch.read(model)
    params_path = Path(args.refined).with_name("refined_result.npz")
    if params_path.is_file():
        with np.load(params_path) as saved:
            if "frame_ids" in saved and set(map(int, saved["frame_ids"])) != set(
                refined
            ):
                raise ValueError(
                    f"Frame IDs in {params_path} differ from refined cameras"
                )
            final_tripod, final_poly = saved["tripod_params"], saved["distort_params"]
            final_variable = validate_distortion_variable(str(saved.get("distortion_variable", final_variable)))
            if "distortion_variable" in model and model["distortion_variable"] != final_variable:
                raise ValueError("Distortion variable in model.json differs from refined_result.npz")
            pitch = ResultPitch.read(model, saved)
            init_tripod = saved.get("init_tripod_params", init_tripod)
            init_poly = saved.get("init_distort_params", init_poly)
            if "init_distort_params" in saved:
                init_variable = validate_distortion_variable(str(saved.get("init_distortion_variable", final_variable)))
    else:
        print(f"Final shared tripod and distortion curve unavailable: {params_path}")
    inputs = {}
    for path in sorted(data_dir.glob("*.npy")):
        raw = np.load(path, allow_pickle=True).item()
        inputs[int(raw["index"])] = raw
    if (
        len(observations) != len(ids)
        or len(set(ids)) != len(ids)
        or set(ids) != set(refined)
        or set(ids) != set(inputs)
    ):
        raise ValueError(
            "Frame IDs differ between the recorded observations, inputs and refined cameras."
        )
    rows = []
    global_weights = gb.get("observation_weights")
    for i, (fid, marks) in enumerate(zip(ids, observations, strict=True)):
        world, pixels, kpidx = global_by_id[fid]
        rows.append({"frame_id": fid, "initial": inputs[fid], "refined": refined[fid], "marks": marks,
                     "global": {"pts3d": world, "pts2d": pixels, "kpidx": kpidx,
                                "observation_weights": None if global_weights is None else global_weights[i]},
                     "gbpts_3d": fitted_anchors(world, kpidx, pitch)})
    _render_comparison(out, args.max_frames, rows, _solver_pairs(cache),
                       cache["estimate_kwargs"]["resolution"], cache["fingerprint"],
                       (ResultPitch(), init_tripod, init_poly, init_variable),
                       (pitch, final_tripod, final_poly, final_variable),
                       lambda fid: _read_image_file(frame_dir, fid))


def render_exported_frames(export_dir, out, max_frames=None):
    """Render the self-contained online export without re-detecting or re-matching."""
    from ..viz_export import ARCHIVE_NAME, FORMAT

    with ZipFile(Path(export_dir) / ARCHIVE_NAME) as archive:
        encoded = archive.read("observations.json")
        data = json.loads(encoded)
        if data.get("format") != FORMAT:
            raise ValueError(f"Unsupported visualization export format: {data.get('format')!r}")
        ids = {row["frame_id"] for row in data["frames"]}
        if len(ids) != len(data["frames"]) or any(type(fid) is not int or fid < 0 for fid in ids):
            raise ValueError("Exported frames must have unique nonnegative integer IDs")
        if any(r[key] not in ids for r in data["matches"] for key in ("frame_id_i", "frame_id_j")):
            raise ValueError("Exported SIFT pair refers to a missing frame")

        def read_image(fid):
            name = f"{fid:05d}.png"
            return name, archive.read("frames/" + name)

        def shared(model):
            return (ResultPitch.read(model), model["tripod_params"], model["distort_params"],
                    validate_distortion_variable(model.get("distortion_variable", "focal_over_height")))

        _render_comparison(Path(out), max_frames, data["frames"], data["matches"],
                           data["resolution"], sha256(encoded).hexdigest(),
                           shared(data["initial_model"]), shared(data["final_model"]), read_image)


def _render_comparison(out, max_frames, rows, records, resolution, fingerprint,
                       initial_shared, final_shared, load_image):
    from .frame_gallery import write_gallery

    initial_pitch, init_tripod, init_poly = initial_shared[:3]
    pitch, final_tripod, final_poly = final_shared[:3]
    init_variable = validate_distortion_variable(initial_shared[3] if len(initial_shared) > 3 else "focal_over_height")
    final_variable = validate_distortion_variable(final_shared[3] if len(final_shared) > 3 else "focal_over_height")
    selected = rows[:max_frames]
    pairs, endpoints = _match_views(records, {r["frame_id"] for r in selected}, resolution)
    for view in ("distorted", "undistorted"):
        for suffix in ("", "_sift", "_no_sift"):
            (out / f"{view}{suffix}").mkdir(parents=True, exist_ok=True)
    frames = []
    point_rows = []
    camera_log = []
    for source in tqdm(selected, desc="Rendering observed constraints"):
        fid, obs = source["frame_id"], source["marks"]
        name, encoded = load_image(fid)
        image = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Could not decode {name}")
        if image.shape[:2] != tuple(resolution):
            raise ValueError(f"Frame {fid} image dimensions differ from the calibration resolution")
        markings = {}
        for name, data in obs.items():
            if (
                data.get("2d_pts") is None
                or data.get("3d_circle" if "circle" in name.lower() else "3d_line") is None
            ):
                continue
            pts = np.asarray(data["2d_pts"], dtype=np.float64).reshape(-1, 2)
            if not len(pts):
                continue
            if (
                not np.isfinite(pts).all()
                or not ((pts >= 0) & (pts < [image.shape[1], image.shape[0]])).all()
            ):
                raise ValueError(f"Invalid source pixel in {fid}, {name}")
            markings[name] = pts
            point_rows.extend(
                (fid, name, i, float(x), float(y)) for i, (x, y) in enumerate(pts)
            )
        counts = {name: len(pts) for name, pts in markings.items()}
        n_arc = sum(n for name, n in counts.items() if "circle" in name.lower())
        n_straight = sum(counts.values()) - n_arc
        all_sift = (
            np.concatenate(endpoints[fid]) if endpoints[fid] else np.empty((0, 2))
        )
        unique_sift = np.unique(all_sift, axis=0)
        raw, ref = ({k: np.asarray(camera[k], dtype=float) for k in ("K", "w2c", "dist_coeffs")}
                    for camera in (source["initial"], source["refined"]))
        gb = source["global"]
        observed = np.asarray(gb["pts2d"], dtype=float).reshape(-1, 2)
        world = np.asarray(gb["pts3d"], dtype=float).reshape(-1, 3)
        worlds = (fitted_anchors(world, gb["kpidx"], initial_pitch),
                  np.asarray(source["gbpts_3d"], dtype=float).reshape(-1, 3))
        if any(len(w) != len(observed) for w in worlds):
            raise ValueError(f"Unpaired global observations for frame {fid}")
        active = np.ones(len(observed), dtype=bool) if gb.get("observation_weights") is None else (
            np.asarray(gb["observation_weights"]) > 0)
        if "initial_global_xy" in source:
            initial_active = np.asarray(source["input_observation_weights"]) > 0
            observations = (np.asarray(source["initial_global_xy"], dtype=float).reshape(-1, 2)[initial_active],
                            observed[active])
            normals = np.asarray(gb["image_normals"], dtype=float).reshape(-1, 2)[active]
            worlds = worlds[0][initial_active], worlds[1][active]
        else:
            observations = observed[active], observed[active]
            worlds = tuple(w[active] for w in worlds)
            normals = None
        initial_angles = source["initial"].get("camera_params")
        if initial_angles is None:
            initial_angles = camera_params_from_K_w2c(raw["K"], raw["w2c"], image.shape[0])
        camera_info = {
            "initial": camera_readout(
                raw["K"], initial_angles, raw["dist_coeffs"], init_tripod, init_poly,
                distortion_variable=init_variable,
            ),
            "refined": camera_readout(
                ref["K"],
                source["refined"]["camera_params"],
                ref["dist_coeffs"],
                final_tripod,
                final_poly,
                distortion_variable=final_variable,
            ),
        }
        text_lines = [camera_text_lines(info) for info in camera_info.values()]
        errors = []
        drawn_observations = []
        for side_index, (camera, world, observed) in enumerate(zip((raw, ref), worlds, observations)):
            projected = project(
                world, camera["K"], camera["w2c"], camera["dist_coeffs"]
            )
            if side_index == 1 and normals is not None:
                single = np.any(normals != 0., axis=1)
                # The observed location along the stripe is unknown. Show the
                # foot on its native-image tangent, including in undistorted views.
                signed = np.sum((projected[single] - observed[single]) * normals[single], axis=1)
                observed[single] = projected[single] - signed[:, None] * normals[single]
            drawn_observations.append(observed)
            errors.append(float(np.linalg.norm(projected - observed, axis=1).mean()) if len(observed) else None)
        row = dict(
            frame_id=fid,
            straight=n_straight,
            arc=n_arc,
            markings=counts,
            before_px=errors[0],
            after_px=errors[1],
            refined_pitch_width_m=pitch.width_m,
            global_count=len(observed),
            camera_info=camera_info,
            sift_unique=len(unique_sift),
            sift_observations=len(all_sift),
            pair_view=f"sift_pairs.html?frame={fid}" if len(all_sift) else None,
        )
        if pitch.version:
            row.update(refined_pitch_length_m=pitch.length_m, pitch_geometry_version=pitch.version,
                       penalty_arc_center_offsets_m=pitch.penalty_arc_center_offsets_m)
        for label, lines, err, observed in zip(("INITIAL", "REFINED"), text_lines, errors, drawn_observations):
            camera_log.append(
                f"{fid:05d} {label} | {len(observed)} global anchors | reprojection "
                + ("N/A" if err is None else f"{err:.3f} px") + " | "
                + " | ".join(lines)
            )
        for undistorted, folder in ((False, "distorted"), (True, "undistorted")):
            panels = {True: [], False: []}
            for side, camera, error, world, panel_pitch, observed in zip(
                    ("initial", "refined"), (raw, ref), errors, worlds, (initial_pitch, pitch), drawn_observations):
                K, dist = camera["K"], camera["dist_coeffs"]
                base = field_view(image, camera, undistorted, pitch=panel_pitch)
                observed_view = (
                    undistort_2d_points(observed, K, dist) if undistorted and len(observed) else observed
                )
                projected_view = project(
                    world, K, camera["w2c"], None if undistorted else dist
                )
                sift_view = (
                    undistort_2d_points(unique_sift, K, dist)
                    if undistorted and len(unique_sift)
                    else unique_sift
                )
                line_pixels = [
                    (name, undistort_2d_points(pts, K, dist) if undistorted else pts)
                    for name, pts in markings.items()
                ]
                label, suffix = (
                    ("ORIGINAL", "init") if side == "initial" else ("REFINED", "opt")
                )
                title = f"{fid:05d} {label}" + (" undistorted" if undistorted else "")
                for include_sift in (False, True):
                    panel = base if include_sift else base.copy()
                    if include_sift:
                        draw_sift_points(panel, sift_view)
                    for name, pixels in line_pixels:
                        for pixel in pixels:
                            draw_marker(panel, pixel, "circle" in name.lower())
                    draw_global_keypoints(panel, observed_view, projected_view)
                    draw_frame_readout(
                        panel,
                        title,
                        error,
                        camera_info[side],
                        loc_count=len(unique_sift) if include_sift else None,
                        tri_label=f"tripod({suffix})",
                        poly_label=f"distort poly({suffix})",
                    )
                    panels[include_sift].append(panel)

            filename = f"{fid:05d}_{'undistort_' if undistorted else ''}compare.jpg"
            for include_sift, halves in panels.items():
                key = folder if include_sift else f"{folder}_no_sift"
                relative = f"{key}/{filename}"
                ok, jpeg = cv2.imencode(".jpg", np.hstack(halves), [cv2.IMWRITE_JPEG_QUALITY, 94])
                if not ok:
                    raise OSError(f"Failed to save {out / relative}")
                (out / relative).write_bytes(jpeg.tobytes())
                row[key] = relative
                if include_sift:
                    # Keep previously shared *_sift JPEG links pointing at the current combined image.
                    alias = f"{folder}_sift/{filename}"
                    shutil.copyfile(out / relative, out / alias)
                    row[f"{folder}_sift"] = alias
        frames.append(row)
    frames.sort(key=lambda r: r["frame_id"])
    with (out / "line_observations.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(
            ("frame_id", "marking", "sample_index", "x_distorted_px", "y_distorted_px")
        )
        writer.writerows(point_rows)
    (out / "frames.json").write_text(
        json.dumps(
            {"input_fingerprint": fingerprint, "frames": frames},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    export_pair_gallery(out, None, pairs, load_image=load_image)
    write_gallery(out, frames)
    log_text = "\n".join(camera_log) + "\n"
    (out / "camera_parameters.txt").write_text(log_text, encoding="utf-8")
    print(log_text, end="")
    print(
        f"Rendered {len(frames)} frames with {len(point_rows)} line observations and "
        f"{sum(len(pair['pts_cur']) for pair in pairs)} SIFT correspondences on {len(pairs)} pairs. {out}"
    )
