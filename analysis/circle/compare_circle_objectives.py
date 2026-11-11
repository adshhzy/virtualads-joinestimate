"""Compare ground and image-normal fits on identical observations in original pixels."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np

from analysis.circle.center_circle_metrics import PhysicalCircle, write_csv
from analysis.circle.compare_circle_calibrations import load_solution, painted, visible_paths

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils import project, unproject


CACHE = Path("analysis/solver_benchmark/problem.npy")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assert_same_inputs(a, b):
    np.testing.assert_array_equal(a["frame_ids"], b["frame_ids"])
    x, y = a["estimate_kwargs"], b["estimate_kwargs"]
    for key in ("resolution", "tripod_params_init", "distort_params_init", "camera_params_init"):
        np.testing.assert_array_equal(x[key], y[key])
    for key in ("pts3d", "pts2d", "kpidx"):
        for first, second in zip(x["gb_matching_dict"][key], y["gb_matching_dict"][key], strict=True):
            np.testing.assert_array_equal(first, second)
    if x["loc_matching_dict"].keys() != y["loc_matching_dict"].keys():
        raise ValueError("SIFT pair identities changed")
    for edge, (source, target) in x["loc_matching_dict"].items():
        first, second = y["loc_matching_dict"][edge]
        np.testing.assert_array_equal(source, first)
        np.testing.assert_array_equal(target, second)
    for first, second in zip(x["paired_lines_lst"], y["paired_lines_lst"], strict=True):
        if first.keys() != second.keys():
            raise ValueError("The marking labels changed")
        for label, record in first.items():
            np.testing.assert_array_equal(record["2d_pts"], second[label]["2d_pts"])
            key = "3d_circle" if "circle" in label else "3d_line"
            for x1, x2 in zip(record[key], second[label][key], strict=True):
                np.testing.assert_array_equal(x1, x2)


def camera_args(camera):
    return camera["K"], camera["w2c"], camera["dist_coeffs"]


def transfer_error(source_pixels, target_pixels, source_camera, target_camera):
    world, _ = unproject(source_pixels, *camera_args(source_camera), grounding=False)
    predicted = project(world, *camera_args(target_camera))
    return np.linalg.norm(predicted - target_pixels, axis=1)


def sample_stats(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return dict(count=0, mean=None, median=None, rms=None, p90=None, p95=None)
    if not np.isfinite(values).all():
        raise ValueError("Undefined image-plane error")
    return dict(count=int(values.size), mean=float(values.mean()), rms=float(np.sqrt(np.mean(values**2))),
                median=float(np.median(values)), p90=float(np.percentile(values, 90)),
                p95=float(np.percentile(values, 95)))


def paired_stats(baseline, candidate):
    previous, current = sample_stats(baseline), sample_stats(candidate)
    if previous["count"] != current["count"]:
        raise ValueError("Unequal observations for the two fits")
    n = previous["count"]
    return dict(count=n, old=previous, new=current,
                delta_mean=None if n == 0 else current["mean"] - previous["mean"])


def row_stats(row, name, a, b):
    s = paired_stats(a, b)
    row[name + "_n"] = s["count"]
    row[name + "_ground_px"] = s["old"]["mean"]
    row[name + "_normal_px"] = s["new"]["mean"]
    row[name + "_delta_px"] = s["delta_mean"]


def evaluate_frames(cache, ground, normal):
    ids = list(map(int, cache["frame_ids"]))
    args = cache["estimate_kwargs"]
    globals_ = args["gb_matching_dict"]
    fitted = args["paired_lines_lst"]
    errors = {fid: {"anchors": [[], []], "sift": [[], []], "circle": [[], []]} for fid in ids}
    arc_points = {}
    point_rows = []
    for i, fid in enumerate(ids):
        observed = globals_["pts2d"][i]
        world = globals_["pts3d"][i]
        marking = fitted[i].get("Middle circle")
        pts = np.asarray(marking["2d_pts"]) if marking is not None else np.empty((0, 2))
        arc_points[fid] = pts
        for variant, cameras in enumerate((ground, normal)):
            prediction = project(world, *camera_args(cameras[fid])) if len(world) else np.empty((0, 2))
            errors[fid]["anchors"][variant].extend(np.linalg.norm(prediction - observed, axis=1))
            if len(pts):
                center, radius = marking["3d_circle"]
                circle = PhysicalCircle(cameras[fid], center, radius)
                errors[fid]["circle"][variant].extend(abs(circle.nearest(pt)[0]) for pt in pts)
        for j, (x, y) in enumerate(pts):
            point_rows.append(dict(frame_id=fid, sample_index=j, observed_x=x, observed_y=y,
                                   ground_abs_px=errors[fid]["circle"][0][j],
                                   normal_abs_px=errors[fid]["circle"][1][j]))
    pairs = []
    for (i, j), (p, q) in args["loc_matching_dict"].items():
        src, dst = ids[i], ids[j]
        row = dict(frame_i=src, frame_j=dst, matches=len(p))
        forward, reverse = [], []
        for variant, cameras in enumerate((ground, normal)):
            f = transfer_error(p, q, cameras[src], cameras[dst])
            r = transfer_error(q, p, cameras[dst], cameras[src])
            forward.append(f)
            reverse.append(r)
            errors[dst]["sift"][variant].extend(f)
            errors[src]["sift"][variant].extend(r)
        row_stats(row, "forward", *forward)
        row_stats(row, "reverse", *reverse)
        row_stats(row, "bidirectional", *(np.concatenate([f, r]) for f, r in zip(forward, reverse)))
        pairs.append(row)
    frame_rows = []
    pooled = {}
    for fid in sorted(ids):
        row = {"frame_id": fid}
        for field, (a, b) in errors[fid].items():
            row_stats(row, field, a, b)
        frame_rows.append(row)
    for field in ("anchors", "sift", "circle"):
        a, b = (np.concatenate([row[field][i] for row in errors.values()]) for i in range(2))
        stats = paired_stats(a, b)
        deltas = [r[field + "_delta_px"] for r in frame_rows if r[field + "_n"]]
        stats["frames_with_observations"] = len(deltas)
        stats["frames_mean_increased"] = sum(d > 0 for d in deltas)
        stats["frames_mean_decreased"] = sum(d < 0 for d in deltas)
        if deltas:
            eligible = [r for r in frame_rows if r[field + "_n"]]
            worst = max(eligible, key=lambda r: r[field + "_delta_px"])
            stats["largest_frame_mean_delta"] = dict(frame_id=worst["frame_id"], n=worst[field + "_n"],
                                                    delta_px=worst[field + "_delta_px"])
        pooled[field] = stats
    return frame_rows, pairs, point_rows, pooled, arc_points


def draw_point_layer(image, points):
    for x, y in np.rint(points).astype(int):
        vertices = np.array([[x, y-6], [x+6, y], [x, y+6], [x-6, y]], np.int32)
        for color, thickness in (((35, 35, 35), 4), ((42, 237, 245), 2)):
            cv2.polylines(image, [vertices], True, color, thickness, cv2.LINE_AA)


def render_frames(data, out, frame_rows, ground, normal, points):
    for directory in ("images", "with_samples"):
        (out / directory).mkdir(parents=True, exist_ok=True)
    for row in frame_rows:
        fid = row["frame_id"]
        source = data / "warmup_frames" / f"{fid:05d}.png"
        frame = cv2.imread(str(source))
        if frame is None:
            raise FileNotFoundError(source)
        size = frame.shape[1::-1]
        old_paths, old_length, _ = visible_paths(ground[fid], size)
        new_paths, new_length, _ = visible_paths(normal[fid], size)
        row["ground_visible_px"] = old_length
        row["normal_visible_px"] = new_length
        row["raw_url"] = quote(os.path.relpath(source, out).replace(os.sep, "/"), safe="/")
        row["projection_url"] = f"images/{fid:05d}.jpg"
        row["points_url"] = f"with_samples/{fid:05d}.jpg"
        overlay = painted(frame, old_paths, new_paths, {"old", "new"})
        if not cv2.imwrite(str(out / row["projection_url"]), overlay, [cv2.IMWRITE_JPEG_QUALITY, 96]):
            raise OSError(row["projection_url"])
        draw_point_layer(overlay, points[fid])
        if not cv2.imwrite(str(out / row["points_url"]), overlay, [cv2.IMWRITE_JPEG_QUALITY, 96]):
            raise OSError(row["points_url"])


def compare(data, baseline, variant, out):
    old_cache = np.load(baseline / CACHE, allow_pickle=True).item()
    new_cache = np.load(variant / CACHE, allow_pickle=True).item()
    assert_same_inputs(old_cache, new_cache)
    old_fit = load_solution(baseline, old_cache["frame_ids"])
    new_fit = load_solution(variant, new_cache["frame_ids"])
    frames, pairs, points, pooled, samples = evaluate_frames(old_cache, old_fit, new_fit)
    for directory, label in ((baseline, "old"), (variant, "new")):
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        for metric, key in (("anchors", "reprojection_error_after_px"), ("sift", "loc_reproj_error_after_px")):
            np.testing.assert_allclose(pooled[metric][label]["mean"], summary[key], rtol=1e-7, atol=1e-8)
    pair_changes = [row["bidirectional_delta_px"] for row in pairs]
    worst_pair = max(pairs, key=lambda row: row["bidirectional_delta_px"])
    summary = dict(baseline=str(baseline), variant=str(variant), metrics_px=pooled,
                   frames=len(frames), sift_pairs=len(pairs), sift_matches=sum(row["matches"] for row in pairs),
                   sift_pairs_mean_increased=sum(d > 0 for d in pair_changes),
                   sift_pairs_mean_decreased=sum(d < 0 for d in pair_changes),
                   largest_sift_pair_mean_delta={key: worst_pair[key] for key in
                                                 ("frame_i", "frame_j", "matches", "bidirectional_delta_px")},
                   sha256={f"{label}_{p.name}": sha256(root / p) for label, root in
                           (("ground", baseline), ("normal", variant)) for p in (CACHE, Path("refined_frames.npy"))},
                   definitions={"anchors": "Unweighted Euclidean reprojection distance for every global keypoint.",
                                "sift": "Euclidean transfer error on the receiving image; both directions counted.",
                                "circle": "In-fit paint centers, absolute distance to the distorted physical circle."})
    render_frames(data, out, frames, old_fit, new_fit, samples)
    write_csv(out / "frame_metrics.csv", frames)
    write_csv(out / "sift_pair_metrics.csv", pairs)
    write_csv(out / "fit_circle_points.csv", points)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    template = Path(__file__).with_name("circle_objective_gallery.html").read_text(encoding="utf-8")
    html = template.replace("__FRAME_DATA__", json.dumps(frames, ensure_ascii=True, allow_nan=False))
    html = html.replace("__POOLED_DATA__", json.dumps(pooled, ensure_ascii=True, allow_nan=False))
    (out / "index.html").write_text(html, encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("D:/work_data/virtualAds_data"))
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--variant", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = args.data.resolve()
    baseline = (args.baseline or data / "joint_refine_result_circle_v2").resolve()
    variant = (args.variant or data / "joint_refine_result_circle_normal").resolve()
    out = (args.out or variant / "comparison").resolve()
    if baseline == variant or out.is_relative_to(baseline):
        raise ValueError("Use a distinct variant/output directory to preserve the baseline")
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(compare(data, baseline, variant, out), indent=2))


if __name__ == "__main__":
    main()
