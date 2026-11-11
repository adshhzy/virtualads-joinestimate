"""Build an offline 52-frame gallery from the actual fitted panels and line measurements."""
import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np


def url(path, output):
    if not path.is_file():
        raise FileNotFoundError(path)
    return quote(os.path.relpath(path, output).replace(os.sep, "/"), safe="/")


def visible_line(endpoints, camera, size):
    """Sample the front of the finite projected field marking; clip each path at the screen."""
    width, height = size
    shift = camera["w2c"][:3, 3]
    camera_ends = np.asarray(endpoints) @ camera["w2c"][:3, :3].T + shift
    xyz = np.linspace(*camera_ends, num=1537)
    front = xyz[:, 2] > 1e-5
    if not front.any():
        return []
    xyz = xyz[front]
    if len(xyz) < 2:
        return []
    distortion = np.zeros(5)
    distortion[:len(camera["dist_coeffs"])] = camera["dist_coeffs"]
    zero = np.zeros(3)
    pixels = cv2.projectPoints(xyz, zero, zero, camera["K"], distortion)[0].reshape(-1, 2)
    start, diff = pixels[:-1], np.diff(pixels, axis=0)
    good = np.isfinite(start).all(axis=1) & np.isfinite(diff).all(axis=1)
    lo, hi = np.zeros(len(diff)), np.ones(len(diff))
    for axis, upper in ((0, width-1), (1, height-1)):
        parallel = np.abs(diff[:, axis]) < 1e-12
        good &= ~(parallel & ((start[:, axis] < 0) | (start[:, axis] > upper)))
        indices = ~parallel & good
        t0 = -start[indices, axis] / diff[indices, axis]
        t1 = (upper-start[indices, axis]) / diff[indices, axis]
        lo[indices] = np.maximum(lo[indices], np.minimum(t0, t1))
        hi[indices] = np.minimum(hi[indices], np.maximum(t0, t1))
    visible = np.flatnonzero(good & (hi > lo))
    paths = []
    for run in np.split(visible, np.flatnonzero(np.diff(visible) != 1)+1):
        if len(run):
            first = run[0]
            path = np.vstack((start[first]+lo[first]*diff[first], start[run]+hi[run,None]*diff[run]))
            smooth = cv2.approxPolyDP(path.astype(np.float32), 0.04, False).reshape(-1, 2)
            paths.append(np.round(smooth.astype(float), 2).tolist())
    return paths


def numeric(row, key):
    return float(row[key]) if row.get(key) else None


def measured_points(path):
    points = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as fp:
        for row in csv.DictReader(fp):
            item = dict(label=row["label"], id=int(row["sample_index"]), xy=[float(row["x"]),float(row["y"])],
                        status=row["paint_status"])
            if item["status"] == "supported":
                item["paint"] = [numeric(row, "paint_x"), numeric(row, "paint_y")]
            for key in ("v2", "normal"):
                for prefix, suffix in (("", ""), ("paint_", "_paint")):
                    x = numeric(row, prefix+key+"_x")
                    if x is not None:
                        item[key+suffix] = [x, numeric(row, prefix+key+"_y"), numeric(row, prefix+key+"_dist_px")]
                if row.get(key+"_endpoint", "").lower() == "true":
                    item[key+"_endpoint"] = True
            points[int(row["frame_id"])].append(item)
    return points


def camera_data(root):
    frame_records = json.loads((root/"visualization_52/frames.json").read_text(encoding="utf-8"))["frames"]
    panels = {int(row["frame_id"]): row for row in frame_records}
    cameras = {int(row["frame_id"]): row for row in np.load(root/"refined_frames.npy", allow_pickle=True)}
    if cameras.keys() != panels.keys():
        raise ValueError("Complete panels and camera frame IDs differ")
    return panels, cameras


def build(data, output, baseline=None, variant=None, boundary_experiment=False):
    v2 = baseline or data/"joint_refine_result_circle_v2"
    normal = variant or data/"joint_refine_result_circle_normal"
    points = measured_points(output/"points.csv")
    cache = np.load(normal/"analysis/solver_benchmark/problem.npy", allow_pickle=True).item()
    height, width = cache["estimate_kwargs"]["resolution"]
    camera_sets = {key: camera_data(root) for key, root in (("v2", v2), ("normal", normal))}
    frame_ids = list(map(int, cache["frame_ids"]))
    frames = []
    for i, fid in enumerate(frame_ids):
        info = dict(id=fid, w=int(width), h=int(height), points=points.get(fid, []), paths={})
        info["raw"] = url(data/"warmup_frames"/f"{fid:05d}.png", output)
        for key, root in (("v2", v2), ("normal", normal)):
            panels, cameras = camera_sets[key]
            panel = panels[fid]
            gallery = root/"visualization_52"
            info[key] = dict(full=url(gallery/panel["distorted"], output),
                             full_no_sift=url(gallery/panel["distorted_no_sift"], output),
                             standard=url(gallery/"index.html", output)+f"?frame={fid}",
                             global_n=panel["global_count"], sift_n=panel["sift_unique"], arc_n=panel["arc"])
            marks = cache["estimate_kwargs"]["paired_lines_lst"][i]
            for name, measurement in marks.items():
                if name == "Middle circle" or measurement.get("2d_pts") is None:
                    continue
                curve = visible_line(measurement["3d_line"], cameras[fid], (width, height))
                info["paths"].setdefault(name, {})[key] = curve
        expected = camera_sets["normal"][0][fid]["straight"]
        if expected != len(info["points"]):
            raise ValueError(f"{fid} has only {len(info['points'])} of {expected} straight observations")
        frames.append(info)
    frames.sort(key=lambda f: f["id"])
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    if boundary_experiment:
        template = template.replace("旧版 · 地面中圈残差", "基线 V3").replace(
            "新版 · 像素法向中圈残差", "边界约束实验").replace("新版 · 像素法向", "边界约束实验")
        template = template.replace('<a href="paint/examples.png">原图漆心复核</a>',
                                    '<a href="../comparison/report.md">边界实验报告</a>')
        template = template.replace('<a href="paint/focus_frames.png">三个重点帧的实际漆带</a> · <a href="paint/ambiguous.png">无法确认漆心的原图位置</a>',
                                    '同一批直线采样点和原图漆心用于两组相机。')
    elif variant is not None:
        template = template.replace("旧版 · 地面中圈残差", "上一版 · 原直线采样").replace(
            "新版 · 像素法向中圈残差", "本版 · 连续白线采样").replace("新版 · 像素法向", "本版 · 连续白线采样")
        template = template.replace("拟合使用的 LSD 采样点", "本版拟合实际使用的采样点")
        template = template.replace('href="paint/examples.png">原图漆心复核',
                                    'href="../comparison/focus.png">固定漆心对照')
        template = template.replace('<a href="paint/focus_frames.png">三个重点帧的实际漆带</a> · <a href="paint/ambiguous.png">无法确认漆心的原图位置</a>',
                                    '<a href="../comparison/metrics.json">相同白漆位置的比较</a>。底图显示各自实际观测，误差连线均从本版采样点或其可确认漆心出发。')
    payload = json.dumps(frames, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    (output/"index.html").write_text(template.replace("__GALLERY_FRAMES__", payload), encoding="utf-8")
    print(f"{len(frames)} frames / {sum(len(f['points']) for f in frames)} sample vectors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="D:/work_data/virtualAds_data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--variant", type=Path)
    parser.add_argument("--boundary-experiment", action="store_true", help="Label the V3 and boundary refit panels.")
    args = parser.parse_args()
    build(args.data, args.output or (args.variant or args.data/"joint_refine_result_circle_normal")/"straight_line_review",
          args.baseline, args.variant, args.boundary_experiment)
