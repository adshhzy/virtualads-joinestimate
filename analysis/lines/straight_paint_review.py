"""Read native paint profiles at the actual fitted straight-line observations."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analysis.circle.center_circle_metrics import edge_measure
from analysis.circle.center_circle_sample_audit import screen_zone
from analysis.circle.holdout_circle_arcs import image_reading


ZH_MARKS = {
    "Side line bottom":"近侧边线", "Side line left":"左侧端线", "Side line right":"右侧端线",
    "Middle line":"中线", "Big rect. left main":"左侧大禁区前沿", "Big rect. right main":"右侧大禁区前沿",
    "Big rect. left bottom":"左侧大禁区近端", "Big rect. right bottom":"右侧大禁区近端",
    "Small rect. left main":"左侧小禁区前沿", "Small rect. right main":"右侧小禁区前沿",
}


def load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def projected_curve(camera, endpoints):
    world0, world1 = np.asarray(endpoints, dtype=np.float64)
    world = world0 + np.linspace(0, 1, 2049)[:, None] * (world1 - world0)
    mat = camera["w2c"]
    xyz = world @ mat[:3, :3].T + mat[:3, 3]
    distortion = np.zeros(5)
    distortion[:len(camera["dist_coeffs"])] = camera["dist_coeffs"]
    uv = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), camera["K"], distortion)[0].reshape(-1, 2)
    good = (xyz[:, 2] > 1.e-5) & np.isfinite(uv).all(axis=1) & (np.abs(uv).max(axis=1) < 50000)
    idx = np.flatnonzero(good)
    return [uv[group] for group in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(group) > 1]


def text_on(draw, pos, value, size=17, fill="#152d30", bold=False):
    font = ImageFont.truetype(str(Path("C:/Windows/Fonts") / ("msyhbd.ttc" if bold else "msyh.ttc")), size)
    draw.text(pos, value, fill=fill, font=font)


def render_cases(data, output, cases, path, title):
    """Draw old/new projected finite markings on the native crop, leaving the raw tile untouched."""
    ground = data / "joint_refine_result_circle_v2"
    normal = data / "joint_refine_result_circle_normal"
    cams = [{int(r["frame_id"]):r for r in np.load(root/"refined_frames.npy",allow_pickle=True)}
            for root in (ground,normal)]
    cache = np.load(normal/"analysis/solver_benchmark/problem.npy", allow_pickle=True).item()
    marks = dict(zip(cache["frame_ids"],cache["estimate_kwargs"]["paired_lines_lst"],strict=True))
    paper = "#f5f7f2"
    color = ["#bf5d19","#087984"]
    tiles = [(20, "原始画面", "#243c37"), (351, "旧投影", color[0]), (682, "新投影", color[1])]
    canvas = Image.new("RGB", (1021, 115 + 170*len(cases)), paper)
    draw = ImageDraw.Draw(canvas)
    text_on(draw,(19,12),title,27,bold=True)
    text_on(draw,(20,51),"两侧边缘刻线对准读数位置。数值是带畸变原图中的最近像素距离。",16)
    for x, label, col in tiles:
        text_on(draw,(x,84),label,17,col,bold=True)
    for j, case in enumerate(cases):
        fid, label, idx = int(case["frame_id"]), case["label"], int(case["sample_index"])
        measured = case["paint_status"] == "supported"
        p = np.array([float(case[k]) for k in (("paint_x","paint_y") if measured else ("x","y"))])
        dist_keys = ("paint_v2_dist_px","paint_normal_dist_px") if measured else ("v2_dist_px","normal_dist_px")
        distances = [float(case[k]) for k in dist_keys]
        text_y = 116 + j*170
        stamp = f"{fid:05d}　{ZH_MARKS.get(label,label)}　#{idx}"
        text_on(draw,(20,text_y),stamp,17,bold=True)
        text_on(draw,(351,text_y),f"{distances[0]:.1f} px",17,color[0],True)
        text_on(draw,(682,text_y),f"{distances[1]:.1f} px",17,color[1],True)
        rgb = cv2.cvtColor(cv2.imread(str(data/"warmup_frames"/f"{fid:05d}.png")),cv2.COLOR_BGR2RGB)
        w, h = 168, 58
        # Show enough native pixels to see large residuals when the stripe is clear.
        if max(distances) > 23:
            scale = min(3.5, max(distances)/23)
            w, h = round(w*scale), round(h*scale)
        x0 = int(np.clip(np.rint(p[0])-w//2,0,rgb.shape[1]-w))
        y0 = int(np.clip(np.rint(p[1])-h//2,0,rgb.shape[0]-h))
        crop = rgb[y0:y0+h,x0:x0+w]
        panels = [crop]
        for cam, col in zip(cams,((239,140,57),(13,207,216)),strict=True):
            panel = crop.copy()
            curves = projected_curve(cam[fid],marks[fid][label]["3d_line"])
            for coords in curves:
                local = np.rint((coords-[x0,y0])*16).astype(np.int32)
                cv2.polylines(panel,[local],False,col,1,cv2.LINE_AA,shift=4)
            panels.append(panel)
        for (x, _, _), panel in zip(tiles,panels,strict=True):
            view = Image.fromarray(panel).resize((319,109),Image.Resampling.NEAREST)
            y = text_y+27
            canvas.paste(view,(x,y))
            mark_x = x+round((p[0]-x0+.5)*319/w)
            mark_y = y+round((p[1]-y0+.5)*109/h)
            for seg in ((mark_x,y-3,mark_x,y+4),(mark_x,y+105,mark_x,y+111),
                        (x-2,mark_y,x+4,mark_y),(x+314,mark_y,x+320,mark_y)):
                draw.line(seg,fill="#152c2a",width=3)
                draw.line(seg,fill="#fff07c")
        if measured:
            note = f"原图漆心 ({p[0]:.1f}, {p[1]:.1f})　　采样点到漆心 {abs(float(case['paint_offset_px'])):.1f} px"
        else:
            note = f"采样点 ({p[0]:.1f}, {p[1]:.1f})　　此处无法确认漆带中心，仅列采样点误差。"
        text_on(draw,(20,text_y+141),note,14)
    canvas.save(output/"paint"/path)


def illustrate(data, output):
    cases = {(int(row["frame_id"]),row["label"],int(row["sample_index"])):row
             for row in load_rows(output/"points.csv")}
    for reading in load_rows(output/"paint_readings.csv"):
        key = int(reading["frame_id"]),reading["label"],int(reading["sample_index"])
        cases[key].update(reading)
    summaries = [
        ("examples.png","可读白漆上的直线投影误差",
         [(56137,"Middle line",2),(52104,"Big rect. left bottom",3),
          (151406,"Side line bottom",4),(52006,"Side line bottom",5)]),
        ("ambiguous.png","大误差采样点的原图位置",
         [(151645,"Side line bottom",0),(151645,"Side line bottom",6),(151406,"Side line bottom",0)]),
        ("focus_frames.png","三个重点帧的直线与白漆",
         [(151438,"Side line bottom",4),(8442,"Middle line",1),(39934,"Middle line",1)]),
    ]
    for name, title, ids in summaries:
        render_cases(data,output,[cases[identity] for identity in ids],name,title)


def output_csv(path, rows):
    stage = path.with_suffix(".stage.csv")
    with stage.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(stage, path)


def fitted_normal(points, index):
    # Use the local direction of the actual image observations independently of either camera.
    diff = points[min(index + 1, len(points) - 1)] - points[max(index - 1, 0)]
    length = np.linalg.norm(diff)
    return np.array([-diff[1], diff[0]]) / length if length > 1.e-6 else None


def read_native_images(data, output, result=None):
    result = result or data / "joint_refine_result_circle_normal"
    cache = np.load(result / "analysis/solver_benchmark/problem.npy",
                    allow_pickle=True).item()
    boxes_by_id = {}
    for path in (data / "warmup_frames_dir").glob("*.npy"):
        frame = np.load(path, allow_pickle=True).item()
        boxes_by_id[int(frame["index"])] = np.asarray(frame["bboxes"]).reshape(-1, 4)
    rows = []
    for fid, marks in zip(cache["frame_ids"], cache["estimate_kwargs"]["paired_lines_lst"], strict=True):
        path = data / "warmup_frames" / f"{fid:05d}.png"
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        boxes = boxes_by_id[int(fid)]
        for label, mark in marks.items():
            if "circle" in label or mark["2d_pts"] is None:
                continue
            samples = np.asarray(mark["2d_pts"], dtype=np.float64)
            for i, point in enumerate(samples):
                normal = fitted_normal(samples, i)
                row = dict(frame_id=int(fid), label=label, sample_index=i, x=point[0], y=point[1],
                           paint_status="degenerate_tangent", paint_x=None, paint_y=None, paint_offset_px=None,
                           width_px=None, scan_spread_px=None, method_difference_px=None, contrast=None,
                           screen_zone=screen_zone(*point))
                if normal is not None:
                    evidence = image_reading(image, point, normal, boxes)
                    if evidence is not None:
                        offset = (evidence["gradient_offset"] + evidence["halfheight_offset"]) / 2
                        x, y = point + offset * normal
                        row.update(paint_status="supported", paint_x=x, paint_y=y, paint_offset_px=float(offset),
                                   **{k: evidence[k] for k in ("width_px", "scan_spread_px",
                                                               "method_difference_px", "contrast")})
                    else:
                        basic = edge_measure(image, point, normal, boxes, row["screen_zone"])
                        reason = basic["edge_status"]
                        row["paint_status"] = "strict_checks_inconclusive" if reason == "supported" else reason
                rows.append(row)
    expected = sum(len(m["2d_pts"]) for frame in cache["estimate_kwargs"]["paired_lines_lst"] for label,m in frame.items()
                   if "circle" not in label and m.get("2d_pts") is not None)
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} fitted straight points, found {len(rows)}")
    output_csv(output / "paint_readings.csv", rows)
    supported = [row for row in rows if row["paint_status"] == "supported"]
    statuses = dict(Counter(row["paint_status"] for row in rows))
    summary = dict(observations=len(rows), supported=len(supported), frames=len(set(r["frame_id"] for r in supported)),
                   status_counts=statuses, median_abs_sample_to_paint_px=float(np.median(
                       [abs(r["paint_offset_px"]) for r in supported])),
                   per_label={label:dict(total=len(group),supported=sum(row["paint_status"]=="supported" for row in group))
                              for label in sorted(set(r["label"] for r in rows)) for group in
                              [[r for r in rows if r["label"] == label]]})
    (output / "paint/readout.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["measure", "illustrate"], nargs="?", default="measure")
    parser.add_argument("--data", type=Path, default=Path("D:/work_data/virtualAds_data"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    output = args.out or (args.result or args.data / "joint_refine_result_circle_normal") / "straight_line_review"
    (output / "paint").mkdir(parents=True, exist_ok=True)
    if args.mode == "illustrate":
        illustrate(args.data, output)
    else:
        read_native_images(args.data, output, args.result)


if __name__ == "__main__":
    main()
