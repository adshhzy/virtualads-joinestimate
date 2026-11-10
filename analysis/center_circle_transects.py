"""Measure visible painted arcs independently of the detector and the two camera solutions."""

import argparse
import csv
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import project


# Chosen on unmarked original frames. (Frame, coordinate read, fixed coordinate,
# approximate white-band center). Inspect the five adjacent transects around each pixel.
STATIONS = [
    (151438, "x", 577, 446),
    (151438, "y", 260, 517),
    (8442, "x", 648, 515),
    (8442, "y", 1040, 512),
    (8442, "y", 980, 790),
    (39934, "x", 392, 657),
    (39934, "y", 1090, 277),
    (39934, "y", 1070, 512),
    (39934, "x", 394, 1824),
]


def paint_center(gray, coord, fixed, estimate):
    view = gray.T if coord == "x" else gray
    positions = np.arange(estimate - 10, estimate + 11)
    profile = view[positions, fixed - 2 : fixed + 3].mean(axis=1)
    peak = int(np.argmax(profile))
    edges = []
    for side in (1, -1):
        values = profile[::side]
        pos = positions[::side]
        stop = peak if side == 1 else len(profile) - peak - 1
        threshold = (values[stop] + np.median(values[:3])) / 2
        idx = np.where(values[:stop] <= threshold)[0][-1]
        edges.append(
            float(
                np.interp(threshold, values[idx : idx + 2], [0, 1])
                * (pos[idx + 1] - pos[idx])
                + pos[idx]
            )
        )
    center = np.mean(edges)
    return np.array([center, fixed] if coord == "x" else [fixed, center]), abs(
        edges[1] - edges[0]
    )


def nearest_on_curve(point, curve):
    seg = np.diff(curve, axis=0)
    frac = np.clip(
        np.einsum("ij,ij->i", point - curve[:-1], seg) / (seg * seg).sum(axis=1), 0, 1
    )
    feet = curve[:-1] + frac[:, None] * seg
    index = np.argmin(np.linalg.norm(feet - point, axis=1))
    return feet[index]


def make_detail(frame, point, samples, curves):
    tiles = []
    # Same 150 x 84 native-pixel region for the raw and both projected views.
    corner = np.rint(point).astype(int) - [75, 42]
    x, y = corner
    for i in range(3):
        crop = frame[y : y + 84, x : x + 150]
        tile = cv2.resize(crop, (375, 210), interpolation=cv2.INTER_LINEAR)
        if i:
            curve = curves[i - 1]
            xy = np.rint((curve - corner + 0.5) * 2.5 - 0.5).astype(np.int32)
            cv2.polylines(
                tile,
                [xy],
                False,
                (26, 169, 250) if i == 1 else (210, 45, 224),
                2,
                cv2.LINE_AA,
            )
            for s in samples:
                cx, cy = np.rint((s - corner + 0.5) * 2.5 - 0.5).astype(int)
                if 0 <= cx < 375 and 0 <= cy < 210:
                    cv2.circle(tile, (cx, cy), 8, (235, 220, 25), 2, cv2.LINE_AA)
            foot = nearest_on_curve(point, curve)
            p, q = np.rint((np.array([point, foot]) - corner + 0.5) * 2.5 - 0.5).astype(
                int
            )
            cv2.line(tile, p, q, (22, 22, 22), 3, cv2.LINE_AA)
            cv2.line(tile, p, q, (245, 245, 245), 1, cv2.LINE_AA)
        tiles.append(Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)))
    return tiles


def run(data):
    result = data / "joint_refine_result"
    out = result / "analysis/center_circle_review"
    out.mkdir(parents=True, exist_ok=True)
    cache = np.load(
        result / "analysis/solver_benchmark/problem.npy", allow_pickle=True
    ).item()
    samples = dict(
        zip(cache["frame_ids"], cache["estimate_kwargs"]["paired_lines_lst"])
    )
    refined = {
        int(r["frame_id"]): r
        for r in np.load(result / "refined_frames.npy", allow_pickle=True)
    }
    wanted = {fid for fid, *_ in STATIONS}
    raw = {}
    for f in (data / "warmup_frames_dir").glob("*.npy"):
        r = np.load(f, allow_pickle=True).item()
        if int(r["index"]) in wanted:
            raw[int(r["index"])] = r
    theta = np.linspace(0, 2 * np.pi, 8193)
    world = 9.15 * np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    rows, details = [], []
    for fid, coord, fixed, estimate in STATIONS:
        frame = cv2.imread(str(data / "warmup_frames" / f"{fid:05d}.png"))
        point, width = paint_center(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), coord, fixed, estimate
        )
        curves = [
            project(world, c["K"], c["w2c"], c["dist_coeffs"])
            for c in (raw[fid], refined[fid])
        ]
        distances = [
            float(np.linalg.norm(nearest_on_curve(point, curve) - point))
            for curve in curves
        ]
        rows.append((fid, coord, fixed, estimate, *point, width, *distances))
        if (fid, coord, fixed) in [
            (151438, "x", 577),
            (8442, "y", 980),
            (39934, "y", 1070),
        ]:
            tiles = make_detail(
                frame, point, samples[fid]["Middle circle"]["2d_pts"], curves
            )
            details.append((fid, point, distances, tiles))
    with (out / "independent_transects.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "frame",
                "coordinate_read",
                "fixed_coordinate",
                "visual_seed",
                "paint_x",
                "paint_y",
                "stripe_width_on_transect_px",
                "initial_normal_distance_px",
                "refined_normal_distance_px",
            ]
        )
        w.writerows(rows)
    canvas = Image.new("RGB", (1175, 912), "#f4f5f1")
    draw = ImageDraw.Draw(canvas)

    def font(size):
        return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)

    draw.text((16, 8), "可见中圈白漆与相机投影", font=font(25), fill="#1b312a")
    draw.text(
        (16, 48),
        "同一原图区域放大 2.5 倍。白色短线量出漆带中心到投影的距离，青色圆圈标出求解使用的采样。",
        font=font(19),
        fill="#36504a",
    )
    for j, title in enumerate(("原图白漆", "初始投影（橙）", "联合估计投影（紫）")):
        draw.text((16 + j * 385, 84), title, font=font(20), fill="#223932")
    for i, (fid, point, distances, tiles) in enumerate(details):
        y = 123 + i * 260
        draw.text(
            (16, y),
            f"帧 {fid:05d}    原图坐标 ({point[0]:.1f}, {point[1]:.1f})    偏差 {distances[0]:.1f} → {distances[1]:.1f} px",
            font=font(20),
            fill="#1b312a",
        )
        for j, tile in enumerate(tiles):
            canvas.paste(tile, (16 + j * 385, y + 32))
    canvas.save(out / "paint_projection_details.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("D:/work_data/virtualAds_data")
    )
    run(parser.parse_args().data)
