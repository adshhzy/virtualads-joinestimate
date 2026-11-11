"""Side-by-side raw and hollow-point crops for selected SoccerLSD center-circle observations."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from analysis.lsd_audit.audit_stripes import measure
from analysis.lsd_audit.render_examples import INK, MUTED, PAPER, draw_text


CASES = [
    (13714, 1, "白漆中心清楚", "球场右侧仍可见部分中圈。"),
    (39873, 5, "上弧与白漆对齐", "同帧右下弧见下一行。"),
    (39873, 9, "同帧右下弧偏到草地", "白色弧线在采样点的右下方。"),
    (56137, 2, "另一帧的下弧也偏移", "同帧上弧样本 3 的偏差约 0.2 px。"),
    (11502, 2, "漆线在默认搜索范围外", "扩展搜索得到同一条清晰白漆。"),
    (11502, 0, "中线与字幕边缘相邻", "剖面出现多个候选，中心不确定。"),
    (55174, 6, "球员头部遮挡中圈", "两侧可见白漆，点处无法直接读数。"),
    (152927, 8, "两名球员遮挡弧线", "可见弧线进入球员区域，点处无法直接读数。"),
]

CYAN = "#00f2ff"


def draw_ring(draw, center, radius):
    x, y = center
    draw.ellipse(
        (x - radius - 1, y - radius - 1, x + radius + 1, y + radius + 1),
        outline="#18252a",
        width=2,
    )
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius), outline=CYAN, width=2
    )


def clip_origin(p, im, size):
    return np.clip(
        np.round(p).astype(int) - np.array(size) // 2, [0, 0], np.array(im.size) - size
    )


def details(data, out, rows):
    lookup = {(int(x["frame"]), int(x["sample"])): x for x in rows}
    page = Image.new("RGB", (1190, 1195), PAPER)
    draw = ImageDraw.Draw(page)
    draw_text(draw, (24, 10), "中圈采样点与真实转播画面", 28, bold=True)
    draw_text(
        draw,
        (24, 58),
        "每组左侧为未经标注的原图，右侧仅加空心圈。圈心是检测点，同一裁剪均放大 2 倍。",
        17,
    )
    records = []
    for i, (fid, j, title, caption) in enumerate(CASES):
        r = lookup[(fid, j)]
        p = np.array([float(r["x"]), float(r["y"])])
        n = np.array([float(r["nx"]), float(r["ny"])])
        source = Image.open(data / "warmup_frames" / f"{fid:05d}.png").convert("RGB")
        w, h = 130, 82
        left, top = clip_origin(p, source, (w, h))
        crop = source.crop((left, top, left + w, top + h)).resize(
            (2 * w, 2 * h), Image.Resampling.BILINEAR
        )
        vis = crop.copy()
        draw_ring(ImageDraw.Draw(vis), (p - np.array([left, top]) + 0.5) * 2 - 0.5, 8)
        x = 24 + (i % 2) * 577
        y = 107 + (i // 2) * 268
        draw_text(draw, (x, y), f"{fid:05d}  ·  {title}", 20, bold=True)
        page.paste(crop, (x, y + 36))
        page.paste(vis, (x + 269, y + 36))
        estimate = float(r["offset_px"]) if r["status"] == "supported" else None
        method = "standard_profile" if estimate is not None else "not_measurable"
        scans = []
        if (fid, j) == (11502, 2):
            pixels = np.array(source)
            for shift in (10, 14, 18, 22):
                s = measure(pixels, p + n * shift, n)
                scans.append(
                    dict(
                        shift=shift,
                        status=s["status"],
                        distance_from_point_px=(
                            s["offset_px"] + shift
                            if s["offset_px"] is not None
                            else None
                        ),
                        contrast=s["contrast"],
                        tangential_spread_px=s["agreement_px"],
                    )
                )
            if (
                all(v["status"] == "supported" for v in scans)
                and np.ptp([v["distance_from_point_px"] for v in scans]) < 1
            ):
                estimate = scans[0]["distance_from_point_px"]
                method = "extended_profile"
        distance = (
            f"距漆线中心约 {abs(estimate):.1f} px"
            if estimate is not None
            else "漆线中心不确定"
        )
        draw_text(
            draw,
            (x, y + 205),
            f"样本 {j} · 原图 ({p[0]:.0f}, {p[1]:.0f}) · {distance}",
            16,
            INK,
        )
        draw_text(draw, (x, y + 231), caption, 15, MUTED)
        records.append(
            dict(
                frame=fid,
                sample=j,
                xy=p.tolist(),
                normal=n.tolist(),
                visual=title,
                caption=caption,
                source_profile_status=r["status"],
                method=method,
                absolute_distance_px=None if estimate is None else abs(estimate),
                ridge_xy=None if estimate is None else (p + n * estimate).tolist(),
                extended_profile_checks=scans,
            )
        )
    page.save(out / "visual_examples_details.jpg", quality=95, subsampling=0)
    return records


def context(data, out, rows):
    byframe = defaultdict(list)
    for r in rows:
        byframe[int(r["frame"])].append(r)
    examples = [
        (13714, "部分中圈在画内"),
        (39873, "上弧贴线，右下弧偏向草地"),
        (11502, "近侧圆弧靠近字幕"),
        (55174, "球员经过圆弧"),
    ]
    page = Image.new("RGB", (1170, 1530), PAPER)
    draw = ImageDraw.Draw(page)
    draw_text(draw, (22, 10), "中圈在整帧中的位置", 28, bold=True)
    draw_text(
        draw,
        (22, 56),
        "左列是原图。右列在同一张原图上标出当帧返回的中圈采样点。",
        17,
    )
    for i, (fid, title) in enumerate(examples):
        x, y = 22, 106 + i * 350
        draw_text(
            draw,
            (x, y),
            f"帧 {fid:05d} · {title} · {len(byframe[fid])} 个采样记录",
            18,
            bold=True,
        )
        source = Image.open(data / "warmup_frames" / f"{fid:05d}.png").convert("RGB")
        size = (552, 310)
        im = source.resize(size, Image.Resampling.LANCZOS)
        vis = im.copy()
        g = ImageDraw.Draw(vis)
        for r in byframe[fid]:
            q = (np.array([float(r["x"]), float(r["y"])]) + 0.5) * np.array(
                size
            ) / source.size - 0.5
            draw_ring(g, q, 3.8)
        page.paste(im, (x, y + 30))
        page.paste(vis, (x + 570, y + 30))
    page.save(out / "visual_examples_context.jpg", quality=94, subsampling=0)


def arc_side_summary(rows):
    """Compare shifts along outward ellipse normals, preserving frame-level pairing."""
    distinct = {}
    for r in rows:
        if r["status"] == "supported":
            key = (int(r["frame"]), round(float(r["x"]), 1), round(float(r["y"]), 1))
            distinct.setdefault(key, r)
    by_side = defaultdict(list)
    by_frame = defaultdict(lambda: defaultdict(list))
    for (fid, _, _), r in distinct.items():
        ny = float(r["ny"])
        side = "upper" if ny < -0.5 else "lower" if ny > 0.5 else "flank"
        shift = float(r["offset_px"])
        by_side[side].append(shift)
        by_frame[fid][side].append(shift)
    paired = []
    for fid, v in sorted(by_frame.items()):
        if min(len(v["upper"]), len(v["lower"])) >= 2:
            upper, lower = float(np.median(v["upper"])), float(np.median(v["lower"]))
            paired.append(
                dict(
                    frame=fid, upper=upper, lower=lower, lower_minus_upper=lower - upper
                )
            )
    deltas = [p["lower_minus_upper"] for p in paired]
    return dict(
        distinct_supported=len(distinct),
        by_side={
            k: dict(
                n=len(v),
                signed_median_px=float(np.median(v)),
                abs_median_px=float(np.median(np.abs(v))),
                abs_p90_px=float(np.percentile(np.abs(v), 90)),
            )
            for k, v in by_side.items()
        },
        frames_paired=len(paired),
        frames_lower_gt_upper=sum(d > 0 for d in deltas),
        median_lower_minus_upper_px=float(np.median(deltas)) if deltas else None,
        by_frame=paired,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    selected = args.data / "joint_refine_result/analysis/lsd_audit/confidence_rows.csv"
    with selected.open(encoding="utf8", newline="") as src:
        rows = [r for r in csv.DictReader(src) if r["kind"] == "arc"]
    records = details(args.data, args.out, rows)
    context(args.data, args.out, rows)
    (args.out / "visual_examples.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf8"
    )
    sides = {
        "definitions": "Only photographically supported profiles; unique (frame, x, y rounded to 0.1 pixel); upper outward normal ny < -0.5, lower ny > 0.5. Frame pairing requires at least two observations per side. Positive = outward from fitted ellipse toward observed paint.",
        "all": arc_side_summary(rows),
        "outside_boxes_and_possible_graphics": arc_side_summary(
            [
                r
                for r in rows
                if r["inside_box"] == "False" and r["screen_zone"] == "other"
            ]
        ),
    }
    (args.out / "visual_examples_arc_sides.json").write_text(
        json.dumps(sides, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
