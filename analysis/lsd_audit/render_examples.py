"""Render raw and annotated source crops from audit_stripes.py's per-point results."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


CASES = [
    (151438, "Middle line", 3, "中线：清晰的白漆"),
    (52104, "Middle circle", 0, "中圈：圆弧与拟合点对齐"),
    (8442, "Middle circle", 9, "中圈：拟合点偏离漆线"),
    (52038, "Middle line", 4, "中线：可辨认的横向偏移"),
    (12124, "Big rect. left main", 2, "禁区线：球员遮挡"),
    (151438, "Side line bottom", 7, "边线：转播图标遮挡"),
]
INK = "#1C2D30"
TEAL = "#007768"
BLUE = "#0078E0"
ORANGE = "#F67514"
MUTED = "#56686D"
PAPER = "#F4F7F5"


def font(size, bold=False):
    path = Path("C:/Windows/Fonts") / ("msyhbd.ttc" if bold else "msyh.ttc")
    return ImageFont.truetype(str(path), size)


def draw_text(draw, xy, value, size=16, color=INK, bold=False):
    draw.text(xy, value, fill=color, font=font(size, bold), stroke_width=0)


def circle(draw, xy, radius, fill, width=2):
    x, y = xy
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        outline="white",
        width=width + 2,
    )
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius), outline=fill, width=width
    )


def cross(draw, xy, radius, fill, width=2):
    x, y = xy
    for color, thick in [("white", width + 2), (fill, width)]:
        draw.line([(x - radius, y), (x + radius, y)], fill=color, width=thick)
        draw.line([(x, y - radius), (x, y + radius)], fill=color, width=thick)


def frame_image(data, fid):
    return Image.open(data / "warmup_frames" / f"{fid:05d}.png").convert("RGB")


def detail_panel(rows, data, out):
    width, height = 1152, 934
    page = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(page)
    draw_text(draw, (24, 12), "白线采样点在原始转播画面中的位置", 29, bold=True)
    draw_text(
        draw,
        (25, 60),
        "每组左侧为原图，右侧使用同一裁剪和 2× 放大。偏差按原图像素计。",
        18,
    )
    circle(draw, (38, 103), 8, BLUE)
    draw_text(draw, (56, 88), "检测采样点", 17)
    cross(draw, (235, 103), 6, ORANGE)
    draw_text(draw, (250, 88), "图像剖面测得的白漆中心", 17)
    draw_text(draw, (600, 88), "无法可靠估计时，只标检测点。", 16, MUTED)
    lookup = {(int(r["frame"]), r["marking"], int(r["sample"])): r for r in rows}
    for i, (fid, name, idx, title) in enumerate(CASES):
        r = lookup[(fid, name, idx)]
        x = 24 + (i % 2) * 562
        y = 132 + (i // 2) * 264
        draw_text(draw, (x, y), title, 21, bold=True)
        p = np.array([float(r["x"]), float(r["y"])])
        image = frame_image(data, fid)
        origin = np.clip(
            np.round(p).astype(int) - [65, 42],
            [0, 0],
            [image.width - 130, image.height - 84],
        )
        crop = image.crop(
            (origin[0], origin[1], origin[0] + 130, origin[1] + 84)
        ).resize((260, 168), Image.Resampling.BILINEAR)
        local = (p - origin + 0.5) * 2 - 0.5
        annotation = crop.copy()
        ann = ImageDraw.Draw(annotation)
        circle(ann, local, 8, BLUE)
        if r["status"] == "supported":
            center = local + 2 * float(r["offset_px"]) * np.array(
                [float(r["nx"]), float(r["ny"])]
            )
            cross(ann, center, 5, ORANGE)
            label = f"偏差 {abs(float(r['offset_px'])):.1f} px"
        else:
            label = "无法估计漆线中心"
        page.paste(crop, (x, y + 37))
        page.paste(annotation, (x + 268, y + 37))
        draw_text(
            draw,
            (x, y + 209),
            f"帧 {fid:05d} · ({p[0]:.0f}, {p[1]:.0f})   {label}",
            16,
            MUTED,
        )
    page.save(out / "stripe_examples.jpg", quality=94, subsampling=0)


def context_panel(rows, data, out):
    frames = [
        (8442, "中圈偏移"),
        (151438, "中场、禁区与遮挡"),
        (12124, "禁区线上的球员"),
        (52038, "中线偏移"),
    ]
    page = Image.new("RGB", (1344, 902), PAPER)
    draw = ImageDraw.Draw(page)
    draw_text(draw, (22, 12), "检测样本在整帧中的分布", 29, bold=True)
    draw_text(
        draw,
        (23, 60),
        "蓝圈为直线样本，橙圈为中圈样本。白框标出上一张图中对应的局部裁剪。",
        17,
    )
    for i, (fid, title) in enumerate(frames):
        x, y = 22 + (i % 2) * 660, 104 + (i // 2) * 391
        draw_text(draw, (x, y), f"帧 {fid:05d}   {title}", 19, bold=True)
        im = frame_image(data, fid).resize((640, 360), Image.Resampling.LANCZOS)
        ann = ImageDraw.Draw(im)
        for r in rows:
            if int(r["frame"]) != fid:
                continue
            p = np.array([float(r["x"]), float(r["y"])])
            circle(
                ann,
                (p + 0.5) / 3 - 0.5,
                3.5,
                BLUE if r["kind"] == "straight" else ORANGE,
                1,
            )
            if (fid, r["marking"], int(r["sample"])) in {k[:3] for k in CASES}:
                origin = np.clip(
                    np.round(p).astype(int) - [65, 42], [0, 0], [1920 - 130, 1080 - 84]
                )
                rect = tuple(origin / 3) + tuple((origin + [130, 84]) / 3)
                ann.rectangle(rect, outline="white", width=2)
        page.paste(im, (x, y + 30))
    page.save(out / "frame_context.jpg", quality=94, subsampling=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with (args.out / "stripe_profiles.csv").open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    detail_panel(rows, args.data, args.out)
    context_panel(rows, args.data, args.out)


if __name__ == "__main__":
    main()
