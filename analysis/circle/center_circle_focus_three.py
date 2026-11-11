"""Show three fixed painted-circle transects using an existing final comparison gallery."""

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


STATIONS = [
    (151438, "x", 577, "右侧圆弧"),
    (8442, "y", 980, "下方圆弧"),
    (39934, "y", 1070, "下方圆弧"),
]
PAPER = "#f6f8f5"
INK = "#172b2c"
MUTED = "#496164"
OLD = "#bf5b0d"
NEW = "#087577"
TICK = "#fff38d"
CROP = (150, 50)
SCALE = 3
COLS = (21, 493)


def text(draw, position, message, size, color=INK, bold=False):
    font = ImageFont.truetype(
        str(Path("C:/Windows/Fonts") / ("msyhbd.ttc" if bold else "msyh.ttc")), size
    )
    draw.text(position, message, fill=color, font=font)


def station_rows(comparison):
    with (comparison / "point_metrics.csv").open(
        encoding="utf-8-sig", newline=""
    ) as source:
        readings = [r for r in csv.DictReader(source) if r["group"] == "heldout"]
    rows = []
    for fid, axis, fixed, name in STATIONS:
        found = [
            r
            for r in readings
            if int(r["frame_id"]) == fid
            and r["coordinate_read"] == axis
            and float(r["fixed_coordinate"]) == fixed
        ]
        if len(found) != 1:
            raise ValueError(
                f"Expected one final fixed station at {fid} ({axis}, {fixed})"
            )
        rows.append((fid, name, found[0]))
    return rows


def source_tiles(raw, projected, point):
    width, height = CROP
    x, y = point
    left = max(0, min(raw.width - width, round(x) - width // 2))
    top = max(0, min(raw.height - height, round(y) - height // 2))
    region = (left, top, left + width, top + height)
    source = raw.crop(region)
    comparison = projected.crop(region)
    u, v = x - left, y - top

    # Leave the fixed reference paint itself exposed in the overlaid panel.
    aperture = Image.new("L", source.size)
    ImageDraw.Draw(aperture).ellipse((u - 3, v - 3, u + 3, v + 3), fill=255)
    comparison.paste(source, (0, 0), aperture)
    size = (width * SCALE, height * SCALE)
    point_on_tile = ((u + 0.5) * SCALE - 0.5, (v + 0.5) * SCALE - 0.5)
    return [
        t.resize(size, Image.Resampling.NEAREST) for t in (source, comparison)
    ], point_on_tile


def tick_marks(draw, left, top, point, tile_size):
    u, v = point
    width, height = tile_size
    x, y = round(left + u), round(top + v)
    for coords in [
        (x, top + 1, x, top + 7),
        (x, top + height - 8, x, top + height - 2),
        (left + 1, y, left + 7, y),
        (left + width - 8, y, left + width - 2, y),
    ]:
        draw.line(coords, fill="#42514c", width=4)
        draw.line(coords, fill=TICK, width=2)


def make_plate(data, comparison):
    rows = station_rows(comparison)
    page = Image.new("RGB", (964, 766), PAPER)
    draw = ImageDraw.Draw(page)
    text(draw, (21, 13), "中圈白漆与两版相机投影", 29, bold=True)
    text(
        draw,
        (22, 63),
        "黄色边缘刻线对准固定的白漆中心。下列距离按原图像素计算。",
        17,
        MUTED,
    )
    text(draw, (COLS[0], 99), "原始转播画面", 18, bold=True)
    text(draw, (COLS[1], 99), "旧投影", 18, OLD, bold=True)
    x = COLS[1] + 68
    for i in range(3):
        draw.line((x + i * 11, 114, x + i * 11 + 6, 114), fill="#e57926", width=3)
    text(draw, (x + 61, 99), "新投影", 18, NEW, bold=True)
    draw.line((x + 128, 114, x + 164, 114), fill="#22b8b8", width=3)
    for i, (fid, name, row) in enumerate(rows):
        raw = Image.open(data / "warmup_frames" / f"{fid:05d}.png").convert("RGB")
        overlay = Image.open(comparison / "images" / f"{fid:05d}.jpg").convert("RGB")
        if raw.size != overlay.size:
            raise ValueError(
                f"Raw and projected imagery have different sizes at frame {fid}"
            )
        p = float(row["x"]), float(row["y"])
        tiles, target = source_tiles(raw, overlay, p)
        y = 139 + i * 205
        text(draw, (21, y), f"{fid:05d}  {name}", 19, bold=True)
        text(draw, (220, y + 2), f"原图 ({p[0]:.1f}, {p[1]:.1f})", 15, MUTED)
        text(
            draw,
            (COLS[1], y),
            f"旧 {abs(float(row['old_signed_px'])):.2f} px",
            19,
            OLD,
            bold=True,
        )
        text(
            draw,
            (COLS[1] + 152, y),
            f"新 {abs(float(row['new_signed_px'])):.2f} px",
            19,
            NEW,
            bold=True,
        )
        for x, tile in zip(COLS, tiles):
            page.paste(tile, (x, y + 35))
            tick_marks(draw, x, y + 35, target, tile.size)
    page.save(comparison / "focus_three.png", optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    args = parser.parse_args()
    make_plate(args.data, args.comparison)


if __name__ == "__main__":
    main()
