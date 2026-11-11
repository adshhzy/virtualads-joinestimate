"""Reproduce raw-source examples and the blinded graphic review tabulation."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

from PIL import Image, ImageDraw

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.lsd_audit.render_examples import draw_text, PAPER, MUTED


CASES = [
    (14344, "Big rect. right main", 2, "低细节帧，白漆仍可定位"),
    (13189, "Middle line", 3, "粗糙草地上仍有白漆"),
    (56137, "Side line bottom", 8, "漆线不均，附近草纹明显"),
    (12124, "Big rect. left main", 2, "球员正好遮住检测点"),
    (152657, "Side line right", 0, "比分条边缘，中心难辨"),
    (13714, "Middle line", 3, "右下角节目图标挡住中线"),
    (8442, "Middle circle", 9, "中圈点偏离可见白漆"),
    (151662, "Middle circle", 2, "圆弧端点缺少附近实测边缘"),
    (11502, "Middle circle", 4, "长焦帧中可定位的圆弧"),
]


def render(data, out, rows):
    loc = {(int(r["frame"]), r["marking"], int(r["sample"])): r for r in rows}
    page = Image.new("RGB", (1050, 857), PAPER)
    draw = ImageDraw.Draw(page)
    draw_text(draw, (16, 8), "哪些检测点有可靠的原图证据", 29, bold=True)
    draw_text(
        draw,
        (17, 57),
        "黄色刻线对准检测点。黑色是原图外区域。以下个例用于辨认失败模式。",
        17,
    )
    tiers = {"high": "高支持", "unknown": "证据不足", "review": "需复核"}
    for i, (fid, nm, j, title) in enumerate(CASES):
        x = 15 + (i % 3) * 345
        y = 104 + (i // 3) * 247
        r = loc[(fid, nm, j)]
        draw_text(draw, (x, y), title, 16, bold=True)
        im = Image.open(data / "warmup_frames" / f"{fid:05d}.png").convert("RGB")
        px, py = round(float(r["x"])), round(float(r["y"]))
        patch = im.crop((px - 66, py - 38, px + 67, py + 39)).resize(
            (319, 185), Image.Resampling.BILINEAR
        )
        pg = ImageDraw.Draw(patch)
        for p in [
            (159, 0, 159, 8),
            (159, 176, 159, 184),
            (0, 92, 8, 92),
            (310, 92, 318, 92),
        ]:
            pg.line(p, fill="#f9ed6b", width=2)
        page.paste(patch, (x, y + 29))
        draw_text(
            draw,
            (x, y + 217),
            f"{fid:05d} · ({px}, {py})  {tiers[r['tier']]}",
            14,
            MUTED,
        )
    page.save(out / "confidence_examples.jpg", quality=94, subsampling=0)


def tabulate(out):
    reads = json.loads(
        Path(__file__).with_name("screen_reads.json").read_text(encoding="utf8")
    )
    key = json.loads((out / "screen_review_key.json").read_text(encoding="utf8"))
    assert len(key) == reads["count"]
    stats = defaultdict(Counter)
    for i, r in enumerate(key, 1):
        if i in reads["covering"]:
            label = "visible_graphic_over_center"
        elif i in reads["boundary_or_unclear"]:
            label = "ambiguous"
        else:
            label = "no_clear_graphic_over_center"
        stats["screen_region" if r["screen_zone"] != "other" else "control"][label] += 1
    (out / "screen_counts.json").write_text(
        json.dumps(stats, indent=2), encoding="utf8"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    with (a.out / "confidence_rows.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    render(a.data, a.out, rows)
    tabulate(a.out)


if __name__ == "__main__":
    main()
