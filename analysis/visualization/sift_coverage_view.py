"""Build the offline raw-frame inspector for the original, spatial and hybrid SIFT graphs."""
import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


DEFAULT_DATA = Path("D:/work_data/virtualAds_data")


def read_edges(path):
    """Use the same minimum of 10 correspondences as the estimation input loader."""
    edges = {}
    for record in np.load(path, allow_pickle=True):
        if record["num_matches"] < 10:
            continue
        i, j = int(record["frame_id_i"]), int(record["frame_id_j"])
        a, b = [np.asarray(record[key], dtype=float) for key in ("pts_cur", "pts_nb")]
        if i > j:
            i, j, a, b = j, i, b, a
        n = int(record["num_matches"])
        m = np.asarray(record.get("residual_weights", np.ones(n)), dtype=float)
        if i == j or (i, j) in edges or a.shape != (n, 2) or b.shape != a.shape or m.shape != (n,):
            raise ValueError(f"Invalid edge {i, j} in {path}")
        edges[i, j] = (a, b, m, float(record["look_angle_deg"]))
    return edges


def check_hybrid(edges, weights_file):
    """Compare every correspondence, both pixel endpoints and both multipliers with the actual full-fit export."""
    groups = defaultdict(list)
    with weights_file.open(encoding="utf-8-sig", newline="") as fp:
        for row in csv.DictReader(fp):
            i, j = int(row["frame_i"]), int(row["frame_j"])
            a = [float(row["x_i"]), float(row["y_i"])]
            b = [float(row["x_j"]), float(row["y_j"])]
            if i > j:
                i, j, a, b = j, i, b, a
            groups[i, j].append([*a, *b, float(row["residual_multiplier"]), float(row["information_multiplier"])])
    if edges.keys() != groups.keys():
        raise ValueError("Hybrid graph and exported fit contain different edges")
    for edge, (a, b, m, _) in edges.items():
        np.testing.assert_array_equal(np.column_stack((a, b, m, m**2)), groups[edge], err_msg=str(edge))


def assemble(data, result, out):
    viz = result / "visualization_52"
    manifest = json.loads((viz / "frames.json").read_text(encoding="utf-8"))
    graphs = {
        "old": read_edges(data / "warmup_matching_result/match_result.npy"),
        "spatial": read_edges(result / "matching/match_result.npy"),
        "hybrid": read_edges(result / "matching/hybrid/h10.npy"),
    }
    check_hybrid(graphs["hybrid"], viz / "match_weights.csv")
    frames, indices = {}, {}
    for row in manifest["frames"]:
        fid = int(row["frame_id"])
        source = data / "warmup_frames" / f"{fid:05}.png"
        with Image.open(source) as im:
            width, height = im.size
        frames[fid] = dict(src=Path(os.path.relpath(source, out)).as_posix(), size=[width, height],
                           xy=[], edges={name: [] for name in graphs})
        indices[fid] = {}
    for mode, graph in graphs.items():
        for (i, j), (a, b, m, angle) in graph.items():
            for fid, neighbor, pts in ((i, j, a), (j, i, b)):
                frame, lut = frames[fid], indices[fid]
                if not (np.isfinite(pts).all() and ((pts >= 0) & (pts < frame["size"])).all()):
                    raise ValueError(f"Invalid raw pixel on edge {i, j}")
                ids = []
                for x, y in pts:
                    key = float(x), float(y)
                    if key not in lut:
                        lut[key] = len(lut)
                        frame["xy"].append(key)
                    ids.append(lut[key])
                edge = dict(neighbor=neighbor, angle=angle, ids=ids)
                # Pure graphs carry unit residual multipliers. Store all actual hybrid weights.
                if mode == "hybrid":
                    edge["m"] = m.tolist()
                elif not (m == 1).all():
                    raise ValueError(f"Non-unit residual multiplier in {mode}")
                frame["edges"][mode].append(edge)
    for row in manifest["frames"]:
        frame = frames[int(row["frame_id"])]
        for mode, side in (("old", "before"), ("hybrid", "after")):
            edges = frame["edges"][mode]
            ids = [idx for edge in edges for idx in edge["ids"]]
            if row["sift"][side] != dict(unique=len(set(ids)), endpoints=len(ids), edges=len(edges)):
                raise ValueError(f"Different observations for frame {row['frame_id']} in {mode}")
    return frames


def write_example(frames, out):
    """Export the 39934 comparison using only observed image coordinates, on the same raw photograph."""
    frame = frames[39934]
    raw = Image.open(out / frame["src"]).convert("RGB")
    cn_font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"
    fonts = [ImageFont.truetype(str(cn_font), size) for size in (21, 26, 32)]
    width, height = 776, 437
    board = Image.new("RGB", (1640, 1096), "#f7f7f2")
    draw = ImageDraw.Draw(board)
    ink = "#17382f"
    draw.text((24, 17), "第 39934 帧 · SIFT 原图覆盖", font=fonts[2], fill=ink)
    draw.text((24, 65), "虚线框为原图宽、高的中央 60%。", font=fonts[0], fill=ink)
    for x, label, color in ((1260, "中心点", "#86e0ff"), (1440, "外围点", "#ffd24b")):
        draw.ellipse((x, 34, x+15, 49), fill=color, outline=ink, width=2)
        draw.text((x+23, 23), label, font=fonts[1], fill=ink)
    panels = (("原匹配", "old", None), ("空间新图", "spatial", None),
              ("联合估计（混合）", "hybrid", None), ("混合图 · 39934 与 52104", "hybrid", 52104))
    for i, (label, mode, neighbor) in enumerate(panels):
        x, y = 24 + (i % 2)*816, 110 + (i // 2)*483
        edges = [e for e in frame["edges"][mode] if neighbor is None or e["neighbor"] == neighbor]
        ids = sorted({idx for edge in edges for idx in edge["ids"]})
        points = np.array([frame["xy"][idx] for idx in ids])
        outside = ((points < np.multiply(frame["size"], .2)) | (points > np.multiply(frame["size"], .8))).any(axis=1)
        prefix = "仅显示外围" if neighbor else "外围"
        draw.text((x, y), label, font=fonts[1], fill=ink)
        draw.text((x+width, y+3), f"{prefix} {outside.sum()} / {len(ids)}", font=fonts[0], fill=ink, anchor="ra")
        panel = raw.resize((width, height), Image.Resampling.LANCZOS)
        marks = ImageDraw.Draw(panel)
        for axis in (0, 1):
            a, b = (width, height) if axis == 0 else (height, width)
            for v in (.2*b, .8*b):
                for u in np.arange(.2*a, .8*a, 9):
                    p, q = (u, v), (min(u+5, .8*a), v)
                    if axis:
                        p, q = p[::-1], q[::-1]
                    marks.line((p, q), fill="#293f31", width=2)
                    marks.line((p, q), fill="#ffffff", width=1)
        for (px, py), peripheral in zip(points, outside, strict=True):
            if neighbor and not peripheral:
                continue
            u, v = (np.array([px+.5, py+.5]) / frame["size"]) * [width, height] - .5
            r = 3.1 if neighbor else 2.4
            marks.ellipse((u-r, v-r, u+r, v+r), fill="#ffd24b" if peripheral else "#86e0ff",
                          outline="#102518", width=1)
        board.paste(panel, (x, y+38))
    board.save(out / "39934_comparison.jpg", quality=95, subsampling=0)


def write_view(data, result, example=False):
    out = result / "visualization_52/coverage"
    out.mkdir(parents=True, exist_ok=True)
    frames = assemble(data, result, out)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    blob = json.dumps(frames, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    page = template.replace("__COVERAGE_DATA__", blob)
    page = page.replace("__HAS_BOTTOM_PROBE__", json.dumps((out / "bottom_probe.json").is_file()))
    (out / "index.html").write_text(page, encoding="utf-8")
    if example:
        write_example(frames, out)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=DEFAULT_DATA)
    cli.add_argument("--result", type=Path)
    cli.add_argument("--example", action="store_true", help="Also export the 39934 four-panel image (uses Windows Microsoft YaHei).")
    args = cli.parse_args()
    print(write_view(args.data, args.result or args.data / "joint_refine_result_spatial_width", args.example))
