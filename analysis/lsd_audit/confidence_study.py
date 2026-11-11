"""Study confidence cues for frozen SoccerLSD observations, without a new fit."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.lsd_audit.audit_stripes import peak_center, OFFSETS


def screen_zone(x, y):
    # Broad locations seen in raw broadcast frames, not an overlay segmentation.
    if y < 210 and x >= 1150:
        return "scoreboard_region"
    if y < 220 and x < 350:
        return "station_region"
    if y >= 970:
        return "ticker_region"
    if 720 < y < 1010 and x > 1460:
        return "program_logo_region"
    if 730 < y < 995 and x < 900:
        return "lower_third_region"
    return "other"


def phase_angle(points, ellipse):
    center, axes, rot = ellipse
    theta = np.deg2rad(rot)
    basis = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    xy = (points - np.array(center)) @ basis / (np.array(axes) / 2)
    return np.arctan2(xy[:, 1], xy[:, 0])


def frame_detail(rgb):
    crop = rgb[216:864, 384:1536].astype("f")
    r, g, b = crop.transpose(2, 0, 1)
    grass = (g - (r + b) / 2) > 7
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    return float(
        np.sqrt(
            np.mean((lap**2)[grass]) / np.maximum(1e-8, np.mean((dx**2 + dy**2)[grass]))
        )
    )


def parallel_evidence(rgb, point, normal, offset):
    # Check five separated locations, rather than many samples of one short 15px strip.
    tangent = np.array([-normal[1], normal[0]])
    locations = np.array([-24, -12, 0, 12, 24])
    coords = (
        point + locations[:, None, None] * tangent + OFFSETS[None, :, None] * normal
    )
    in_image = np.all(
        (coords >= 0) & (coords <= (np.array(rgb.shape[1::-1]) - 1)), axis=(1, 2)
    )
    scan = cv2.remap(rgb, coords.astype("f"), None, cv2.INTER_LINEAR).astype("f")
    agreeing = 0
    for row, valid in zip(scan, in_image):
        if not valid:
            continue
        p, ambig = peak_center(row)
        if (
            p
            and not ambig
            and p[0] >= 10
            and p[3] >= 5
            and 1 <= p[2] <= 14
            and abs(p[1] - offset) <= 2
        ):
            agreeing += 1
    return agreeing


def classify(r):
    arc = r["kind"] == "arc"
    if r["inside_box"]:
        return "review", "bbox"
    if r["status"] == "supported" and abs(r["offset_px"]) > 4:
        return "review", "paint_displacement"
    if arc and (r["nearest_degrees"] > 15 and r["raw_nearest_px"] > 32):
        return "review", "arc_extrapolation"
    if r["status"] != "supported":
        return "unknown", r["status"]
    if r["screen_zone"] != "other":
        return "unknown", "possible_graphic"
    if r["raw_nearest_px"] > 24 or (arc and r["nearest_degrees"] > 10):
        return "unknown", "limited_edge_support"
    if r["continuity"] < 3:
        return "unknown", "limited_continuity"
    if abs(r["offset_px"]) > 2 or r["contrast"] < 15:
        return "unknown", "weak_or_displaced"
    return "high", "consistent"


def load_data(data, out):
    with (out / "stripe_profiles.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    fw = defaultdict(list)
    for r in rows:
        fw[int(r["frame"])].append(r)
    cache = np.load(
        data / "joint_refine_result/analysis/solver_benchmark/problem.npy",
        allow_pickle=True,
    ).item()
    info = cache["estimate_kwargs"]
    recs = {}
    for path in (data / "warmup_frames_dir").glob("*.npy"):
        z = np.load(path, allow_pickle=True).item()
        recs[z["index"]] = z
    for fid, obs in zip(cache["frame_ids"], info["paired_lines_lst"]):
        rgb = cv2.cvtColor(
            cv2.imread(str(data / "warmup_frames" / f"{fid:05d}.png")),
            cv2.COLOR_BGR2RGB,
        )
        detail = frame_detail(rgb)
        focal = recs[fid]["K"][0, 0]
        for r in fw[fid]:
            r["frame"] = fid
            r["sample"] = int(r["sample"])
            for key in [
                "x",
                "y",
                "nx",
                "ny",
                "offset_px",
                "contrast",
                "width_px",
                "agreement_px",
            ]:
                r[key] = float(r[key]) if r[key] != "" else None
            r["inside_box"] = r["inside_box"] == "True"
            p = np.array([r["x"], r["y"]])
            n = np.array([r["nx"], r["ny"]])
            mark = obs[r["marking"]]
            assert np.allclose(p, mark["2d_pts"][r["sample"]])
            raw = mark["selected_points"]
            r["raw_nearest_px"] = float(np.min(np.linalg.norm(raw - p, axis=1)))
            r["nearest_degrees"] = None
            if r["kind"] == "arc":
                ellipse = cv2.fitEllipse(raw.astype("f"))
                a = phase_angle(p[None], ellipse)[0]
                src = phase_angle(raw, ellipse)
                r["nearest_degrees"] = float(
                    np.rad2deg(np.min(np.abs(np.angle(np.exp(1j * (src - a))))))
                )
            r["continuity"] = (
                parallel_evidence(rgb, p, n, r["offset_px"])
                if r["status"] == "supported"
                else 0
            )
            r["screen_zone"] = screen_zone(*p)
            r["focal_px"] = float(focal)
            r["detail_proxy"] = detail
            r["tier"], r["reason"] = classify(r)
    return rows


def stratify(rows):
    # One randomly chosen point per frame within each zone where available.
    rng = np.random.default_rng(34071)
    chosen = []
    for zone, count in [
        ("ticker_region", 10),
        ("program_logo_region", 10),
        ("lower_third_region", 10),
        ("scoreboard_region", 5),
        ("station_region", 3),
        ("other", 10),
    ]:
        pool = [r for r in rows if r["screen_zone"] == zone]
        used = set()
        for idx in rng.permutation(len(pool)):
            r = pool[int(idx)]
            if r["frame"] in used:
                continue
            chosen.append(r)
            used.add(r["frame"])
            if len(used) == count:
                break
    rng.shuffle(chosen)
    return chosen


def sheet(data, out, chosen):
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 14)
    for batch in range(0, len(chosen), 16):
        page = Image.new("RGB", (224 * 4, 158 * 4), "#223133")
        draw = ImageDraw.Draw(page)
        for ix, r in enumerate(chosen[batch : batch + 16]):
            p = np.round([r["x"], r["y"]]).astype(int)
            fid = r["frame"]
            im = Image.open(data / "warmup_frames" / f"{fid:05d}.png").convert("RGB")
            patch = im.crop((p[0] - 54, p[1] - 32, p[0] + 55, p[1] + 33)).resize(
                (196, 117)
            )
            x = (ix % 4) * 224 + 14
            y = (ix // 4) * 158 + 9
            page.paste(patch, (x, y))
            for dx, dy, a, b in [
                (98, 0, 98, 4),
                (98, 112, 98, 116),
                (0, 58, 4, 58),
                (191, 58, 195, 58),
            ]:
                draw.line((x + dx, y + dy, x + a, y + b), fill="#FFEE80", width=2)
            draw.text(
                (x, y + 119),
                f"{batch + ix + 1:02d}  center of crop",
                font=font,
                fill="white",
            )
        page.save(out / f"screen_review_{batch + 1:02d}.jpg", quality=94, subsampling=0)
    key = [
        {k: r[k] for k in ("frame", "marking", "sample", "screen_zone")} for r in chosen
    ]
    (out / "screen_review_key.json").write_text(
        json.dumps(key, indent=2), encoding="utf8"
    )


def stats(group):
    return dict(
        n=len(group),
        tiers=dict(Counter(r["tier"] for r in group)),
        reasons=dict(Counter(r["reason"] for r in group)),
    )


def compile_results(rows, data, out):
    res = {
        k: stats(v)
        for k, v in [
            ("all", rows),
            ("straight", [r for r in rows if r["kind"] == "straight"]),
            ("arc", [r for r in rows if r["kind"] == "arc"]),
        ]
    }
    for key in ["focal_px", "detail_proxy"]:
        per_frame = {r["frame"]: r[key] for r in rows}
        lo, hi = np.quantile(list(per_frame.values()), [1 / 3, 2 / 3])
        res[key] = {"thresholds": [lo, hi]}
        for typ, g in [
            ("lower", [r for r in rows if r[key] <= lo]),
            ("middle", [r for r in rows if lo < r[key] <= hi]),
            ("upper", [r for r in rows if r[key] > hi]),
        ]:
            res[key][typ] = {"frames": len({r["frame"] for r in g}), **stats(g)}
    blind = data / "joint_refine_result/analysis/blind_review"
    sample_key = json.loads((blind / "sample_key.json").read_text(encoding="utf-8"))
    read = json.loads((blind / "visual_reads.json").read_text(encoding="utf-8"))["y"]
    keys = {(r["frame"], r["marking"], r["sample"]): r for r in rows}
    groups = defaultdict(list)
    for k, y in zip(sample_key, read):
        r = keys[(k["frame"], k["mark"], k["sample"])]
        groups[r["tier"]].append(None if y is None else abs(y - k["detector_y"]))
    res["blind_read"] = {
        tier: {
            "n": len(v),
            "readable": sum(x is not None for x in v),
            "median_readable_offset": float(np.median([x for x in v if x is not None]))
            if any(x is not None for x in v)
            else None,
            "readable_within_2px": sum(x is not None and x <= 2 for x in v),
        }
        for tier, v in groups.items()
    }
    (out / "confidence_summary.json").write_text(
        json.dumps(res, indent=2), encoding="utf8"
    )
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rows = load_data(args.data, args.out)
    with (args.out / "confidence_rows.csv").open(
        "w", encoding="utf8", newline=""
    ) as dst:
        w = csv.DictWriter(dst, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    sheet(args.data, args.out, stratify(rows))
    print(json.dumps(compile_results(rows, args.data, args.out), indent=2))


if __name__ == "__main__":
    main()
