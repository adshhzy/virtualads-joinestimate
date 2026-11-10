"""Compare actual cached circle samples to the source image; never write in the baseline."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from center_circle_metrics import PhysicalCircle, edge_measure, write_csv

sys.path.insert(0, str(Path(__file__).resolve().parent / "lsd_audit"))
from confidence_study import screen_zone  # noqa: E402

FOCUS = {151438: (446, 577), 8442: (515, 648), 39934: (657, 392)}


def outward_normal(circle, point):
    _, _, _, degrees = circle.nearest(point)
    a = np.deg2rad(degrees)
    tangent = (circle.xy(a + 1e-4) - circle.xy(a - 1e-4))[0]
    normal = np.array([-tangent[1], tangent[0]])
    normal /= np.linalg.norm(normal)
    outward = (circle.xy(a, circle.radius + 0.001) - circle.xy(a))[0]
    return normal if normal @ outward > 0 else -normal


def counted(rows, key):
    return dict(sorted(Counter(row[key] for row in rows).items()))


def describe(rows):
    supported = [r for r in rows if r["edge_status"] == "supported"]
    offsets = np.abs([float(r["edge_offset_px"]) for r in supported])
    return {
        "samples": len(rows),
        "sampled_frames": len({r["frame_id"] for r in rows}),
        "duplicate_within_0p1px": sum(r["duplicate_within_0p1px"] for r in rows),
        "nonfinite_or_outside": sum(not r["in_frame"] for r in rows),
        "inside_supplied_bbox": sum(r["inside_bbox"] for r in rows),
        "coarse_graphic_zone": sum(r["screen_zone"] != "other" for r in rows),
        "edge_statuses": counted(rows, "edge_status"),
        "supported_n": len(supported),
        "supported_abs_offset_px": {
            "median": float(np.median(offsets)),
            "p95": float(np.percentile(offsets, 95)),
            "max": float(np.max(offsets)),
            "within_2px_n": int(np.sum(offsets <= 2)),
        }
        if len(offsets)
        else None,
    }


def crop_sheet(out, frames, points, image_dir):
    targets = list(FOCUS.items())
    lost = [
        r
        for r in frames
        if r["prior_blind_visible"] is True and r["legacy_n"] and not r["v2_n"]
    ]
    if lost:
        fid = next((r["frame_id"] for r in lost if r["frame_id"] not in FOCUS), None)
        if fid is not None:
            old = [
                r for r in points if r["variant"] == "legacy" and r["frame_id"] == fid
            ]
            targets.append((fid, (old[0]["x"], old[0]["y"])))
    w, h, band = 408, 192, 32
    image = Image.new("RGB", (3 * w + 8, len(targets) * (band + h + 4)), "#182421")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    crop_rows = []
    for row, (fid, target) in enumerate(targets):
        source = Image.open(image_dir / f"{fid:05d}.png").convert("RGB")
        candidates = {
            k: [r for r in points if r["variant"] == k and r["frame_id"] == fid]
            for k in ("legacy", "v2")
        }
        # Display a true V2 sample nearest to a predefined image landmark; for a
        # V2 miss, use the corresponding legacy sample. Never invent replacement points.
        choices = candidates["v2"] or candidates["legacy"]
        anchor = min(
            choices, key=lambda p: (p["x"] - target[0]) ** 2 + (p["y"] - target[1]) ** 2
        )
        x = max(0, min(source.width - w, round(anchor["x"]) - w // 2))
        y = max(0, min(source.height - h, round(anchor["y"]) - h // 2))
        crop = source.crop((x, y, x + w, y + h))
        records = {"frame_id": fid, "crop_origin_xy": [x, y], "crop_size": [w, h]}
        for col, variant in enumerate(("raw", "legacy", "v2")):
            ref = crop.copy()
            visible = [
                p
                for p in candidates.get(variant, [])
                if x <= p["x"] < x + w and y <= p["y"] < y + h
            ]
            if variant != "raw":
                d = ImageDraw.Draw(ref)
                color = "#39efff" if variant == "legacy" else "#ffcd21"
                for p in visible:
                    a, b = round(p["x"]) - x, round(p["y"]) - y
                    d.ellipse((a - 6, b - 6, a + 6, b + 6), outline="#141414", width=3)
                    d.ellipse((a - 5, b - 5, a + 5, b + 5), outline=color, width=1)
                records[variant + "_indices"] = [p["sample_index"] for p in visible]
            xpos = col * (w + 4)
            ypos = row * (band + h + 4)
            text = f"{fid:05d}  {variant.upper()}"
            if variant != "raw":
                text += (
                    f" | {len(visible)} in crop / {len(candidates[variant])} in frame"
                )
            draw.text((xpos + 6, ypos + 6), text, fill="white", font=font)
            image.paste(ref, (xpos, ypos + band))
        crop_rows.append(records)
    image.save(out / "sample_audit_crops.png")
    return crop_rows


def baseline_snapshot(base):
    files = [
        "summary.json",
        "refined_frames.npy",
        "refined_result.npz",
        "analysis/solver_benchmark/problem.npy",
    ]
    digests = {}
    for name in files:
        with (base / name).open("rb") as source:
            digests[name] = hashlib.file_digest(source, "sha256").hexdigest()
    return digests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("D:/work_data/virtualAds_data")
    )
    parser.add_argument("--new", type=Path)
    args = parser.parse_args()
    old = args.data / "joint_refine_result"
    new = args.new or args.data / "joint_refine_result_circle_v2"
    if new.resolve() == old.resolve() or new.resolve().is_relative_to(old.resolve()):
        raise ValueError("Use a separate V2 result directory")
    out = new / "center_circle_comparison"
    out.mkdir(exist_ok=True)
    before = baseline_snapshot(old)
    blind = json.loads(
        (old / "analysis/blind_review/visible_markings.json").read_text("utf8")
    )["frames"]
    caches = {
        k: np.load(
            root / "analysis/solver_benchmark/problem.npy", allow_pickle=True
        ).item()
        for k, root in (("legacy", old), ("v2", new))
    }
    ids = list(map(int, caches["legacy"]["frame_ids"]))
    if ids != list(map(int, caches["v2"]["frame_ids"])):
        raise ValueError("Frame order differs between caches")
    metadata = {}
    for f in sorted((args.data / "warmup_frames_dir").glob("*.npy")):
        raw = np.load(f, allow_pickle=True).item()
        metadata[int(raw["index"])] = raw
    points, frames = [], []
    for i, fid in enumerate(ids):
        raw = metadata[fid]
        boxes = np.asarray(
            raw["bboxes"] if raw.get("bboxes") is not None else [], dtype=float
        ).reshape(-1, 4)
        row = {
            "frame_id": fid,
            "in_prior_blind_review": str(fid) in blind,
            "prior_blind_visible": blind.get(str(fid), [None, None])[1],
        }
        rgb = None
        circle = None
        for version, cache in caches.items():
            m = cache["estimate_kwargs"]["paired_lines_lst"][i].get("Middle circle")
            samples = np.asarray(m["2d_pts"], dtype=float) if m else np.empty((0, 2))
            row[version + "_n"] = len(samples)
            if not len(samples):
                row[version + "_supported_n"] = 0
                continue
            if rgb is None:
                rgb = cv2.cvtColor(
                    cv2.imread(str(args.data / "warmup_frames" / f"{fid:05d}.png")),
                    cv2.COLOR_BGR2RGB,
                )
                circle = PhysicalCircle(raw, [0.0, 0.0, 0.0], 9.15)
            frame_results = []
            for j, p in enumerate(samples):
                visible = bool(
                    np.isfinite(p).all()
                    and np.all(p >= 0)
                    and np.all(p < rgb.shape[1::-1])
                )
                duplicate = bool(
                    j and np.any(np.linalg.norm(samples[:j] - p, axis=1) <= 0.1)
                )
                masked = bool(
                    np.any(((p >= boxes[:, :2]) & (p <= boxes[:, 2:])).all(axis=1))
                )
                zone = screen_zone(*p)
                evidence = {"edge_status": "outside_image", "edge_offset_px": None}
                if visible:
                    normal = outward_normal(circle, p)
                    evidence = edge_measure(rgb, p, normal, boxes, zone)
                result = {
                    "frame_id": fid,
                    "variant": version,
                    "sample_index": j,
                    "x": float(p[0]),
                    "y": float(p[1]),
                    "duplicate_within_0p1px": duplicate,
                    "in_frame": visible,
                    "inside_bbox": masked,
                    "screen_zone": zone,
                    "edge_status": evidence["edge_status"],
                    "edge_offset_px": evidence["edge_offset_px"],
                }
                points.append(result)
                frame_results.append(result)
            row[version + "_supported_n"] = sum(
                r["edge_status"] == "supported" for r in frame_results
            )
        frames.append(row)
    versions = {v: describe([r for r in points if r["variant"] == v]) for v in caches}
    for v in caches:
        versions[v]["prior_blind_visible_but_no_samples"] = [
            f["frame_id"]
            for f in frames
            if f["prior_blind_visible"] is True and f[v + "_n"] == 0
        ]
        versions[v]["prior_blind_invisible_but_samples"] = [
            f["frame_id"]
            for f in frames
            if f["prior_blind_visible"] is False and f[v + "_n"] > 0
        ]
    report = {
        "method": "Actual cached samples in original distorted pixels. Same independent edge-pair check for both "
        "variants: five parallel transects normal to the initial projected circle, paired rising/falling edges, "
        "grass flanks, bbox exclusion. Used samples can be correlated. Graphics zones are broad risk areas, not "
        "pixel masks. A frame without samples does not imply the circle is invisible.",
        "versions": versions,
        "lost_frames": [
            f["frame_id"] for f in frames if f["legacy_n"] and not f["v2_n"]
        ],
        "gained_frames": [
            f["frame_id"] for f in frames if f["v2_n"] and not f["legacy_n"]
        ],
        "focus_crops": crop_sheet(out, frames, points, args.data / "warmup_frames"),
        "baseline_result_sha256": before,
    }
    if before != baseline_snapshot(old):
        raise ValueError(
            "Original production results or solver cache changed during audit"
        )
    write_csv(out / "sample_audit_points.csv", points)
    write_csv(out / "sample_audit_frames.csv", frames)
    (out / "sample_audit_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
    )
    print(json.dumps(versions, indent=2))


if __name__ == "__main__":
    main()
