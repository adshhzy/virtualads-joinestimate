"""Blinded, stratified visual spot-check of normal displacement in native pixels.

Run after solver_benchmark.py has built problem.npy. Read y at the center column
of each raw-image tile without access to its stored offset. The y axis in tiles
increases downwards. Comparison uses labels entered separately after inspection.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def sample_patch(img, point, tangent, normal, width, height):
    x, y = np.meshgrid(np.arange(width) - width // 2, np.arange(height) - height // 2)
    uv = point + x[..., None] * tangent + y[..., None] * normal
    return cv2.remap(
        img,
        uv[..., 0].astype("f"),
        uv[..., 1].astype("f"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def estimate_center(img, point, tangent, normal):
    # A white stripe should have a bright crest bounded by darker pixels on both sides.
    offsets = np.arange(-16, 16.01, 0.25)
    xy = (
        point
        + offsets[None, :, None] * normal
        + np.arange(-3, 4)[:, None, None] * tangent
    )
    rgb = cv2.remap(
        img, xy[..., 0].astype("f"), xy[..., 1].astype("f"), cv2.INTER_LINEAR
    )
    profile = np.median(rgb.min(axis=2), axis=0)
    center = np.flatnonzero(abs(offsets) <= 6)
    peak = center[np.argmax(profile[center])]
    if peak in (center[0], center[-1]):
        return None
    left = np.arange(max(0, peak - 40), peak)
    right = np.arange(peak + 1, min(len(profile), peak + 41))
    floor = max(np.percentile(profile[left], 20), np.percentile(profile[right], 20))
    if profile[peak] - floor < 18:
        return None
    level = (profile[peak] + floor) / 2
    left_edge = left[profile[left] <= level]
    right_edge = right[profile[right] <= level]
    if not len(left_edge) or not len(right_edge):
        return None
    lo, hi = left_edge[-1], right_edge[0]
    y0 = np.interp(level, profile[lo : lo + 2], offsets[lo : lo + 2])
    y1 = np.interp(
        level, profile[hi - 1 : hi + 1][::-1], offsets[hi - 1 : hi + 1][::-1]
    )
    if not 1 <= y1 - y0 <= 12:
        return None
    return float((y1 + y0) / 2)


def prepare(data):
    rng = np.random.default_rng(1337)
    out = data / "joint_refine_result/analysis/blind_review"
    out.mkdir(parents=True, exist_ok=True)
    cache = np.load(
        data / "joint_refine_result/analysis/solver_benchmark/problem.npy",
        allow_pickle=True,
    ).item()
    pools = {
        g: []
        for g in ("Side line bottom", "Middle line", "other straight", "Middle circle")
    }
    for fid, obs in zip(
        cache["frame_ids"], cache["estimate_kwargs"]["paired_lines_lst"]
    ):
        for name, line in sorted(obs.items()):
            pts = np.asarray(line["2d_pts"])
            if len(pts) < 2:
                continue
            for ix, point in enumerate(pts):
                t = pts[min(ix + 1, len(pts) - 1)] - pts[max(ix - 1, 0)]
                if np.linalg.norm(t) < 1e-6:
                    continue
                t = t / np.linalg.norm(t)
                pools[name if name in pools else "other straight"].append(
                    (fid, name, ix, point, t)
                )
    selected = []
    for rows in pools.values():
        used = set()
        for rid in rng.permutation(len(rows)):
            row = rows[rid]
            if row[0] not in used:
                selected.append(row)
                used.add(row[0])
            if len(used) == 8:
                break
    rng.shuffle(selected)
    labels = []
    tiles = []
    for number, (fid, name, ix, p, t) in enumerate(selected, 1):
        n = np.array([-t[1], t[0]])
        offset = int(rng.integers(-7, 8))
        img = cv2.imread(str(data / "warmup_frames" / f"{fid:05d}.png"))
        patch = sample_patch(img, p - offset * n, t, n, 49, 33)
        tile = Image.new("RGB", (242, 168), "#202832")
        tile.paste(
            Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)).resize(
                (196, 132), Image.Resampling.NEAREST
            ),
            (36, 19),
        )
        draw = ImageDraw.Draw(tile)
        draw.text((3, 0), f"#{number:02}", fill="white")
        for v in range(-16, 17, 4):
            yy = 21 + (v + 16) * 4
            draw.text((4, yy - 6), str(v), fill="white")
            draw.line((30, yy, 35, yy), fill="#c5cdd3")
        xx = 36 + 24 * 4 + 2
        draw.line((xx, 13, xx, 18), fill="#69f2e2", width=2)
        draw.line((xx, 151, xx, 156), fill="#69f2e2", width=2)
        tiles.append(tile)
        labels.append(
            dict(
                number=number,
                frame=int(fid),
                mark=name,
                sample=int(ix),
                detector_y=offset,
                proposed_delta=estimate_center(img, p, t, n),
            )
        )
    for start in range(0, len(tiles), 8):
        sheet = Image.new("RGB", (4 * 242, 2 * 168), "#202832")
        for k, tile in enumerate(tiles[start : start + 8]):
            sheet.paste(tile, ((k % 4) * 242, (k // 4) * 168))
        sheet.save(out / f"raw_{start + 1:02}_{start + 8:02}.png")
    (out / "sample_key.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    return out


def score(out):
    labels = json.loads((out / "visual_reads.json").read_text(encoding="utf-8"))["y"]
    key = json.loads((out / "sample_key.json").read_text(encoding="utf-8"))
    assert len(key) == len(labels)
    paired = []
    raw = []
    for row, y in zip(key, labels):
        if y is None:
            continue
        baseline = row["detector_y"] - y
        raw.append(abs(baseline))
        if row["proposed_delta"] is not None:
            paired.append((abs(baseline), abs(baseline + row["proposed_delta"])))
    paired = np.asarray(paired)
    result = dict(
        total=len(labels),
        readable=len(raw),
        paired=len(paired),
        all_readable_baseline_median=float(np.median(raw)),
        all_readable_baseline_p90=float(np.quantile(raw, 0.9)),
        paired_median_baseline_proposal=np.median(paired, axis=0).tolist(),
        paired_mean_baseline_proposal=paired.mean(axis=0).tolist(),
        paired_p90_baseline_proposal=np.quantile(paired, 0.9, axis=0).tolist(),
        total_proposals=sum(row["proposed_delta"] is not None for row in key),
        ambiguous_with_proposal=sum(
            y is None and row["proposed_delta"] is not None
            for y, row in zip(labels, key)
        ),
    )
    (out / "blind_scores.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(result)


def frame_sheets(data):
    out = data / "joint_refine_result/analysis/blind_review"
    out.mkdir(parents=True, exist_ok=True)
    root = data / "warmup_frames_dir"
    poses = []
    for p in root.glob("*.npy"):
        record = np.load(p, allow_pickle=True).item()
        axis = record["w2c"][2, :3]
        poses.append((np.arctan2(axis[0], -axis[1]), int(record["index"])))
    poses.sort()
    selected = [
        poses[i][1] for i in np.linspace(0, len(poses) - 1, 12).round().astype(int)
    ]
    for offset in (0, 6):
        canvas = Image.new("RGB", (1280, 3 * 382), "#202832")
        draw = ImageDraw.Draw(canvas)
        for i, fid in enumerate(selected[offset : offset + 6]):
            x, y = (i % 2) * 640, (i // 2) * 382
            img = Image.open(data / "warmup_frames" / f"{fid:05d}.png").convert("RGB")
            canvas.paste(img.resize((640, 360), Image.Resampling.LANCZOS), (x, y + 22))
            draw.text((x + 4, y + 3), f"{fid:05d}", fill="white")
        canvas.save(out / f"field_presence_{offset // 6 + 1}.jpg", quality=94)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("D:/work_data/virtualAds_data"))
    p.add_argument(
        "--score",
        action="store_true",
        help="Score already-recorded visual reads, without regenerating the sample.",
    )
    p.add_argument(
        "--frames",
        action="store_true",
        help="Generate raw full-field sheets for visibility checks.",
    )
    args = p.parse_args()
    if args.frames:
        frame_sheets(args.data)
    elif args.score:
        score(args.data / "joint_refine_result/analysis/blind_review")
    else:
        print(prepare(args.data))
