"""Measure visible paint alignment on the saved warmup frames without refitting cameras."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from soccer_lsd import SoccerLSD


OFFSETS = np.arange(-34, 34.25, 0.5, dtype=np.float32)
TANGENTS = np.arange(-7, 8, dtype=np.float32)


def sample_normals(detector, name, marking, points):
    if "circle" in name:
        center, axes, angle = cv2.fitEllipse(
            marking["selected_points"].astype(np.float32)
        )
        theta = np.deg2rad(angle)
        basis = np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
        )
        local = (points - center) @ basis
        normals = (local / (np.asarray(axes) / 2) ** 2) @ basis.T
    else:
        dense, _ = detector.line_fitting(marking["2d_pts_ori"].astype(np.float32))
        idx = np.argmin(np.linalg.norm(points[:, None] - dense[None], axis=2), axis=1)
        tangent = (
            dense[np.minimum(len(dense) - 1, idx + 1)] - dense[np.maximum(0, idx - 1)]
        )
        normals = np.stack((-tangent[:, 1], tangent[:, 0]), axis=1)
    return normals / np.maximum(1.0e-9, np.linalg.norm(normals, axis=1, keepdims=True))


def peak_center(rgb):
    # The weakest RGB channel suppresses the strong green component of grass.
    white = rgb.min(axis=1)
    peak_indices, _ = find_peaks(white, prominence=5)
    candidates = []
    for idx in peak_indices:
        peak = OFFSETS[idx]
        if abs(peak) > 18:
            continue
        flanks = [
            np.median(
                rgb[
                    (OFFSETS * sign >= peak * sign + 9)
                    & (OFFSETS * sign <= peak * sign + 15)
                ],
                axis=0,
            )
            for sign in [-1, 1]
        ]
        baseline = max(float(v.min()) for v in flanks)
        contrast = float(white[idx] - baseline)
        if contrast < 5:
            continue
        half = baseline + contrast / 2
        left, right = idx, idx
        while left > 0 and white[left] >= half:
            left -= 1
        while right + 1 < len(white) and white[right] >= half:
            right += 1
        edge_left = np.interp(half, white[left : left + 2], OFFSETS[left : left + 2])
        edge_right = np.interp(
            half,
            white[right - 1 : right + 1][::-1],
            OFFSETS[right - 1 : right + 1][::-1],
        )
        width = float(edge_right - edge_left)
        center = float((edge_left + edge_right) / 2)
        grass = min(float(g - (r + b) / 2) for r, g, b in flanks)
        candidates.append((contrast, center, width, grass))
    if not candidates:
        return None, False
    candidates.sort(reverse=True)
    best = candidates[0]
    ambiguous = any(
        c[0] >= 0.75 * best[0] and abs(c[1] - best[1]) > max(3, best[2])
        for c in candidates[1:]
    )
    return best, ambiguous


def measure(image, point, normal):
    tangent = np.array([-normal[1], normal[0]])
    coords = point + OFFSETS[None, :, None] * normal + TANGENTS[:, None, None] * tangent
    row = dict(
        status="outside",
        offset_px=None,
        width_px=None,
        contrast=None,
        flank_green=None,
        agreement_px=None,
    )
    if np.any(coords < 0) or np.any(coords > np.array(image.shape[1::-1]) - 1):
        return row
    scan = cv2.remap(image, coords.astype(np.float32), None, cv2.INTER_LINEAR).astype(
        np.float32
    )
    peak, ambiguous = peak_center(np.median(scan, axis=0))
    if peak is None:
        return dict(row, status="no_peak")
    contrast, peak_offset, width, grass = peak
    row.update(
        offset_px=peak_offset, width_px=width, contrast=contrast, flank_green=grass
    )
    if contrast < 10:
        return dict(row, status="low_contrast")
    if grass < 5:
        return dict(row, status="non_grass_flanks")
    if not 1 <= width <= 14:
        return dict(row, status="width")
    if ambiguous:
        return dict(row, status="multiple_ridges")
    estimates = [
        peak_center(np.median(chunk, axis=0))[0] for chunk in np.split(scan, 3)
    ]
    if any(est is None for est in estimates):
        return dict(row, status="inconsistent")
    agreement = float(np.ptp([est[1] for est in estimates]))
    row["agreement_px"] = agreement
    return dict(row, status="supported" if agreement <= 2 else "inconsistent")


def collect(data, detector_class=SoccerLSD):
    detector = detector_class(
        max_line_bend_ratio=0.08,
        line_sample_density=0.005,
        line_min_points=5,
        line_sample_points_max=12,
    )
    rows = []
    for path in sorted((data / "warmup_frames_dir").glob("*.npy")):
        z = np.load(path, allow_pickle=True).item()
        fid = int(z["index"])
        image = cv2.cvtColor(
            cv2.imread(str(data / "warmup_frames" / f"{fid:05d}.png")),
            cv2.COLOR_BGR2RGB,
        )
        boxes = (
            None if z.get("bboxes") is None else np.asarray(z["bboxes"]).reshape(-1, 4)
        )
        paired = detector(image, z["K"], z["w2c"], z["dist_coeffs"], boxes)
        for name, marking in paired.items():
            arc = "circle" in name
            points = marking.get("2d_pts")
            if (
                points is None
                or not len(points)
                or marking.get("3d_circle" if arc else "3d_line") is None
            ):
                continue
            normals = sample_normals(detector, name, marking, points)
            for j, (point, normal) in enumerate(zip(points, normals)):
                x, y = map(float, point)
                inside = bool(
                    boxes is not None
                    and np.any(
                        (boxes[:, 0] <= x)
                        & (x <= boxes[:, 2])
                        & (boxes[:, 1] <= y)
                        & (y <= boxes[:, 3])
                    )
                )
                result = measure(image, point, normal)
                rows.append(
                    dict(
                        frame=fid,
                        marking=name,
                        kind="arc" if arc else "straight",
                        sample=j,
                        x=x,
                        y=y,
                        nx=float(normal[0]),
                        ny=float(normal[1]),
                        inside_box=inside,
                        **result,
                    )
                )
    return rows


def summarize(rows):
    good = [r for r in rows if r["status"] == "supported"]
    errs = np.abs([r["offset_px"] for r in good])
    return dict(
        total=len(rows),
        supported=len(good),
        status_counts=dict(Counter(r["status"] for r in rows)),
        supported_within_1px=int(sum(errs <= 1)),
        supported_within_2px=int(sum(errs <= 2)),
        supported_within_3px=int(sum(errs <= 3)),
        supported_over_5px=int(sum(errs > 5)),
        supported_median_px=float(np.median(errs)) if len(errs) else None,
        supported_p90_px=float(np.percentile(errs, 90)) if len(errs) else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rows = collect(args.data)
    with (args.out / "stripe_profiles.csv").open(
        "w", newline="", encoding="utf-8"
    ) as target:
        writer = csv.DictWriter(target, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    report = dict(
        all=summarize(rows),
        by_kind={
            k: summarize([r for r in rows if r["kind"] == k])
            for k in ["straight", "arc"]
        },
        by_marking={
            k: summarize([r for r in rows if r["marking"] == k])
            for k in sorted({r["marking"] for r in rows})
        },
    )
    (args.out / "profile_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "by_marking"}, indent=2))


if __name__ == "__main__":
    main()
