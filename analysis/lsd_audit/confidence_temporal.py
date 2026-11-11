"""Check paint at positions transferred to nearby PNGs by independent feature homographies."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.lsd_audit.audit_stripes import measure


def ud(q, z):
    return cv2.undistortPoints(
        q.reshape(-1, 1, 2).astype(float),
        z["K"],
        np.r_[z["dist_coeffs"], np.zeros(4)],
        P=z["K"],
    ).reshape(-1, 2)


def transfer(q, a, b, H):
    q = cv2.perspectiveTransform(ud(q, a).reshape(-1, 1, 2), H).reshape(-1, 2)
    normalized = (q - b["K"][:2, 2]) / np.diag(b["K"])[:2]
    factor = 1 + b["dist_coeffs"][0] * np.sum(normalized**2, axis=1, keepdims=True)
    return normalized * factor * np.diag(b["K"])[:2] + b["K"][:2, 2]


def direction(source, target, matches, rows, data):
    p0, p1 = ud(matches[0], source), ud(matches[1], target)
    H = cv2.findHomography(p0, p1, method=0)[0]
    hull = cv2.convexHull(p0.astype(np.float32))
    image = cv2.cvtColor(
        cv2.imread(str(data / "warmup_frames" / f"{target['index']:05d}.png")),
        cv2.COLOR_BGR2RGB,
    )
    for r in rows:
        p = np.array([float(r["x"]), float(r["y"])])
        if cv2.pointPolygonTest(hull, tuple(ud(p[None], source)[0]), False) < 0:
            continue
        n = np.array([float(r["nx"]), float(r["ny"])])
        tangent = np.array([-n[1], n[0]])
        y = transfer(np.stack((p, p + tangent)), source, target, H)
        tang = y[1] - y[0]
        tang /= np.linalg.norm(tang)
        obs = measure(image, y[0], np.array([-tang[1], tang[0]]))
        yield dict(
            frame=r["frame"],
            marking=r["marking"],
            sample=r["sample"],
            tier=r["tier"],
            other=target["index"],
            x_other=float(y[0, 0]),
            y_other=float(y[0, 1]),
            status=obs["status"],
            offset_px=obs["offset_px"],
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    records = {}
    for f in (a.data / "warmup_frames_dir").glob("*.npy"):
        z = np.load(f, allow_pickle=True).item()
        records[z["index"]] = z
    rows = defaultdict(list)
    with (a.out / "confidence_rows.csv").open(encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            rows[int(r["frame"])].append(r)
    matches = np.load(
        a.data / "warmup_matching_result/match_result.npy", allow_pickle=True
    )
    checks = []
    edges = 0
    for m in matches:
        i, j = m["frame_id_i"], m["frame_id_j"]
        if j - i > 25 or m["num_matches"] < 30:
            continue
        edges += 1
        checks.extend(
            direction(
                records[i], records[j], (m["pts_cur"], m["pts_nb"]), rows[i], a.data
            )
        )
        checks.extend(
            direction(
                records[j], records[i], (m["pts_nb"], m["pts_cur"]), rows[j], a.data
            )
        )
    with (a.out / "temporal_checks.csv").open("w", encoding="utf8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=checks[0])
        w.writeheader()
        w.writerows(checks)
    distinct = defaultdict(list)
    for row in checks:
        distinct[(row["frame"], row["marking"], row["sample"], row["tier"])].append(row)
    counts = defaultdict(Counter)
    for (*idx, tier), values in distinct.items():
        valid = [abs(v["offset_px"]) for v in values if v["status"] == "supported"]
        counts[tier]["in_hulls"] += 1
        if valid:
            counts[tier]["measured_in_other_frame"] += 1
            if np.median(valid) <= 3:
                counts[tier]["within_3px_other"] += 1
    info = dict(
        edge_count=edges,
        directional_checks=len(checks),
        unique_samples=len(distinct),
        source_frames=len(set(x["frame"] for x in checks)),
        by_tier=counts,
    )
    (a.out / "temporal_summary.json").write_text(
        json.dumps(info, indent=2), encoding="utf8"
    )
    print(info)


if __name__ == "__main__":
    main()
