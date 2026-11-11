"""Analysis-only comparisons of ROI pixel geometry; no production settings are altered."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.lsd_audit.audit_stripes import SoccerLSD, collect, summarize
import soccer_lsd


class CorrectCrop(SoccerLSD):
    @classmethod
    def inverse_transform(cls, lines2d, rotation_matrix, center, size):
        patch_size = np.asarray(size, dtype=np.int32)
        origin = np.asarray(center) - (patch_size - 1) / 2.0
        xy = lines2d.reshape(-1, 2) + origin
        return cv2.transform(xy[None], cv2.invertAffineTransform(rotation_matrix))[
            0
        ].reshape(-1, 4)


class CorrectCropWithLens(CorrectCrop):
    def _lsd_ocv_backend(
        self,
        image,
        line,
        K,
        w2c,
        dist_coeffs,
        line_name=None,
        invalid_bbox_lst=None,
        valid_mask=None,
    ):
        project = soccer_lsd.project

        def project_roi(points, K, w2c):
            return project(points, K, w2c, dist_coeffs)

        # Only the search segment projection changes during this method call.
        with patch.object(soccer_lsd, "project", project_roi):
            return super()._lsd_ocv_backend(
                image,
                line,
                K,
                w2c,
                dist_coeffs,
                line_name,
                invalid_bbox_lst,
                valid_mask,
            )


def roi_sweep(data, out):
    detector = SoccerLSD()
    rows = []
    for file in sorted((data / "warmup_frames_dir").glob("*.npy")):
        z = np.load(file, allow_pickle=True).item()
        K, w2c, dc = z["K"], z["w2c"], z["dist_coeffs"]
        for name in detector.line_names:
            xyz = detector.lines_dict_3d[name]
            if ((xyz @ w2c[:3, :3].T + w2c[:3, 3])[:, 2] <= 0).any():
                continue
            raw = detector.line_clipping(soccer_lsd.project(xyz, K, w2c), [1080, 1920])
            if raw is None or np.linalg.norm(raw[1] - raw[0]) < 2:
                continue
            # Sample 33 equispaced ideal pixels on the visible segment and distort the same rays.
            # The distance to the original chord normal is independent of motion along its tangent.
            q = np.linspace(raw[0], raw[1], 33)
            normalized = (q - K[:2, 2]) / np.diag(K)[:2]
            radius2 = (normalized**2).sum(axis=1, keepdims=True)
            distorted = (normalized * (1 + dc[0] * radius2)) * np.diag(K)[:2] + K[:2, 2]
            visible = ((distorted >= 0) & (distorted <= [1919, 1079])).all(axis=1)
            if not visible.any():
                continue
            delta = raw[1] - raw[0]
            normal = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
            distance = np.abs((distorted - q) @ normal)[visible]
            rows.append(
                dict(
                    frame=z["index"],
                    segment=name,
                    rays=int(visible.sum()),
                    mean_normal_px=float(np.mean(distance)),
                    max_normal_px=float(np.max(distance)),
                    rays_over_halfwidth=int(sum(distance > 30)),
                )
            )
    with (out / "roi_displacements.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    limits = np.array([r["max_normal_px"] for r in rows])
    return dict(
        visible_segments=len(rows),
        rays=sum(r["rays"] for r in rows),
        rays_over_30px=sum(r["rays_over_halfwidth"] for r in rows),
        segments_over_30px=int(sum(limits > 30)),
        segment_max_median_px=float(np.median(limits)),
        segment_max_p90_px=float(np.percentile(limits, 90)),
        segment_max_px=float(max(limits)),
    )


def csv_rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def by_mark(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["frame"], r["marking"])].append(r)
    return groups


def results(rows):
    def typed(group):
        return [
            {**r, "offset_px": float(r["offset_px"]) if r["offset_px"] else None}
            for r in group
        ]

    return {
        kind: summarize(typed([r for r in rows if r["kind"] == kind]))
        for kind in ("straight", "arc")
    }


def common_comparison(base, modified):
    a, b = by_mark(base), by_mark(modified)
    keys = a.keys() & b.keys()
    member_base = [r for k in keys for r in a[k]]
    member_mod = [r for k in keys for r in b[k]]
    same = defaultdict(list)
    for k in keys:
        p = np.array([[float(z["x"]), float(z["y"])] for z in a[k]])
        q = np.array([[float(z["x"]), float(z["y"])] for z in b[k]])
        distances = np.linalg.norm(p[:, None] - q[None, :], axis=2)
        for i, j in enumerate(np.argmin(distances, axis=1)):
            if np.argmin(distances[:, j]) != i or distances[i, j] > 8:
                continue
            x, y = a[k][i], b[k][j]
            if x["status"] == y["status"] == "supported":
                same[x["kind"]].append(
                    [abs(float(x["offset_px"])), abs(float(y["offset_px"]))]
                )
    pairs = {}
    for kind, values in same.items():
        m = np.array(values)
        pairs[kind] = dict(
            n=len(m),
            original_median=float(np.median(m[:, 0])),
            modified_median=float(np.median(m[:, 1])),
            mean_paired_delta=float((m[:, 1] - m[:, 0]).mean()),
            median_paired_delta=float(np.median(m[:, 1] - m[:, 0])),
        )
    return dict(
        original_keys=len(a),
        modified_keys=len(b),
        common_keys=len(keys),
        lost=sorted(a.keys() - b.keys()),
        gained=sorted(b.keys() - a.keys()),
        original_on_common=results(member_base),
        modified_on_common=results(member_mod),
        mutual_neighbors_within_8px=pairs,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--phase", choices=["inverse", "inverse_distortion", "report"], required=True
    )
    args = p.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if args.phase == "report":
        base = csv_rows(out / "stripe_profiles.csv")
        a = csv_rows(out / "inverse_profiles.csv")
        b = csv_rows(out / "inverse_distortion_profiles.csv")
        report = dict(
            original=results(base),
            inverse=results(a),
            inverse_distortion=results(b),
            inverse_comparison=common_comparison(base, a),
            inverse_distortion_comparison=common_comparison(base, b),
            distortion_increment=common_comparison(a, b),
            roi_displacements=roi_sweep(args.data, out),
        )
        (out / "roi_experiment.json").write_text(
            json.dumps(report, indent=2), encoding="utf8"
        )
        print("Report written.")
    else:
        cv2.setNumThreads(2)
        cls = CorrectCrop if args.phase == "inverse" else CorrectCropWithLens
        rows = collect(args.data, cls)
        with (out / f"{args.phase}_profiles.csv").open(
            "w", encoding="utf8", newline=""
        ) as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        print(args.phase, len(rows))


if __name__ == "__main__":
    main()
