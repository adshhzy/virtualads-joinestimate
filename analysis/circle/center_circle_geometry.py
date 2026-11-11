"""Audit keypoint 51 and the exact circle vs the integer-pixel gallery polygon."""

import argparse
from pathlib import Path
import sys

import numpy as np

from analysis.circle.center_circle_metrics import PhysicalCircle, write_csv

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils import line_world_coords_3D_interpolated, project  # noqa: E402


RADIUS = 9.15


def distance_to_segments(points, segments):
    """Unsigned distance to the nearest segment, including its endpoints."""
    edges = segments[:, 1] - segments[:, 0]
    delta = points[:, None, :] - segments[None, :, 0, :]
    length2 = np.sum(edges**2, axis=1)
    t = np.clip(np.sum(delta * edges, axis=2) / np.maximum(length2, 1e-12), 0, 1)
    return np.sqrt(np.min(np.sum((delta - t[:, :, None] * edges) ** 2, axis=2), axis=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("D:/work_data/virtualAds_data")
    )
    args = parser.parse_args()
    result = args.data / "joint_refine_result"
    cache = np.load(
        result / "analysis/solver_benchmark/problem.npy", allow_pickle=True
    ).item()
    problem = cache["estimate_kwargs"]
    global_points = problem["gb_matching_dict"]
    raw = {}
    for path in sorted((args.data / "warmup_frames_dir").glob("*.npy")):
        record = np.load(path, allow_pickle=True).item()
        raw[int(record["index"])] = record
    refined = {
        int(r["frame_id"]): r
        for r in np.load(result / "refined_frames.npy", allow_pickle=True)
    }

    field = np.asarray(line_world_coords_3D_interpolated)
    on_ring = np.isclose(np.linalg.norm(field[:, :, :2], axis=2), RADIUS)
    segments = field[on_ring.all(axis=1) & (field[:, :, 2] == 0).all(axis=1)]
    if not len(segments):
        raise ValueError("No center-circle segments in the rendering template")

    rows, polygon_differences = [], []
    for i, fid in enumerate(cache["frame_ids"]):
        fid = int(fid)
        match = np.flatnonzero(np.ravel(global_points["kpidx"][i]) == 51)
        if len(match) > 1:
            raise ValueError(f"Repeated global keypoint 51 in frame {fid}")
        anchor = np.asarray(global_points["pts3d"][i])[match]
        radius = float(np.linalg.norm(anchor[0, :2])) if len(anchor) else None
        mark = problem["paired_lines_lst"][i].get("Middle circle")
        pts = np.asarray(mark["2d_pts"]) if mark else np.empty((0, 2))
        row = {
            "frame_id": fid,
            "circle_samples": len(pts),
            "keypoint51_radius_m": radius,
            "gallery_chords": len(segments),
        }
        for state, camera in (("raw", raw[fid]), ("refined", refined[fid])):
            cam = camera["K"], camera["w2c"], camera["dist_coeffs"]
            displacement = None
            if len(anchor):
                alternate = anchor.copy()
                alternate[:, :2] *= RADIUS / radius
                displacement = float(
                    np.linalg.norm(project(alternate, *cam) - project(anchor, *cam))
                )
            row[state + "_kp51_radial_resnap_px"] = displacement
            ideal_mean = polygon_mean = diff_mean = diff_max = None
            if len(pts):
                center, physical_radius = mark["3d_circle"]
                if not (np.allclose(center, 0) and np.isclose(physical_radius, RADIUS)):
                    raise ValueError(f"Unexpected physical circle in frame {fid}")
                curve = PhysicalCircle(camera, center, physical_radius)
                ideal = np.abs([curve.nearest(pt)[0] for pt in pts])
                # Mirror utils.draw_field: project world endpoints, round to pixels,
                # then draw the individual chords. Compare line center, not stroke width.
                pixels = np.rint(project(segments.reshape(-1, 3), *cam)).reshape(
                    -1, 2, 2
                )
                polygon = distance_to_segments(pts, pixels)
                gap = abs(polygon - ideal)
                ideal_mean, polygon_mean = float(ideal.mean()), float(polygon.mean())
                diff_mean, diff_max = float(gap.mean()), float(gap.max())
                if state == "refined":
                    polygon_differences.extend(gap)
            row[state + "_sample_to_exact_circle_mean_px"] = ideal_mean
            row[state + "_sample_to_gallery_chords_mean_px"] = polygon_mean
            row[state + "_abs_gap_difference_mean_px"] = diff_mean
            row[state + "_abs_gap_difference_max_px"] = diff_max
        rows.append(row)
    out = result / "analysis/center_circle_review/geometry_by_frame.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(out, sorted(rows, key=lambda r: r["frame_id"]))
    for name, subset in (
        ("all", rows),
        ("circle observed", [r for r in rows if r["circle_samples"]]),
    ):
        observed = [r for r in subset if r["keypoint51_radius_m"] is not None]
        at_nine = sum(np.isclose(r["keypoint51_radius_m"], 9.0) for r in observed)
        print(
            f"{name}: {len(subset)} frames, {len(observed)} with ID51, {at_nine} at 9.00 m"
        )
    print(
        "Refined |polygon gap - exact circle gap|, median/p95/max px:",
        np.quantile(polygon_differences, [0.5, 0.95, 1]),
    )
    print(out)


if __name__ == "__main__":
    main()
