"""Measure native image distance to the distorted projection of each physical finite straight marking."""
import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np
from numpy.polynomial import Polynomial
from scipy.optimize import minimize_scalar


class ProjectedSegment:
    """Brown distortion maps an undistorted finite image segment to a polynomial curve.

    't' is the corresponding fraction of the finite *world* segment. Image coordinates
    are not clipped to the sensor: the in_image flag exposes any nearest point outside it.
    The reported signed normal uses the left normal of the ordered projected endpoints.
    """

    def __init__(self, camera, world_endpoints, size=(1920, 1080)):
        self.size = size
        endpoints = np.asarray(world_endpoints, dtype=np.float64)
        self.K = np.asarray(camera["K"], dtype=np.float64)
        W = np.asarray(camera["w2c"], dtype=np.float64)
        self.xyz = endpoints @ W[:3, :3].T + W[:3, 3]
        if np.any(self.xyz[:, 2] <= 1e-6):
            raise ValueError("A finite marking crosses the camera plane; this audit expects both ends in front.")
        xy0, xy1 = self.xyz[:, :2] / self.xyz[:, 2, None]
        x, y = (Polynomial([a, b-a]) for a, b in zip(xy0, xy1))
        self.dist = np.zeros(5)
        supplied = np.asarray(camera["dist_coeffs"], float).ravel()
        self.dist[:len(supplied)] = supplied
        k1, k2, p1, p2, k3 = self.dist
        r2 = x*x+y*y
        radial = 1 + r2*(k1+r2*(k2+r2*k3))
        self.u = self.K[0, 0]*(x*radial + 2*p1*x*y + p2*(r2+2*x*x)) + self.K[0, 2]
        self.v = self.K[1, 1]*(y*radial + p1*(r2+2*y*y) + 2*p2*x*y) + self.K[1, 2]
        self.du, self.dv = self.u.deriv(), self.v.deriv()
        self.uv_derivative_product = self.u*self.du + self.v*self.dv
        self.test_t = np.linspace(0., 1., 129)
        self.test_xy = self.cv_at(self.test_t)

    def nearest(self, xy):
        x, y = np.asarray(xy, float)
        stationary = (self.uv_derivative_product - x*self.du - y*self.dv).roots()
        inside = (abs(stationary.imag) < 1.e-8) & (stationary.real > 0) & (stationary.real < 1)
        ss = np.r_[0., stationary[inside].real, 1.]
        points = np.column_stack((self.u(ss), self.v(ss)))
        delta = [x,y] - points
        distances = np.linalg.norm(delta, axis=1)
        j = np.argmin(distances)
        s = ss[j]
        tangent = np.array([self.du(s), self.dv(s)])
        speed = np.linalg.norm(tangent)
        if speed <= 1.e-8:
            raise ValueError("Degenerate projected line has no measurable image normal")
        normal = np.array([-tangent[1], tangent[0]])/speed
        z0, z1 = self.xyz[:, 2]
        t = s*z0 / ((1-s)*z1+s*z0)
        u, v = points[j]
        return dict(x=float(u), y=float(v), dist_px=float(distances[j]), normal_px=float(delta[j] @ normal),
                    t=float(t), endpoint=bool(s == 0 or s == 1),
                    in_image=bool(0 <= u < self.size[0] and 0 <= v < self.size[1]),
                    nx=float(normal[0]), ny=float(normal[1]))

    def cv_at(self, t):
        t = np.atleast_1d(t)
        xyz = self.xyz[0]+t[:, None]*(self.xyz[1]-self.xyz[0])
        return cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), self.K, self.dist)[0].reshape(-1, 2)

    def reference_distance(self, xy):
        """Independent numerical search in physical world coordinates and OpenCV pixels."""
        sampled = np.linalg.norm(self.test_xy - xy, axis=1)
        local = np.flatnonzero((sampled[1:-1] <= sampled[:-2]) & (sampled[1:-1] <= sampled[2:])) + 1
        best = float(min(sampled[0], sampled[-1]))
        for j in np.unique(np.r_[0, local, len(sampled)-1]):
            lo, hi = self.test_t[max(0, j-1)], self.test_t[min(len(sampled)-1, j+1)]
            refined = minimize_scalar(lambda t: float(np.linalg.norm(self.cv_at(t)[0]-xy)),
                                      bounds=(lo,hi), method="bounded", options={"xatol":1e-13})
            best = min(best, refined.fun)
        return best


def get_solution(root):
    saved = np.load(root/"analysis/solver_benchmark/problem.npy", allow_pickle=True).item()
    cameras = {int(c["frame_id"]):c for c in np.load(root/"refined_frames.npy", allow_pickle=True)}
    assert set(cameras) == set(saved["frame_ids"])
    return saved, cameras


def write_csv(path, rows):
    stage = path.with_suffix(".stage.csv")
    with stage.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(stage, path)


def statistics(rows):
    out = {"n": len(rows), "frames": len({r["frame_id"] for r in rows}),
           "paint_n": sum(r["paint_status"] == "supported" for r in rows)}
    for source in ("", "paint_"):
        for camera in ("v2", "normal"):
            key = source + camera
            v = np.array([r[key+"_dist_px"] for r in rows if r[key+"_dist_px"] is not None])
            for metric, f in (("mae", np.mean), ("rms", lambda a: np.sqrt(np.mean(a*a))),
                              ("median", np.median), ("p90", lambda a: np.quantile(a, .90)), ("max", np.max)):
                out[key+"_"+metric+"_px"] = float(f(v)) if len(v) else None
            out[key+"_endpoint_n"] = sum(r[key+"_endpoint"] is True for r in rows)
            out[key+"_offscreen_n"] = sum(r[key+"_in_image"] is False for r in rows)
        a,b = out[source+"v2_mae_px"],out[source+"normal_mae_px"]
        out[source+"delta_mae_px"] = b-a if a is not None else None
    return out


def measure(data, out, paint_csv, baseline=None, variant=None, new_sample_reference=False):
    baseline = baseline or data/"joint_refine_result_circle_v2"
    variant = variant or data/"joint_refine_result_circle_normal"
    v2, a = get_solution(baseline)
    normal, b = get_solution(variant)
    assert list(v2["frame_ids"]) == list(normal["frame_ids"])
    old, new = v2["estimate_kwargs"], normal["estimate_kwargs"]
    size = tuple(map(int, reversed(new["resolution"])))
    assert list(new["resolution"]) == list(old["resolution"])
    paint = {}
    if paint_csv:
        with paint_csv.open(encoding="utf-8-sig", newline="") as stream:
            for r in csv.DictReader(stream):
                key = int(r["frame_id"]), r["label"], int(r["sample_index"])
                if key in paint:
                    raise ValueError(f"Duplicate paint reading {key}")
                paint[key] = r
    rows, frame_rows, group_rows, labels = [], [], [], set()
    forward_discrepancy = 0.
    nearest_discrepancy = 0.
    total_checked = 0
    new_ids = normal["frame_ids"]
    for fid, previous, current in zip(new_ids, old["paired_lines_lst"],
                                      new["paired_lines_lst"], strict=True):
        fid = int(fid)
        frame = []
        if not new_sample_reference:
            assert list(previous) == list(current)
        for label, mark in current.items():
            if "circle" in label or mark["2d_pts"] is None:
                continue
            if label in previous:
                np.testing.assert_array_equal(previous[label]["3d_line"], mark["3d_line"])
            if not new_sample_reference:
                np.testing.assert_array_equal(previous[label]["2d_pts"], mark["2d_pts"])
            segments = {name:ProjectedSegment(c, mark["3d_line"], size) for name,c in (("v2",a[fid]),("normal",b[fid]))}
            samples = []
            for i, p in enumerate(mark["2d_pts"]):
                photo = paint.get((fid, label, i), {})
                if paint_csv and not photo:
                    raise ValueError(f"Missing paint row for {fid} / {label} / {i}")
                if photo:
                    np.testing.assert_allclose([float(photo["x"]), float(photo["y"])], p, atol=1e-6, rtol=0)
                accepted = photo.get("paint_status") == "supported"
                center = [float(photo["paint_x"]), float(photo["paint_y"])] if accepted else None
                row = dict(frame_id=fid, label=label, sample_index=i, x=float(p[0]), y=float(p[1]),
                           paint_status=photo.get("paint_status", "pending"), paint_x=center[0] if accepted else None,
                           paint_y=center[1] if accepted else None)
                for name, seg in segments.items():
                    for prefix, point in (("", p), ("paint_", center)):
                        hit = seg.nearest(point) if point is not None else {k:None for k in (
                            "x","y","dist_px","normal_px","t","endpoint","in_image","nx","ny")}
                        row.update({prefix+name+"_"+k:v for k,v in hit.items()})
                        if point is not None:
                            diff = np.linalg.norm(seg.cv_at(hit["t"])[0] - [hit["x"],hit["y"]])
                            forward_discrepancy = max(diff,forward_discrepancy)
                            nearest_discrepancy = max(nearest_discrepancy,abs(hit["dist_px"]-seg.reference_distance(point)))
                            total_checked += 1
                samples.append(row)
            labels.add(label)
            group_rows.append(dict(frame_id=fid,label=label,**statistics(samples)))
            frame.extend(samples)
        rows.extend(frame)
        frame_rows.append(dict(frame_id=fid,**statistics(frame)))
    expected = sum(len(m["2d_pts"]) for frame in new["paired_lines_lst"] for name,m in frame.items()
                   if "circle" not in name and m.get("2d_pts") is not None)
    if len(rows) != expected or (paint_csv and len(paint) != len(rows)):
        raise ValueError("Unexpected number of straight points or frames")
    if forward_discrepancy > 1.e-6:
        raise ArithmeticError(f"Curve parameterization disagrees with OpenCV by {forward_discrepancy:g} px")
    if nearest_discrepancy > 1.e-5:
        raise ArithmeticError(f"Continuous curve distance disagrees with independent minimization by {nearest_discrepancy:g} px")
    label_rows = [dict(label=label,**statistics([r for r in rows if r["label"] == label])) for label in sorted(labels)]
    out.mkdir(parents=True, exist_ok=True)
    if not paint_csv:
        write_csv(out/"points_fit_only.csv", rows)
        return
    write_csv(out/"points.csv", rows)
    write_csv(out/"frame_summary.csv", frame_rows)
    write_csv(out/"label_summary.csv", label_rows)
    write_csv(out/"frame_label_summary.csv", group_rows)
    summary = dict(frames=len(new_ids), frame_ids=list(map(int,new_ids)),
                   methods={"dist_px":"Minimum Euclidean distance to the two physical endpoints or to any stationary point of squared native-image distance on the continuous projected segment. Projections include per-frame lens distortion.",
                            "normal_px":"Dot product of observation minus closest projection with the unit left normal of the ordered projected segment. At physical endpoints its absolute value may be less than the Euclidean distance.",
                            "paint":"Fixed image-only readings from paint_readings.csv. Metrics use only supported on-image paint centers near the actual fit samples."},
                   baseline=str(baseline), variant=str(variant), reference="candidate_fit_pixels",
                   overall=statistics(rows), labels=label_rows,
                   cv_forward_check={"evaluated_points":total_checked,"max_discrepancy_px":float(forward_discrepancy),
                                     "max_nearest_distance_difference_px":float(nearest_discrepancy)})
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps(summary["overall"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("D:/work_data/virtualAds_data"))
    p.add_argument("--out", type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--variant", type=Path)
    p.add_argument("--new-sample-reference", action="store_true",
                   help="Measure both final cameras at the new fit's exact observed pixels.")
    p.add_argument("--paint-csv", type=Path)
    p.add_argument("--fit-only", action="store_true")
    args = p.parse_args()
    out = args.out or (args.variant or args.data/"joint_refine_result_circle_normal")/"straight_line_review"
    measure(args.data, out, None if args.fit_only else (args.paint_csv or out/"paint_readings.csv"),
            args.baseline,args.variant,args.new_sample_reference)


if __name__ == "__main__":
    main()
