"""Verify that both published fits use one shared tripod/roll and shared k1(f/H)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import parse_params


def read(root):
    rows = {int(r["frame_id"]): r for r in np.load(root/"refined_frames.npy", allow_pickle=True)}
    with np.load(root/"refined_result.npz") as z:
        params, center, polynomial = z["camera_params"], z["tripod_params"], z["distort_params"]
        ids = list(map(int, z["frame_ids"]))
    resolution = json.loads((root/"summary.json").read_text())["resolution"]
    assert center.shape == (4,) and polynomial.shape == (1, 4) and sorted(rows) == sorted(ids)
    axis_error = max(np.linalg.norm(np.linalg.inv(r["w2c"])[:3, 3] - center[:3]) for r in rows.values())
    curve_error = max(abs(np.polyval(polynomial[0], r["K"][0,0]/resolution[0])-r["dist_coeffs"][0])
                      for r in rows.values())
    assert max(axis_error, curve_error) < 1.e-8
    for frame_id, p in zip(ids, params, strict=True):
        expect = parse_params(resolution, p, center, polynomial)
        for part, val in zip(("K", "w2c", "dist_coeffs"), expect, strict=True):
            np.testing.assert_allclose(rows[frame_id][part], val, rtol=0, atol=1.e-9)
    return rows, dict(shared_tripod_and_roll=center.tolist(), k1_coefficients=polynomial[0].tolist(),
                      maximum_center_mismatch_m=float(axis_error), maximum_k1_mismatch=float(curve_error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--new", required=True, type=Path)
    opt = parser.parse_args()
    a, info_a = read(opt.baseline)
    b, info_b = read(opt.new)
    assert a.keys() == b.keys()
    def difference(i):
        ray_a, ray_b = a[i]["w2c"][2, :3], b[i]["w2c"][2, :3]
        return dict(focal_change_px=float(b[i]["K"][0,0]-a[i]["K"][0,0]),
                    k1_change=float(b[i]["dist_coeffs"][0]-a[i]["dist_coeffs"][0]),
                    look_angle_change_degrees=float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(ray_a, ray_b)),
                                                                           ray_a @ ray_b))))
    values = {i: difference(i) for i in sorted(a)}
    tripod_delta = np.asarray(info_b["shared_tripod_and_roll"]) - info_a["shared_tripod_and_roll"]
    report = dict(frames=len(values), baseline=info_a, new=info_b,
                  shared_center_displacement_m=float(np.linalg.norm(tripod_delta[:3])),
                  shared_roll_change_degrees=float(tripod_delta[3]),
                  by_frame=values)
    (opt.new/"run_record/ptz_audit.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print("Shared center change (m):", report["shared_center_displacement_m"],
          "roll change (degrees):", report["shared_roll_change_degrees"])


if __name__ == "__main__":
    main()
