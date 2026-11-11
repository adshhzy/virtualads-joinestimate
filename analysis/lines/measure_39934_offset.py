"""Decompose the native target error into observation, ground-coordinate and projection terms."""
import json

import numpy as np
from analysis.geometry.geometry_probe_common import BASE, DATA, DEST, load_cache
from analysis.geometry.score_geometry_probe import read_csv, write_csv
import utils
from analysis.lines.straight_projection_errors import ProjectedSegment


def measure():
    fid = 39934
    saved = load_cache("full")
    i = saved["frame_ids"].index(fid)
    frame = np.load(BASE / "refined_frames.npy", allow_pickle=True)[i]
    assert frame["frame_id"] == fid
    kw = saved["estimate_kwargs"]
    m = kw["paired_lines_lst"][i]["Side line bottom"]
    samples = m["2d_pts"]
    order = np.argsort(samples[:, 0])
    curve = ProjectedSegment(frame, m["3d_line"])
    stations = [r for r in read_csv(BASE / "comparison/straight_points.csv") if r["label"] == "Side line bottom"
                and int(r["frame_id"]) == fid and r["group"] in ("manual", "new_station")]
    points = []
    for r in stations:
        xy = np.array([float(r["x"]), float(r["y"])])
        hit = curve.nearest(xy)
        ground, valid = utils.unproject(xy[None,:], frame["K"], frame["w2c"], frame["dist_coeffs"], grounding=True)
        assert valid[0]
        bracket = np.searchsorted(samples[order, 0], xy[0])
        if not 0 < bracket < len(order):
            raise ValueError("Interpolation would extrapolate the detected strip.")
        estimated = np.interp(xy[0], samples[order, 0], samples[order, 1])
        def shift_dy(width):
            line = m["3d_line"].copy()
            line[:,1] = width/2
            return ProjectedSegment(frame, line).nearest(xy)["y"] - xy[1]
        points.append(dict(x=xy[0], y=xy[1], sample_y_minus_paint=estimated-xy[1],
                           projection_y_minus_paint=hit["y"]-xy[1], closest_distance=hit["dist_px"],
                           world_x=ground[0,0], world_y=ground[0,1], ground_offset_m=ground[0,1]-34.,
                           fixed_pose_dy_per_m_width=(shift_dy(68.01)-shift_dy(67.99))/.02))
    ground, valid = utils.unproject(samples, frame["K"], frame["w2c"], frame["dist_coeffs"], grounding=True)
    assert valid.all()
    ground_delta = ground[:,1]-34
    costs = dict(samples=len(samples), mean_sample_ground_offset_m=float(np.mean(ground_delta)),
                 mean_sample_image_distance=float(np.mean([curve.nearest(x)["dist_px"] for x in samples])),
                 near_line_cost_39934=float(.5*np.sum((8*kw["line_points_total_weights"]*ground_delta)**2)),
                 cost_all=(json.loads((DEST/"control/nominal/full/model.json").read_text()))["cost"])
    q = kw["gb_matching_dict"]
    rows = []
    projected = utils.project(q["pts3d"][i], frame["K"], frame["w2c"], frame["dist_coeffs"])
    for k, xy, w, pred, mult in zip(q["kpidx"][i], q["pts2d"][i], q["pts3d"][i], projected,
                                    q["observation_weights"][i], strict=True):
        rows.append(dict(id=int(k), y_m=float(w[1]), dy_px=pred[1]-xy[1], dx_px=pred[0]-xy[0],
                         residual_multiplier=float(mult), cost=.5*np.sum((mult*(xy-pred))**2)))
    write_csv(DEST/"39934_global_anchors.csv", rows)
    write_csv(DEST/"39934_paint_and_ground.csv", points)
    (DEST/"39934_energy.json").write_text(json.dumps(costs, indent=2))
    print(json.dumps(costs), points)


if __name__ == "__main__":
    measure()
