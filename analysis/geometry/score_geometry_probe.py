"""Compare camera hypotheses at frozen, identical native-image paint coordinates."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from analysis.geometry.geometry_probe_common import BASE, DATA, DEST, json_default, load_cache
from analysis.lines.straight_projection_errors import ProjectedSegment
from analysis.circle.center_circle_metrics import PhysicalCircle
import joint_refine_estimate as entry
import utils
from joinestimate.geometry.pitch_result import NOMINAL_CIRCLES, ResultPitch, legacy_resize as resize


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def circle_curve(camera, pitch, label, circles, model=None):
    """The frozen V4 manifest contains center-circle readings; named penalty arcs use finite paint."""
    center, radius = circles[label] if label in circles else NOMINAL_CIRCLES[label]
    if label == 'Middle circle':
        if model is not None:
            center, radius = model.get('circle_center_xyz', center), model.get('circle_radius_m', radius)
        center, radius = pitch.circle((center, radius))
        return PhysicalCircle(camera, center, radius)
    nominal = (center, radius)
    center, radius = pitch.circle(nominal)
    return PhysicalCircle(camera, center, radius, angle_bounds=pitch.arc_angles(nominal))


def equal_frame(rows, label, source):
    groups = defaultdict(list)
    for r in rows:
        if r["label"] == label and r["group"] == source:
            groups[r["frame"]].append(r["error_px"])
    return float(np.mean([np.mean(v) for v in groups.values()])) if groups else None


def score(folder, cache, lines, arc_records, reviewed):
    model = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    pitch = ResultPitch.read(model)
    cameras = {int(r["frame_id"]): r for r in np.load(folder / "refined_frames.npy", allow_pickle=True)}
    kw = cache["estimate_kwargs"]
    ids = cache["frame_ids"]
    if set(cameras) != set(ids):
        raise ValueError("All 52 observed frame IDs must be present.")
    geometry = {name: pitch.segment(m["3d_line"]) for marks in kw["paired_lines_lst"] for name, m in marks.items()
                if m.get("3d_circle") is None and "circle" not in name and m.get("3d_line") is not None}
    curves, rows = {}, []
    for r in lines:
        fid, label = int(r["frame_id"]), r["label"]
        if label not in geometry or r["group"] == "fit":
            continue
        key = (fid, label)
        if key not in curves:
            curves[key] = ProjectedSegment(cameras[fid], geometry[label])
        xy = [float(r["x"]), float(r["y"])]
        hit = curves[key].nearest(xy)
        rows.append(dict(group=r["group"], frame=fid, label=label, x=xy[0], y=xy[1], proj_x=hit["x"], proj_y=hit["y"],
                         dy_px=hit["y"] - xy[1], error_px=hit["dist_px"]))
    focus = [r for r in rows if r["frame"] == 39934 and r["label"] == "Side line bottom"
             and r["group"] in ("manual", "new_station")]
    assert len(focus) == 4
    circle, penalty_arcs = {}, defaultdict(list)
    circles_by_frame = {fid: {name: m['3d_circle'] for name, m in marks.items() if m.get('3d_circle') is not None}
                        for fid, marks in zip(ids, kw['paired_lines_lst'], strict=True)}
    for record in arc_records:
        fid = int(record["frame_id"])
        label = record.get('label', 'Middle circle')
        if (fid, label) not in curves:
            # This probe used the nominal center circle for all historical fits.
            circles = {} if not pitch.version and label == 'Middle circle' else circles_by_frame[fid]
            curves[fid, label] = circle_curve(cameras[fid], pitch, label, circles, model if pitch.version else None)
        error = abs(curves[fid, label].nearest([float(record['x']), float(record['y'])])[0])
        if label != 'Middle circle':
            penalty_arcs[label].append(error)
            continue
        key = f'{fid:05d}/{record["key"]}'
        circle.setdefault(key, []).append(error)
    three_arcs = [np.mean(v) for v in circle.values() if len(v) > 1]
    assert len(three_arcs) == 3
    gb = kw["gb_matching_dict"]
    glob = []
    for i, fid in enumerate(ids):
        c = cameras[fid]
        xyz = pitch.anchors(gb["pts3d"][i], gb['kpidx'][i] if 'kpidx' in gb else None)
        xy = utils.project(xyz, c["K"], c["w2c"], c["dist_coeffs"])
        glob.extend(np.linalg.norm(xy - gb["pts2d"][i], axis=1))
    sift = entry.loc_reproj_error(kw["loc_matching_dict"], *[[cameras[fid][k] for fid in ids]
                                     for k in ("K", "w2c", "dist_coeffs")], rotation_only=True)
    corner_sets = defaultdict(list)
    for r in reviewed:
        c = cameras[int(r["frame"])]
        xyz = pitch.corner([float(r["world_x"]), float(r["world_y"]), 0.])
        xy = utils.project(xyz, c["K"], c["w2c"], c["dist_coeffs"])[0]
        corner_sets[r["marking"]].append(np.linalg.norm(xy - [float(r["paint_x"]), float(r["paint_y"])]))
    fam, tag, condition = folder.relative_to(DEST).parts[:3]
    row = dict(family=fam, tag=tag, condition=condition, width_m=pitch.width_m, target3=float(np.mean(
        [r["error_px"] for r in focus if r["group"] == "manual"])), target_fresh=next(
            r["error_px"] for r in focus if r["group"] == "new_station"),
        target3_dy=float(np.mean([r["dy_px"] for r in focus if r["group"] == "manual"])),
        circle_three=float(np.mean(three_arcs)), circle_39934=float(np.mean(circle["39934/A1"])),
        circle_151438=float(np.mean(circle["151438/A1"])), circle_08442=float(np.mean(circle["08442/A1"])),
        global_823=float(np.mean(glob)), sift=float(sift))
    for side, label in [("left", "Big rect. left bottom"), ("right", "Big rect. right bottom"),
                        ("near", "Side line bottom")]:
        for group in ("strict", "reserve"):
            row[f"{side}_{group}"] = equal_frame(rows, label, group)
        row[f"{side}_paint_n"] = sum(r["label"] == label and r["group"] == "strict" for r in rows)
    for key, vals in corner_sets.items():
        row["corner_" + key] = float(np.mean(vals))
    for label, errors in penalty_arcs.items():
        row['arc_' + label] = float(np.mean(errors))
    row["cost"] = model.get("cost", model.get("objective_cost"))
    write_csv(folder / "paint_errors.csv", rows)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--families", nargs="+", default=["control","width","mount","lens","combined"])
    args = p.parse_args()
    cache = load_cache("full")
    rows = []
    refs = (read_csv(BASE / "comparison/straight_points.csv"), read_csv(BASE / "comparison/circle_points.csv"),
            read_csv(DATA / "joint_refine_result_lower_v3/geometry/corner_readings.csv"))
    for family in args.families:
        for path in sorted((DEST / family).glob("*/*/model.json")):
            if path.parent.name in ("full", "held") and (path.parent / "refined_frames.npy").is_file():
                rows.append(score(path.parent, cache, *refs))
    if not rows:
        raise ValueError("No completed model fits found.")
    write_csv(DEST / "scores.csv", rows)
    (DEST / "scores.json").write_text(json.dumps(rows, indent=2, allow_nan=False, default=json_default), encoding="utf-8")
    print(f"Evaluated {len(rows)} complete 52-frame solutions.")


if __name__ == "__main__":
    main()
