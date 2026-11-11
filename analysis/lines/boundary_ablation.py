"""Compare all full 52-frame camera fits against identical pixels, independently of each fit's cost."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis.circle.compare_circle_objectives import CACHE, load_solution
from analysis.lines.compare_lower_release import circle_scores
from joinestimate.solver.corner_constraints import read_corner_readings
from analysis.lines.run_lower_refit import TARGETS
from analysis.lines.straight_projection_errors import ProjectedSegment
from utils import project


def mean(values):
    return float(np.mean(values))


def full_score(data, base, candidate, out):
    saved = np.load(base / CACHE, allow_pickle=True).item()
    ids = saved["frame_ids"]
    cameras = load_solution(candidate, ids)
    old = load_solution(base, ids)
    readings = read_corner_readings(base / "geometry/corner_readings.csv")
    corners = defaultdict(list)
    for row in readings:
        c = cameras[row["frame"]]
        proj = project(row["target"][None, :], c["K"], c["w2c"], c["dist_coeffs"])[0]
        corners[row["marking"]].append(np.linalg.norm(proj - row["paint"]))
    args = saved["estimate_kwargs"]
    geometry = {k: m["3d_line"] for frame in args["paired_lines_lst"] for k, m in frame.items() if k in TARGETS}
    with (base/"comparison/fixed_paint.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["label"] in TARGETS]
    line = defaultdict(list)
    for row in rows:
        f = int(row["frame_id"])
        hit = ProjectedSegment(cameras[f], geometry[row["label"]]).nearest([float(row["x"]), float(row["y"])])
        line[row["group"]].append(hit["dist_px"])
    globals_ = []
    gb = args["gb_matching_dict"]
    for fid, objects, pixels in zip(ids, gb["pts3d"], gb["pts2d"], strict=True):
        c = cameras[fid]
        globals_.extend(np.linalg.norm(project(objects, c["K"], c["w2c"], c["dist_coeffs"]) - pixels, axis=1))
    arcs = circle_scores(data/"joint_refine_result_circle_normal", old, cameras, out)
    summary = json.loads((candidate/"summary.json").read_text(encoding="utf-8"))
    run = json.loads((candidate/"run_record/run.json").read_text(encoding="utf-8"))
    return dict(corners_37_px=mean([d for group in corners.values() for d in group]),
                corners_by_family={k: mean(v) for k, v in corners.items()},
                lower_31_px=mean(line["strict"]), lower_13_px=mean(line["manual"]),
                global_823_px=mean(globals_), sift_px=summary["loc_rotation_only_reproj_error_after_px"],
                circles_equal_arc_px=arcs["equal_arc_new_px"],
                tripod=summary["tripod_params"], solve_seconds=run["solve_seconds"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("D:/work_data/virtualAds_data"))
    args = p.parse_args()
    base = args.data / "joint_refine_result_lower_v3"
    dest = args.data / "joint_refine_result_corners_v4"
    metrics = {}
    for mode in ("baseline", "corners", "soft", "corners_soft", "fixed", "corners_fixed", "corners_x2"):
        group = dest / "experiments" / mode
        out = group / "common_pixels"
        out.mkdir(parents=True, exist_ok=True)
        metrics[mode] = full_score(args.data, base, base if mode == "baseline" else group, out)
    (dest / "experiments/full_scores.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
