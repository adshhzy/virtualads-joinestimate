"""Hold out both penalty-area near edges in four time blocks while preserving the 39934 holdout."""
import argparse
from collections import Counter, defaultdict
import json
from unittest.mock import patch

import analysis.geometry.geometry_probe_common as common
from analysis.geometry.geometry_probe_common import BASE, DATA, DEST, json_default, load_cache, solve_cache
from analysis.geometry.mount_probe import pin
from analysis.geometry.pitch_width_probe import apply_width
from analysis.geometry.score_geometry_probe import read_csv, score, write_csv
import numpy as np

BLOCKS = {8, 12, 52, 152}
VALIDATION_IDS = {12124: "left", 52104: "left", 8773: "right", 152657: "right"}
LABELS = {f"Big rect. {side} bottom" for side in ("left", "right")}
OUT = DEST / "box_validation"
TAGS = ("nominal", "w65.5", "checkpoint", "cubic_k2")


def filter_boxes(cache, lines):
    kw = cache["estimate_kwargs"]
    ids = cache["frame_ids"]
    sites = defaultdict(list)
    rows = []
    for row in lines:
        fid = int(row["frame_id"])
        if fid not in VALIDATION_IDS or row["label"] != f"Big rect. {VALIDATION_IDS[fid]} bottom":
            continue
        if row["group"] in ("manual", "reserve", "strict"):
            xy = [float(row[k]) for k in ("x", "y")]
            rows.append(dict(frame=fid, source=row["group"], side=VALIDATION_IDS[fid], x=xy[0], y=xy[1]))
            sites[fid].append(xy)
    assert Counter(r["source"] for r in rows) == {"manual": 4, "strict": 7, "reserve": 4}
    def clear(i, points):
        if ids[i] not in sites:
            return np.ones(len(points), bool)
        delta = np.asarray(points)[:, None] - np.asarray(sites[ids[i]])[None]
        return (np.linalg.norm(delta, axis=2) > 40.).all(axis=1)
    gb = kw["gb_matching_dict"]
    selected = {key: [] for key in gb}
    new_lines = []
    counts = Counter()
    for i, fid in enumerate(ids):
        block = fid // 1000 in BLOCKS
        xyz = gb["pts3d"][i]
        edge = (np.isclose(xyz[:, 1], 20.16, rtol=0, atol=1.e-6) & (abs(xyz[:, 0]) >= 36. - 1.e-6)) if block else np.zeros(len(xyz), bool)
        keep = clear(i, gb["pts2d"][i]) & ~edge
        counts["global_edge"] += edge.sum()
        counts["global_locality_only"] += ((~keep) & ~edge).sum()
        for k in gb:
            selected[k].append(np.asarray(gb[k][i])[keep])
        frame = {}
        for label, item in kw["paired_lines_lst"][i].items():
            keep = clear(i, item["2d_pts"])
            if block and label in LABELS:
                counts["edge_samples"] += len(keep)
                continue
            counts["other_marking_samples"] += (~keep).sum()
            if keep.any():
                m = dict(item)
                for k in ("2d_pts", "independent_span_px", "paint_sigma_px", "paint_contrast"):
                    if k in m:
                        m[k] = np.asarray(m[k])[keep]
                frame[label] = m
        new_lines.append(frame)
    loc = {}
    for (i, j), (a, b) in kw["loc_matching_dict"].items():
        keep = clear(i, a) & clear(j, b)
        counts["sift_matches"] += (~keep).sum()
        if keep.any():
            loc[i, j] = a[keep], b[keep]
    kw.update(gb_matching_dict=selected, paired_lines_lst=new_lines, loc_matching_dict=loc)
    for i, fid in enumerate(ids):
        assert clear(i, selected["pts2d"][i]).all()
        if fid // 1000 in BLOCKS:
            assert LABELS.isdisjoint(new_lines[i])
            xyz = selected["pts3d"][i]
            assert not np.any(np.isclose(xyz[:, 1], 20.16, rtol=0, atol=1.e-6) & (abs(xyz[:, 0]) >= 36.-1.e-6))
        assert all(clear(i, m["2d_pts"]).all() for m in new_lines[i].values())
    assert all(clear(i, a).all() and clear(j, b).all() for (i, j), (a, b) in loc.items())
    audit = dict(blocks=sorted(BLOCKS), frames_in_blocks=[int(f) for f in ids if f // 1000 in BLOCKS],
                 extra_excluded=counts, radius_px=40., sites=rows)
    cache["heldout_audit"]["box_holdout"] = audit


def run(tag):
    refs = (read_csv(BASE / "comparison/straight_points.csv"), read_csv(BASE / "comparison/circle_points.csv"),
            read_csv(DATA / "joint_refine_result_lower_v3/geometry/corner_readings.csv"))
    cache = load_cache("held")
    filter_boxes(cache, refs[0])
    width = 65.5 if tag == "w65.5" else 68.
    out = OUT / tag / "held"
    report = dict(family="box_validation", tag=tag, condition="held", width_m=width)
    if tag == "cubic_k2":
        from analysis.geometry.lens_probe import fit
        with patch.object(common, "load_cache", return_value=cache):
            fit(DATA, out, tag, "held")
    else:
        if tag == "w65.5":
            report["geometry_audit"] = apply_width(cache, width)
        n = cache["estimate_kwargs"]["camera_params_init"].size
        fixed = list(range(n, n+4)) if tag == "checkpoint" else []
        solve_cache(cache, out, report, fixed_columns=fixed)
    row = score(out, load_cache("full"), *refs)
    paint = [r for r in read_csv(out / "paint_errors.csv")
             if int(r["frame"]) in VALIDATION_IDS and r["label"] == f'Big rect. {VALIDATION_IDS[int(r["frame"])]} bottom'
             and r["group"] in ("manual", "reserve", "strict")]
    assert len(paint) == 15
    write_csv(out / "held_box_paint.csv", paint)
    mid = [r for r in paint if r["group"] in ("manual", "reserve")]
    by_frame = {fid: float(np.mean([float(r["error_px"]) for r in mid if int(r["frame"]) == fid]))
                for fid in VALIDATION_IDS}
    assert all(sum(int(r["frame"]) == fid for r in mid) == 2 for fid in by_frame)
    report = dict(model=tag, calibration=report, primary_count=len(mid), supplemental_strict_count=len(paint)-len(mid),
                  frame_means_px=by_frame, equal_frame_side_means_px={
                      side: float(np.mean([v for fid, v in by_frame.items() if VALIDATION_IDS[fid] == side]))
                      for side in ("left", "right")},
                  target3_px=row["target3"], target_fresh_px=row["target_fresh"], circle_three_px=row["circle_three"],
                  circle_39934_px=row["circle_39934"], global_823_px=row["global_823"], sift_px=row["sift"],
                  cost=row["cost"], holdout=cache["heldout_audit"])
    (out / "score.json").write_text(json.dumps(report, indent=2, allow_nan=False, default=json_default),encoding="utf-8")
    print(tag, by_frame, report["equal_frame_side_means_px"], row["target3"], row["circle_three"], flush=True)


def summarize():
    rows = []
    for tag in TAGS:
        d = json.loads((OUT / tag / "held/score.json").read_text(encoding="utf-8"))
        line = dict(tag=tag, primary_sites=d["primary_count"], supplemental_strict=d["supplemental_strict_count"])
        line.update({f"frame_{fid}_px": value for fid, value in d["frame_means_px"].items()})
        line.update({f"{side}_mean_px": value for side, value in d["equal_frame_side_means_px"].items()})
        line.update({key:d[key] for key in ("target3_px", "target_fresh_px", "circle_three_px",
                                            "circle_39934_px", "global_823_px", "sift_px", "cost")})
        rows.append(line)
    write_csv(OUT / "summary.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tags", nargs="+", choices=TAGS, default=TAGS)
    parser.add_argument("--core", type=int, choices=(26, 27), default=26)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    pin(args.core)
    if args.summarize:
        summarize()
    else:
        for tag in args.tags:
            run(tag)
