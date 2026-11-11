"""Profile physical pitch width with all 52 cameras, changing only the touchline geometry."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from analysis.geometry.geometry_probe_common import BASE, DATA, DEST, load_cache, solve_cache
import numpy as np
from analysis.lines.straight_projection_errors import ProjectedSegment
from utils import unproject


BOUNDARY_GLOBAL_IDS = {0, 1, 2, 27, 28, 29}
BOUNDARY_LINES = {"Side line top", "Side line bottom", "Side line left", "Side line right", "Middle line"}


def resized_world(world, mask, width):
    points = np.array(world, copy=True)
    if not np.isfinite(width) or width <= 40.32:
        raise ValueError("Pitch width must enclose the fixed penalty areas.")
    if not np.array_equal(mask, np.isclose(abs(points[:, 1]), 34., atol=1e-8, rtol=0)):
        raise ValueError("Observed boundary coordinates disagree with their keypoint or line labels.")
    points[mask, 1] = np.copysign(width / 2, points[mask, 1])
    return points


def apply_width(cache, width):
    kw = cache["estimate_kwargs"]
    if not all(kw[k] for k in ("update_camera_params", "update_tripod_params", "update_distort_params")):
        raise ValueError("The width profile requires a free camera, shared tripod and lens.")
    gb = kw["gb_matching_dict"]
    points = []
    globals_by_id = Counter()
    for ids, world in zip(gb["kpidx"], gb["pts3d"], strict=True):
        ids = np.asarray(ids).ravel()
        mask = np.isin(ids, sorted(BOUNDARY_GLOBAL_IDS))
        globals_by_id.update(map(int, ids[mask]))
        points.append(resized_world(world, mask, width))
    kw["gb_matching_dict"] = dict(gb, pts3d=points)
    frames = []
    lines_by_label = Counter()
    for marks in kw["paired_lines_lst"]:
        resized = {}
        for label, item in marks.items():
            line = np.asarray(item["3d_line"])
            mask = np.full(len(line), label in BOUNDARY_LINES)
            moved = resized_world(line, mask, width)
            if mask.any():
                lines_by_label[label] += 1
                resized[label] = dict(item, **{"3d_line": moved})
            else:
                resized[label] = item
        frames.append(resized)
    kw["paired_lines_lst"] = frames
    return dict(boundary_globals_by_id=dict(globals_by_id), boundary_line_instances=dict(lines_by_label))


def fit(width, condition, data, out):
    cache = load_cache(condition, data)
    audit = apply_width(cache, width)
    tag = f"w{width:g}"
    metadata = dict(family="width", tag=tag, condition=condition, width_m=width, length_m=105.,
                    penalty_front_x_m=36., penalty_half_width_m=20.16, circle_radius_m=9.15,
                    geometry_audit=audit, shared_tripod="free", shared_k1="cubic")
    model = solve_cache(cache, out / tag / condition, metadata)
    print(tag, condition, model["cost"], model["solve_seconds"], flush=True)


def boundary_sites(cache, data):
    """Native paint centres, cached coherent lines, and global labels carry different evidence."""
    rows = []
    kw = cache["estimate_kwargs"]
    for fid, xy, xyz, ids, marks in zip(cache["frame_ids"], kw["gb_matching_dict"]["pts2d"],
            kw["gb_matching_dict"]["pts3d"], kw["gb_matching_dict"]["kpidx"], kw["paired_lines_lst"], strict=True):
        for p, w, kid in zip(xy, xyz, np.asarray(ids).ravel(), strict=True):
            if int(kid) in BOUNDARY_GLOBAL_IDS:
                side = "near" if w[1] > 0 else "far"
                rows.append((int(fid), side, "global_anchor", *map(float, p)))
        for label, side in [("Side line top", "far"), ("Side line bottom", "near")]:
            if label in marks:
                rows.extend((int(fid), side, "cached_line", *map(float, p)) for p in marks[label]["2d_pts"])
    with (data / BASE.name / "comparison/straight_points.csv").open(encoding="utf-8-sig", newline="") as fp:
        for row in csv.DictReader(fp):
            if row["label"] == "Side line bottom" and row["group"] in ("strict", "reserve", "manual", "new_station"):
                rows.append((int(row["frame_id"]), "near", "native_paint", float(row["x"]), float(row["y"])))
    with (data / BASE.name / "run_record/corner_readings.csv").open(encoding="utf-8-sig", newline="") as fp:
        for row in csv.DictReader(fp):
            if row["marking"] in ("outer_near", "outer_far"):
                rows.append((int(row["frame"]), row["marking"].split("_")[1], "reviewed_corner",
                             float(row["paint_x"]), float(row["paint_y"])))
    return list(dict.fromkeys(rows))


def remove_all_boundaries(cache, sites):
    """Remove geometry for both touchlines and all nearby image constraints in every frame."""
    kw = cache["estimate_kwargs"]
    frame_pixels = defaultdict(list)
    for fid, side, source, x, y in sites:
        frame_pixels[fid].append((x, y))
    def keep_far(points, fid):
        xy = np.asarray(frame_pixels[fid]).reshape(-1, 2)
        return np.all(np.linalg.norm(np.asarray(points)[:, None, :] - xy[None, :, :], axis=2) > 40, axis=1)
    audit = Counter()
    ids = cache["frame_ids"]
    gb = kw["gb_matching_dict"]
    globals_new = {k: [] for k in gb}
    lines_new = []
    for i, (fid, frame) in enumerate(zip(ids, kw["paired_lines_lst"], strict=True)):
        keep = keep_far(gb["pts2d"][i], fid) & ~np.isin(np.asarray(gb["kpidx"][i]).ravel(), sorted(BOUNDARY_GLOBAL_IDS))
        audit["excluded_global"] += int((~keep).sum())
        for k in gb:
            globals_new[k].append(np.asarray(gb[k][i])[keep])
        subset = {}
        for label, item in frame.items():
            keep = keep_far(item["2d_pts"], fid)
            if label in ("Side line top", "Side line bottom"):
                keep[:] = False
            audit["excluded_lines"] += int((~keep).sum())
            if keep.any():
                resized = dict(item)
                for k in ("2d_pts", "independent_span_px", "paint_sigma_px", "paint_contrast"):
                    if k in item:
                        resized[k] = np.asarray(item[k])[keep]
                subset[label] = resized
        lines_new.append(subset)
    pairs_new = {}
    for (i, j), (p, q) in kw["loc_matching_dict"].items():
        keep = keep_far(p, ids[i]) & keep_far(q, ids[j])
        audit["excluded_sift_matches"] += int((~keep).sum())
        if keep.any():
            pairs_new[i, j] = p[keep], q[keep]
    kw.update(gb_matching_dict=globals_new, loc_matching_dict=pairs_new, paired_lines_lst=lines_new)
    cache["heldout_audit"] = dict(condition="all_boundaries_held", locality_radius_px=40, **audit)
    return cache


def boundary_free(data, out, fixed=False):
    cache = load_cache("full", data)
    sites = boundary_sites(cache, data)
    remove_all_boundaries(cache, sites)
    tag = "interior_checkpoint" if fixed else "interior_fit"
    target = out / tag
    kw = cache["estimate_kwargs"]
    prefix = kw["camera_params_init"].size
    fixed_columns = range(prefix, prefix + kw["tripod_params_init"].size) if fixed else ()
    solve_cache(cache, target, dict(family="width_interpretation", tag=tag,
                condition="all_boundaries_held", width_m=68., shared_tripod="fixed" if fixed else "free", shared_k1="cubic",
                remark="All global and line touchline evidence is withheld. Remaining world geometry is width-independent."),
                fixed_columns=fixed_columns)
    frames = np.load(target / "refined_frames.npy", allow_pickle=True)
    cameras = {c["frame_id"]: c for c in frames}
    # Group by the original V4 pan so changing a trial cannot reassign views.
    published = np.load(data / BASE.name / "refined_frames.npy", allow_pickle=True)
    pans = {c["frame_id"]: float(np.rad2deg(c["camera_params"][1])) for c in published}
    rows = []
    for fid, side, source, x, y in sites:
        camera = cameras[fid]
        pan = pans[fid]
        group = "pan_lt_minus10" if pan < -10 else "pan_gt_plus10" if pan > 10 else "pan_within_10"
        world, valid = unproject(np.array([[x, y]]), camera["K"], camera["w2c"], camera["dist_coeffs"], grounding=True)
        if not valid[0]:
            raise ValueError(f"Boundary pixel in frame {fid} has no forward ground intersection.")
        rows.append(dict(frame_id=fid, pan_deg=pan, view_group=group, side=side, source=source,
                         x=x, y=y, ground_x_m=float(world[0, 0]), ground_y_m=float(world[0, 1])))
    with (target / "world_readings.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = {}
    for side, source in sorted({(r["side"], r["source"]) for r in rows}):
        for view in ("all", "pan_lt_minus10", "pan_within_10", "pan_gt_plus10"):
            for selection in ("all_frames", "exclude_block39"):
                subset = [r for r in rows if r["side"] == side and r["source"] == source
                          and (view == "all" or r["view_group"] == view)
                          and (selection == "all_frames" or r["frame_id"] // 1000 != 39)]
                if not subset:
                    continue
                medians = {fid:float(np.median([r["ground_y_m"] for r in subset if r["frame_id"] == fid]))
                           for fid in sorted({r["frame_id"] for r in subset})}
                yy = list(medians.values())
                groups[f"{side}/{source}/{view}/{selection}"] = dict(frames=len(yy), readings=len(subset),
                        median_ground_y_m=float(np.median(yy)), range_m=[min(yy), max(yy)],
                        interquartile_m=np.percentile(yy, [25, 75]).tolist(), by_frame_m=medians)
    (target / "width_readings.json").write_text(json.dumps(groups, indent=2, allow_nan=False), encoding="utf-8")


def profile(out, fixed=False):
    """Project each candidate width with identical cameras trained only on interior evidence."""
    folder = out / ("interior_checkpoint" if fixed else "interior_fit")
    with (folder / "world_readings.csv").open(encoding="utf-8-sig", newline="") as fp:
        readings = list(csv.DictReader(fp))
    cameras = {c["frame_id"]:c for c in np.load(folder / "refined_frames.npy", allow_pickle=True)}
    widths = sorted({float(json.loads(p.read_text(encoding="utf-8"))["width_m"])
                     for p in out.glob("w*/full/model.json")})
    result = []
    for width in widths:
        by_group = defaultdict(lambda: defaultdict(list))
        segments = {}
        for r in readings:
            fid, side = int(r["frame_id"]), r["side"]
            if fid // 1000 == 39:
                continue
            y = (.5 if side == "near" else -.5) * width
            if (fid, side) not in segments:
                segments[fid, side] = ProjectedSegment(cameras[fid], [[-52.5, y, 0.], [52.5, y, 0.]])
            error = segments[fid, side].nearest([float(r["x"]), float(r["y"])])["dist_px"]
            for view in ("all", r["view_group"]):
                by_group[side, r["source"], view][fid].append(error)
        for (side, source, view), groups in by_group.items():
            blocks = defaultdict(list)
            for fid, errs in groups.items():
                blocks[fid // 1000].append(np.mean(errs))
            result.append(dict(width_m=width, source=source, side=side, view_group=view,
                         frames=len(groups), time_blocks=len(blocks),
                         equal_frame_mae_px=float(np.mean([np.mean(errs) for errs in groups.values()])),
                         equal_block_mae_px=float(np.mean([np.mean(v) for v in blocks.values()]))))
    with (folder / "independent_width_profile.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, default=DEST / "width")
    p.add_argument("--widths", nargs="+", type=float, default=[64, 65, 65.5, 66, 67, 68, 69, 70])
    p.add_argument("--condition", choices=("full", "held", "interior", "interior_checkpoint",
                                           "profile", "profile_checkpoint"), required=True)
    args = p.parse_args()
    if args.condition in ("profile", "profile_checkpoint"):
        profile(args.out, args.condition == "profile_checkpoint")
        return
    if args.condition in ("interior", "interior_checkpoint"):
        boundary_free(args.data, args.out, args.condition == "interior_checkpoint")
        return
    for width in args.widths:
        fit(width, args.condition, args.data, args.out)


if __name__ == "__main__":
    main()
