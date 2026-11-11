"""Replay frozen near-touchline paint readings and conditionally substitute 68/65.5 m cameras."""
import argparse
import hashlib
import json
from pathlib import Path

from analysis.geometry.geometry_probe_common import BASE, DATA, DEST, json_default
import cv2
import numpy as np

from analysis.circle.holdout_circle_arcs import image_reading
from analysis.lines.lower_line_transects import SITES, read_stripe
from analysis.geometry.score_geometry_probe import read_csv, resize
import utils
from analysis.lines.straight_paint_review import fitted_normal
from analysis.lines.straight_projection_errors import ProjectedSegment, write_csv


OTHER_FRAMES = (13788, 52006, 52038, 52055, 52104, 151406, 151438, 151449)
LABEL = "Side line bottom"
FOCUS = 39934
OUT = DEST / "width_comparison_52/eight_frames"


def native_readings(data):
    """Use the same RGB, scan operators, original seeds, and masks as the frozen studies."""
    v4 = data / BASE.name
    legacy = data / "joint_refine_result_circle_normal"
    old = np.load(legacy / "analysis/solver_benchmark/problem.npy", allow_pickle=True).item()
    legacy_marks = dict(zip(old["frame_ids"], old["estimate_kwargs"]["paired_lines_lst"], strict=True))
    old_scans = {(int(r["frame_id"]), float(r["paint_x"]), float(r["paint_y"])): r for r in
                 read_csv(legacy / "straight_line_review/paint_readings.csv") if r["label"] == LABEL
                 and r["paint_status"] == "supported"}
    target_spatial = next(r for r in json.loads((v4 / "comparison/new_stations.json").read_text())
                          if r["fid"] == FOCUS)
    boxes = {}
    for path in (data / "warmup_frames_dir").glob("*.npy"):
        observation = np.load(path, allow_pickle=True).item()
        boxes[int(observation["index"])] = np.asarray(observation["bboxes"]).reshape(-1, 4)
    images, hashes, sites = {}, {}, []
    for r in read_csv(v4 / "comparison/straight_points.csv"):
        fid, group = int(r["frame_id"]), r["group"]
        if r["label"] != LABEL or not (group == "strict" and fid in OTHER_FRAMES or
                                       group in ("manual", "new_station") and fid == FOCUS):
            continue
        if fid not in images:
            path = data / "warmup_frames" / f"{fid:05d}.png"
            images[fid] = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            hashes[fid] = hashlib.sha256(path.read_bytes()).hexdigest()
        xy = np.array([float(r["x"]), float(r["y"])])
        site = dict(frame_id=fid, group=group, x=xy[0], y=xy[1], image_sha256=hashes[fid],
                    legacy_seed_to_paint_px=None)
        if group == "strict":
            record = old_scans[(fid, *xy)]
            k = int(record["sample_index"])
            samples = np.asarray(legacy_marks[fid][LABEL]["2d_pts"], dtype=np.float64)
            normal = fitted_normal(samples, k)
            evidence = image_reading(images[fid], samples[k], normal, boxes[fid])
            if evidence is None:
                raise ValueError(f"Frozen RGB scan no longer supported: {fid}, {k}")
            offset = (evidence["gradient_offset"] + evidence["halfheight_offset"]) / 2
            observed = samples[k] + normal * offset
            site["legacy_seed_to_paint_px"] = abs(offset)
            spread, gap, width = (evidence[key] for key in ("scan_spread_px", "method_difference_px", "width_px"))
        else:
            x = int(xy[0])
            if group == "manual":
                seed = dict(SITES[fid, LABEL])[x]
            else:
                assert x == target_spatial["x"] and hashes[fid] == target_spatial["source_sha256"]
                seed = target_spatial["seed"]
            scans = np.asarray([read_stripe(images[fid], x + d, seed) for d in (-3, -1, 0, 1, 3)])
            observed = np.array([x, np.median(scans[:, 0])])
            spread = np.ptp(scans[:, 0])
            gap = abs(observed[1] - np.median(scans[:, 1]))
            width = np.median(scans[:, 2])
        np.testing.assert_allclose(observed, xy, atol=1e-6, rtol=0)
        assert spread <= 2 and gap <= 1
        site.update(scan_spread_px=spread, scan_method_gap_px=gap, stripe_width_px=width)
        sites.append(site)
    assert sum(r["group"] == "strict" for r in sites) == 15 and len(sites) == 19
    assert set(r["frame_id"] for r in sites if r["group"] == "strict") == set(OTHER_FRAMES)
    return sorted(sites, key=lambda r: (r["frame_id"], r["x"]))


def load_model(folder):
    cams = {int(c["frame_id"]): c for c in np.load(folder / "refined_frames.npy", allow_pickle=True)}
    model = json.loads((folder / "model.json").read_text())
    frozen = {(int(r["frame"]), r["group"], float(r["x"]), float(r["y"])): r
              for r in read_csv(folder / "paint_errors.csv") if r["label"] == LABEL}
    return cams, np.array(model["tripod_params"]), np.array(model["distort_params"]), frozen, model


def read_hit(curve, xy):
    """Downward-positive nearest distance plus height at the same native image column."""
    hit = curve.nearest(xy)
    assert not hit["endpoint"] and hit["in_image"]
    roots = (curve.u - xy[0]).roots()
    station = roots.real[(abs(roots.imag) < 1e-8) & (roots.real > 0) & (roots.real < 1)]
    if len(station) != 1:
        raise ValueError("A paint column must intersect the finite projected curve exactly once.")
    dy = hit["y"] - xy[1]
    np.testing.assert_allclose(curve.reference_distance(xy), hit["dist_px"], atol=1e-6, rtol=0)
    return dict(dy=dy, dx=hit["x"] - xy[0], distance=hit["dist_px"],
                signed=np.copysign(hit["dist_px"], dy), column_dy=float(curve.v(station[0]) - xy[1]))


def curve_steps(old, new, fid, world, resolution):
    cams0, tripod0, poly0 = old[:3]
    cams1, tripod1, poly1 = new[:3]
    a, b = cams0[fid], cams1[fid]
    ca, cb = a["camera_params"], b["camera_params"]
    def parsed(camera_params, tripod, poly):
        return dict(zip(("K", "w2c", "dist_coeffs"),
                        utils.parse_params(resolution, camera_params, tripod, poly), strict=True))
    for cam, cpars, trip, pol in [(a, ca, tripod0, poly0), (b, cb, tripod1, poly1)]:
        for key, actual in parsed(cpars, trip, pol).items():
            np.testing.assert_allclose(actual, cam[key], rtol=1e-12, atol=1e-12)
    # A specified substitution path, not a re-optimization or causal attribution.
    narrow = resize(world, 65.5)
    return {key: ProjectedSegment(cam, line) for key, cam, line in [
        ("base", a, world), ("geometry", a, narrow), ("tripod", parsed(ca, tripod1, poly0), narrow),
        ("angles", parsed(np.r_[ca[0], cb[1:]], tripod1, poly0), narrow),
        ("zoom", parsed(cb, tripod1, poly0), narrow), ("final", b, narrow), ("camera_first", b, world)]}


def measure_condition(diagnosis, condition, sites, cache):
    old = load_model(diagnosis / "control/nominal" / condition)
    new = load_model(diagnosis / "width/w65.5" / condition)
    ids, kw = cache["frame_ids"], cache["estimate_kwargs"]
    curves, camera_meta, rows = {}, {}, []
    for site in sites:
        fid = site["frame_id"]
        i = ids.index(fid)
        mark = kw["paired_lines_lst"][i][LABEL]
        xy = np.array([site["x"], site["y"]])
        if fid not in curves:
            curves[fid] = curve_steps(old, new, fid, mark["3d_line"], kw["resolution"])
            a, b = (model[0][fid] for model in (old, new))
            camera_meta[fid] = dict(f68_px=a["K"][0, 0], f655_px=b["K"][0, 0],
                pan68_deg=np.rad2deg(a["camera_params"][1]), pan655_deg=np.rad2deg(b["camera_params"][1]),
                tilt68_deg=np.rad2deg(a["camera_params"][2]), tilt655_deg=np.rad2deg(b["camera_params"][2]))
            # The holdout removed this line in 39934 only among the nine frames inspected here.
            retained = not (condition == "held" and fid == FOCUS)
            camera_meta[fid]["trained_near_line_n"] = len(mark["2d_pts"]) if retained else 0
            for suffix, width, cam in (("68", 68, a), ("655", 65.5, b)):
                near_cost = None
                if retained:
                    line = resize(mark["3d_line"], width)
                    grounded, valid = utils.unproject(mark["2d_pts"], cam["K"], cam["w2c"],
                                                       cam["dist_coeffs"], grounding=True)
                    assert valid.all()
                    residual = utils.batch_point_line_distance_3d(*line, grounded).ravel()
                    residual *= 8 * kw["line_points_total_weights"]
                    near_cost = float(0.5 * np.sum(residual**2))
                camera_meta[fid][f"trained_near_cost{suffix}"] = near_cost
        hits = {key: read_hit(curve, xy) for key, curve in curves[fid].items()}
        for model, key in ((old, "base"), (new, "final")):
            ref = model[3][fid, site["group"], *xy]
            np.testing.assert_allclose([hits[key]["dy"], hits[key]["distance"]],
                                       [float(ref["dy_px"]), float(ref["error_px"])], atol=1e-7, rtol=0)
        samples = np.asarray(mark["2d_pts"])
        order = samples[np.argsort(samples[:, 0])]
        bracket = np.searchsorted(order[:, 0], xy[0])
        assert 0 < bracket < len(order)
        row = dict(condition=condition, **site,
            v4_sample_y_minus_paint_px=np.interp(xy[0], order[:, 0], order[:, 1]) - xy[1],
            v4_sample_bracket_width_px=order[bracket, 0] - order[bracket - 1, 0],
            v4_nearest_sample_px=np.min(np.linalg.norm(samples - xy, axis=1)))
        for key, suffix in (("base", "68"), ("final", "655")):
            h = hits[key]
            row.update({f"{field}{suffix}_px": v for field, v in h.items()})
        def shift(start, end):
            return hits[end]["dy"] - hits[start]["dy"]
        row.update(abs_error_change_px=hits["final"]["distance"] - hits["base"]["distance"],
                   crosses_paint=bool(row["signed68_px"] * row["signed655_px"] < 0),
                   total_shift_y_px=shift("base", "final"), geometry_only_shift_y_px=shift("base", "geometry"),
                   refit_shift_y_px=shift("geometry", "final"), tripod_step_y_px=shift("geometry", "tripod"),
                   pan_tilt_step_y_px=shift("tripod", "angles"), zoom_step_y_px=shift("angles", "zoom"),
                   lens_curve_step_y_px=shift("zoom", "final"),
                   camera_first_shift_y_px=shift("base", "camera_first"),
                   geometry_last_shift_y_px=shift("camera_first", "final"))
        row["order_interaction_y_px"] = row["geometry_last_shift_y_px"] - row["geometry_only_shift_y_px"]
        np.testing.assert_allclose(row["total_shift_y_px"],
                                   row["geometry_only_shift_y_px"] + row["refit_shift_y_px"], atol=1e-9)
        rows.append(row)
    def aggregate(group):
        avg = lambda k: float(np.mean([r[k] for r in group]))
        fid = group[0]["frame_id"]
        return dict(condition=condition, frame_id=fid, group=group[0]["group"], n=len(group),
            mae68_px=avg("distance68_px"), mae655_px=avg("distance655_px"), abs_error_change_px=avg("abs_error_change_px"),
            mean_dy68_px=avg("dy68_px"), mean_dy655_px=avg("dy655_px"),
            sites_improved=sum(r["abs_error_change_px"] < 0 for r in group),
            sites_worse=sum(r["abs_error_change_px"] > 0 for r in group),
            sites_crossed=sum(r["crosses_paint"] for r in group),
            **{k: avg(k) for k in ("total_shift_y_px", "geometry_only_shift_y_px", "refit_shift_y_px",
                                    "tripod_step_y_px", "pan_tilt_step_y_px", "zoom_step_y_px", "lens_curve_step_y_px",
                                    "camera_first_shift_y_px", "geometry_last_shift_y_px", "order_interaction_y_px")},
            **camera_meta[fid])
    frames = [aggregate([r for r in rows if r["frame_id"] == fid]) for fid in OTHER_FRAMES]
    target = {key: aggregate([r for r in rows if r["group"] == name])
              for key, name in (("target_manual", "manual"), ("target_spatial", "new_station"))}
    strict = [r for r in rows if r["group"] == "strict"]
    blocks = sorted({r["frame_id"] // 1000 for r in frames})
    def grouped_mean(key):
        return {block: float(np.mean([r[key] for r in frames if r["frame_id"] // 1000 == block])) for block in blocks}
    summary = dict(frames=frames, **target, worse_frames=sum(r["abs_error_change_px"] > 0 for r in frames),
        improved_frames=sum(r["abs_error_change_px"] < 0 for r in frames),
        worse_sites=sum(r["abs_error_change_px"] > 0 for r in strict),
        improved_sites=sum(r["abs_error_change_px"] < 0 for r in strict),
        crossed_sites=sum(r["crosses_paint"] for r in strict),
        eight_equal_frame_mae=[float(np.mean([r[k] for r in frames])) for k in ("mae68_px", "mae655_px")],
        equal_block_mae=[float(np.mean(list(grouped_mean(k).values()))) for k in ("mae68_px", "mae655_px")],
        blocks={str(block): [grouped_mean(k)[block] for k in ("mae68_px", "mae655_px")] for block in blocks},
        per_site_mae=[float(np.mean([r[k] for r in strict])) for k in ("distance68_px", "distance655_px")],
        tripod68=old[1], tripod655=new[1], costs68=old[4]["block_costs"], costs655=new[4]["block_costs"],
        heldout_audit=old[4]["heldout_audit"])
    return rows, frames + list(target.values()), summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    cv2.setNumThreads(1)
    diagnosis = args.data / DEST.name
    cache = np.load(args.data / BASE.name / "analysis/solver_benchmark/problem.npy", allow_pickle=True).item()
    sites = native_readings(args.data)
    result, frames, all_sites = {}, [], []
    for c in ("full", "held"):
        site_rows, frame_rows, result[c] = measure_condition(diagnosis, c, sites, cache)
        all_sites.extend(site_rows)
        frames.extend(frame_rows)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "per_site.csv", all_sites)
    write_csv(args.out / "per_frame.csv", frames)
    (args.out / "focus.json").write_text(json.dumps(dict(conditions=result), indent=2, ensure_ascii=False,
        allow_nan=False, default=json_default), encoding="utf-8")


if __name__ == "__main__":
    main()
