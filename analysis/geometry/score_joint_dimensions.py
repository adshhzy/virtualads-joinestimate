"""Score shared pitch dimensions against fixed 105 m on identical observations and native paint."""
import argparse
import copy
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("KMP_AFFINITY", "disabled")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

from analysis.geometry.geometry_probe_common import BASE, CACHE, DATA, json_default
from joint_refine_estimate import build_loc_matching_dict, build_loc_residual_weights
from analysis.geometry.mount_probe import pin
from joinestimate.geometry.pitch_geometry import LEFT_GOAL_IDS, RIGHT_GOAL_IDS
from joinestimate.geometry.pitch_result import ResultPitch
from analysis.geometry.score_geometry_probe import circle_curve, read_csv
from analysis.geometry.spatial_width_validation import BOX_FRAMES, NEAR, digest, frozen_refs, holdout, metrics, score_one
from analysis.lines.straight_projection_errors import ProjectedSegment, write_csv
from utils import project, unproject


DEST = DATA / "joint_refine_result_pitch_dimensions"
PREVIOUS = DATA / "joint_refine_result_spatial_width"
MATCHES = PREVIOUS / "bbox_checked/hybrid/h10.npy"
RESERVE = PREVIOUS / "reserve/frozen_sites.json"
ARC = "Middle circle"
BLOCK52 = (52006, 52038, 52055, 52104)
ARC_FRAMES = (8442, 39934, 151438)
CONDITIONS = ("full", "held")
TAGS = ("fixed105", "joint")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=json_default, allow_nan=False), encoding="utf-8")


def observations():
    """Use the original V4 nominal coordinates and the published bbox-clean h10 endpoint pairs."""
    full = np.load(BASE / CACHE, allow_pickle=True).item()
    records = [r for r in np.load(MATCHES, allow_pickle=True) if r["num_matches"] >= 10]
    positions = {fid: i for i, fid in enumerate(full["frame_ids"])}
    graph = build_loc_matching_dict(records, positions)
    weights = build_loc_residual_weights(records, positions, graph)
    if len(graph) != 245 or sum(map(len, weights.values())) != 15926:
        raise ValueError("Expected the published 245-edge, 15,926-correspondence bbox graph.")
    full["estimate_kwargs"]["loc_matching_dict"] = graph
    full["loc_residual_weights"] = weights
    held = copy.deepcopy(full)
    audit = holdout(held)
    if audit["counts"]["matches_removed"] != 145 or audit["counts"]["global_after"] != 813:
        raise ValueError("Frozen holdout membership changed.")
    held_graph = held["estimate_kwargs"]["loc_matching_dict"]
    excluded = {}
    for edge, (p, q) in graph.items():
        # All four native endpoint coordinates distinguish correspondences on the same directed edge.
        retained = set(map(tuple, np.column_stack(held_graph[edge])))
        pairs = np.column_stack((p, q))
        mask = np.array([tuple(pair) not in retained for pair in pairs])
        if mask.any():
            excluded[edge] = (p[mask], q[mask])
    if sum(len(p) for p, _ in excluded.values()) != 145:
        raise ValueError("Held SIFT subset differs from the excluded native-pixel pairs.")
    return {"full": full, "held": held}, {"bbox_all": graph, "bbox_held_out": excluded}


def frozen_inputs():
    corner = DATA / "joint_refine_result_lower_v3/geometry/corner_readings.csv"
    refs = (*frozen_refs()[:2], read_csv(corner))
    paths = [BASE / CACHE, BASE / "comparison/straight_points.csv", BASE / "comparison/circle_points.csv",
             corner, MATCHES, RESERVE]
    hashes = {str(p): digest(p) for p in paths}
    if hashes[str(RESERVE)] != RESERVE.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("The previously frozen reserve-site file changed.")
    spec = json.loads(RESERVE.read_text(encoding="utf-8"))
    for fid, sha in spec["source_sha256"].items():
        if digest(DATA / "warmup_frames" / f"{int(fid):05d}.png") != sha:
            raise ValueError(f"Frozen source photo {fid} changed.")
    if len(spec["points"]) != 11:
        raise ValueError("Expected the previously frozen eleven reserve readings.")
    return refs, spec["points"], hashes


class Projection:
    def __init__(self, folder, training, full):
        self.model = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        if self.model["match_sha256"] != digest(MATCHES):
            raise ValueError(f"Mismatching fit graph at {folder}.")
        saved = np.load(folder / CACHE, allow_pickle=True).item()
        for expected, actual in zip(training["estimate_kwargs"]["paired_lines_lst"],
                                    saved["estimate_kwargs"]["paired_lines_lst"], strict=True):
            if expected.keys() != actual.keys():
                raise ValueError("Training-label membership changed.")
            for label, mark in expected.items():
                if mark.get("3d_line") is not None:
                    np.testing.assert_array_equal(mark["3d_line"], actual[label]["3d_line"])
                if mark.get("3d_circle") is not None:
                    center, radius = mark["3d_circle"]
                    actual_center, actual_radius = actual[label]["3d_circle"]
                    np.testing.assert_array_equal(center, actual_center)
                    np.testing.assert_equal(radius, actual_radius)
        gb = training["estimate_kwargs"]["gb_matching_dict"]
        with np.load(folder / "refined_result.npz") as result:
            self.pitch = ResultPitch.read(self.model, result)
            if self.pitch.version is None:
                raise ValueError("Physical PnL pitch reconstruction is required.")
            xyz = np.concatenate([self.pitch.anchors(p, ids) for p, ids in zip(gb["pts3d"], gb["kpidx"], strict=True)])
            np.testing.assert_allclose(xyz, result["gb_world_xyz"], rtol=0, atol=1.e-9)
            np.testing.assert_array_equal(np.concatenate(gb["kpidx"]).ravel(), result["gb_kpidx"].ravel())
            np.testing.assert_array_equal(np.repeat(training["frame_ids"], [len(p) for p in gb["pts3d"]]),
                                          result["gb_frame_ids"].ravel())
        self.cams = {r["frame_id"]: r for r in np.load(folder / "refined_frames.npy", allow_pickle=True)}
        self.lines, self.circles = {}, {}
        for fid, marks in zip(full["frame_ids"], full["estimate_kwargs"]["paired_lines_lst"], strict=True):
            self.circles[fid] = {name: m["3d_circle"] for name, m in marks.items() if m.get("3d_circle") is not None}
            for name, m in marks.items():
                if m.get("3d_line") is not None:
                    self.lines[name] = m["3d_line"]
        self.curves = {}

    def curve(self, fid, label):
        key = fid, label
        if key not in self.curves:
            if label == ARC:
                self.curves[key] = circle_curve(self.cams[fid], self.pitch, label, self.circles[fid], self.model)
            else:
                self.curves[key] = ProjectedSegment(self.cams[fid], self.pitch.segment(self.lines[label]))
        return self.curves[key]


def reserve_sites(projector, points, training):
    endpoints = defaultdict(list)
    for (a, b), pair in training["estimate_kwargs"]["loc_matching_dict"].items():
        for i, pts in zip((a, b), pair, strict=True):
            endpoints[training["frame_ids"][i]].append(pts)
    trees = {f: cKDTree(np.vstack(pts)) for f, pts in endpoints.items()}
    rows = []
    for site in points:
        fid, label = site["frame_id"], site["label"]
        xy = np.array([site["x"], site["y"]])
        curve = projector.curve(fid, label)
        if label == ARC:
            signed, x, y, _ = curve.nearest(xy)
            dist = abs(signed)
        else:
            hit = curve.nearest(xy)
            if hit["endpoint"] or not hit["in_image"]:
                raise ValueError("Reserve site projects beyond the visible physical marking.")
            x, y, dist = hit["x"], hit["y"], hit["dist_px"]
            signed = np.copysign(dist, y - xy[1])
        rows.append(dict(frame=fid, label=label, group="frozen_reserve", x=xy[0], y=xy[1], proj_x=x, proj_y=y,
                         error_px=dist, dy_px=y-xy[1], signed_px=signed,
                         nearest_actual_training_sift_px=float(trees[fid].query(xy)[0])))
    return rows


def primary_sites(folder):
    paint = read_csv(folder / "paint.csv")
    near = [r for r in paint if r["label"] == NEAR and (
        (int(r["frame"]) == 39934 and r["group"] in ("manual", "new_station")) or
        (int(r["frame"]) in BLOCK52 and r["group"] == "strict"))]
    arcs = [r for r in read_csv(folder / "arcs.csv") if r["label"] == ARC and r["group"] == "A1"
            and r["eligible"] == "True" and int(r["frame"]) in ARC_FRAMES]
    boxes = [r for r in paint if int(r["frame"]) in BOX_FRAMES and r["group"] in ("manual", "reserve")
             and r["label"] == f'Big rect. {BOX_FRAMES[int(r["frame"])]} bottom']
    groups = {"near": near, "circle": arcs, "boxes": boxes}
    if [len(near), len(arcs), len({r["frame"] for r in boxes})] != [11, 12, 4]:
        raise ValueError("Unexpected frozen near-line, arc or penalty-area sample count.")
    for name, rows in groups.items():
        for row in rows:
            row["frame"] = int(row["frame"])
            for key in ("x", "y", "proj_x", "proj_y", "error_px", "dy_px", "signed_px", "nearest_actual_training_sift_px"):
                row[key] = float(row[key])
        rows.sort(key=lambda r: (r["frame"], r["x"], r["y"]))
    return groups


def goal_side_globals(folder):
    rows = read_csv(folder / "globals.csv")
    result = {}
    for side, ids in (("left", LEFT_GOAL_IDS), ("right", RIGHT_GOAL_IDS)):
        side_rows = [r for r in rows if int(r["key_id"]) in ids]
        for name, group in (("all", side_rows), ("held_out", [r for r in side_rows if r["removed_by_holdout"] == "True"])):
            errors = [float(r["error_px"]) for r in group]
            result[side + "_" + name] = dict(points=len(group), frames=len({r["frame"] for r in group}),
                                             mae_px=float(np.mean(errors)) if group else None,
                                             ids=sorted({int(r["key_id"]) for r in group}))
    return result


def sift_percentiles(mapper, full, graphs):
    """Pool per-correspondence distances before taking the 90th percentile."""
    cameras = []
    for fid in full["frame_ids"]:
        cam = mapper.cams[fid]
        pose = cam["w2c"].copy()
        pose[:3, 3] = 0.
        cameras.append((cam["K"], pose, cam["dist_coeffs"]))
    chunks = defaultdict(list)
    for edge, (p, q) in graphs["bbox_all"].items():
        a, b = edge
        rays_a, _ = unproject(p, *cameras[a], grounding=False)
        rays_b, _ = unproject(q, *cameras[b], grounding=False)
        forward = np.linalg.norm(project(rays_a, *cameras[b]) - q, axis=1)
        reverse = np.linalg.norm(project(rays_b, *cameras[a]) - p, axis=1)
        bidirectional = .5 * (forward + reverse)
        chunks["bbox_all"].append(bidirectional)
        weights = full["loc_residual_weights"][edge]
        for weight in np.unique(weights):
            chunks[f"residual_scale_{weight:g}"].append(bidirectional[weights == weight])
        subset = graphs["bbox_held_out"].get(edge)
        if subset is not None:
            withheld = set(map(tuple, np.column_stack(subset)))
            mask = np.array([tuple(pair) in withheld for pair in np.column_stack((p, q))])
            chunks["bbox_held_out"].append(bidirectional[mask])
    result = {}
    for group, rows in chunks.items():
        values = np.concatenate(rows)
        result[group] = dict(matches=len(values), mean_px=float(values.mean()), p90_px=float(np.percentile(values, 90)))
    return result


def site_clearances(groups, training):
    kw = training["estimate_kwargs"]
    result = {}
    for i, fid in enumerate(training["frame_ids"]):
        rows = [r for group in groups.values() for r in group if r["frame"] == fid]
        if not rows:
            continue
        marks = kw["paired_lines_lst"][i]
        sets = {"paint": [m["2d_pts"] for m in marks.values()], "global": [kw["gb_matching_dict"]["pts2d"][i]],
                "circle": [m["2d_pts"] for name, m in marks.items() if "circle" in name.lower()]}
        for kind, arrays in sets.items():
            pts = np.vstack(arrays) if arrays else []
            tree = cKDTree(pts) if len(pts) else None
            for r in rows:
                r[f"nearest_training_{kind}_px"] = float(tree.query([r["x"], r["y"]])[0]) if tree else None
        for r in rows:
            r["same_mark_in_training"] = r["label"] in marks
    for group, rows in groups.items():
        summary = dict(readings=len(rows), same_mark_in_training=sum(r["same_mark_in_training"] for r in rows))
        for field in ("nearest_actual_training_sift_px", "nearest_training_paint_px", "nearest_training_global_px",
                      "nearest_training_circle_px"):
            v = [r[field] for r in rows if r[field] is not None]
            summary[field] = min(v, default=None)
        result[group] = summary
    return result


def score(tag, condition, folder, out, caches, graphs, refs, reserve, hashes):
    full, training = caches["full"], caches[condition]
    mapper = Projection(folder, training, full)
    expected_mode = "joint" if tag == "joint" else "fixed"
    if (mapper.model.get("length_mode", "fixed") != expected_mode or mapper.model["width_mode"] != "joint"
            or mapper.model["condition"] != condition or mapper.model["near_weight"] != "strong"
            or (tag == "fixed105" and mapper.pitch.length_m != 105.)):
        raise ValueError(f"Unexpected model options or geometry at {folder}.")
    out.mkdir(parents=True, exist_ok=True)
    s = score_one(folder, out, full, caches["held"], refs, graphs, hashes, training)
    groups = primary_sites(out)
    groups["reserve"] = reserve_sites(mapper, reserve, training)
    rr = groups["reserve"]
    s["clearance"] = site_clearances(groups, training)
    pooled = sift_percentiles(mapper, full, graphs)
    for name in graphs:
        np.testing.assert_allclose(s["sift"][name]["mean_px"], pooled[name]["mean_px"], rtol=0, atol=1.e-10)
        s["sift"][name]["p90_px"] = pooled[name]["p90_px"]
    s["sift_by_residual_scale"] = {k: v for k, v in pooled.items() if k.startswith("residual_scale_")}
    s["reserve"] = {name: metrics(rows) for name, rows in {
        "39934": [r for r in rr if r["frame"] == 39934], "52k_equal_frame": [r for r in rr if r["frame"] in BLOCK52],
        "8442_arc": [r for r in rr if r["label"] == ARC], "14414_box": [r for r in rr if r["frame"] == 14414],
        **{str(fid): [r for r in rr if r["frame"] == fid] for fid in BLOCK52}}.items()}
    s["goal_side_globals"] = goal_side_globals(out)
    s["gb_world_xyz_verified"] = True
    write_csv(out / "reserve.csv", rr)
    write_json(out / "score.json", s)
    print(f"{tag}/{condition} L={s['length_m']:.5f}, W={s['width_m']:.5f}, "
          f"39934={s['focus']['target3']['mae_px']:.3f}, SIFT={s['sift']['bbox_all']['mean_px']:.3f}", flush=True)
    return s, groups, mapper


def font(size, bold=False):
    name = "segoeuib.ttf" if bold else "segoeui.ttf"
    path = Path("C:/Windows/Fonts") / name
    return ImageFont.truetype(str(path), size) if path.is_file() else ImageFont.truetype("DejaVuSans.ttf", size)


def draw_plate(path, condition, name, rows_by_tag, projectors):
    # Annotate at the original sampling pitch, then enlarge each crop by integer nearest-neighbor replication.
    title = {"near": "Near touchline", "circle": "Center circle", "boxes": "Penalty-area lines"}[name]
    ordered = rows_by_tag[TAGS[0]]
    panel_x = (194, 530, 866)
    cw, ch, zoom = 156, 41, 2
    row_h, start_y = 139, 122
    sheet = Image.new("RGB", (1202, start_y + len(ordered) * row_h + 6), "#101822")
    draw = ImageDraw.Draw(sheet)
    ink, muted, mark = "#f3f6f9", "#bac9d5", "#ffdc76"
    colors = ((91, 210, 255), (235, 121, 191))
    draw.text((17, 9), f"{title}  /  {condition} fit", font=font(26, True), fill=ink)
    draw.text((17, 52), "Native crops at 2×. Gold margin ticks locate frozen paint. Error and vertical offset (dy) use source pixels.",
              font=font(17), fill=muted)
    draw.text((panel_x[0], 89), "Original frame", font=font(18, True), fill=ink)
    for j, tag in enumerate(TAGS):
        pitch = projectors[tag].pitch
        draw.text((panel_x[j+1], 89), f"{tag}   {pitch.length_m:.2f} × {pitch.width_m:.2f} m", font=font(17, True),
                  fill=colors[j])
    photos = {}
    for i, source in enumerate(ordered):
        fid, label, x, y = (source[k] for k in ("frame", "label", "x", "y"))
        if fid not in photos:
            raw = cv2.imread(str(DATA / "warmup_frames" / f"{fid:05d}.png"))
            if raw is None:
                raise FileNotFoundError(f"Original photo {fid}")
            photos[fid] = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        raw = photos[fid]
        h, w = raw.shape[:2]
        sx, sy = int(np.clip(round(x) - cw//2, 0, w-cw)), int(np.clip(round(y) - ch//2, 0, h-ch))
        top = start_y + i * row_h
        draw.line((14, top-3, 1186, top-3), fill="#2f3e4c")
        draw.text((17, top+3), f"Frame {fid:05d}", font=font(18, True), fill=ink)
        draw.text((17, top+30), f"x {x:.1f}   y {y:.1f}", font=font(15), fill=muted)
        desc = (f"{BOX_FRAMES[fid]} box" if name == "boxes" else source["group"])
        draw.text((17, top+56), desc, font=font(15), fill=muted)
        for c, tx in enumerate(panel_x):
            patch = raw[sy:sy+ch, sx:sx+cw].copy()
            if c:
                tag = TAGS[c-1]
                row = rows_by_tag[tag][i]
                if (fid, label, x, y) != tuple(row[k] for k in ("frame", "label", "x", "y")):
                    raise ValueError("Plate would compare different coordinates.")
                curve = projectors[tag].curve(fid, label)
                points = (curve.xy(np.linspace(0, 2*np.pi, 8193)) if name == "circle"
                          else curve.cv_at(np.linspace(0, 1, 8193)))
                poly = np.rint(16 * (points - [sx, sy])).astype(np.int32)
                cv2.polylines(patch, [poly], False, colors[c-1], 1, cv2.LINE_AA, shift=4)
                draw.text((tx, top+91), f"Error {row['error_px']:.2f} px     dy {row['dy_px']:+.2f} px",
                          font=font(16), fill=colors[c-1])
            sheet.paste(Image.fromarray(patch).resize((cw*zoom, ch*zoom), Image.Resampling.NEAREST), (tx, top+3))
            cx = tx + (x-sx+.5)*zoom-.5
            cy = top + 3 + (y-sy+.5)*zoom-.5
            draw.line((cx, top+3, cx, top+10), fill=mark, width=2)
            draw.line((tx, cy, tx+8, cy), fill=mark, width=2)
    sheet.save(path)


def flat_summary(s):
    focus = s["focus"]
    row = dict(length_m=s["length_m"], width_m=s["width_m"])
    for k in ("target3", "target_fresh", "near_block52", "arc_three", "box_left_primary", "box_right_primary"):
        row[k] = focus[k]["mae_px"]
        row[k + "_dy"] = focus[k]["dy_px"]
    for fid in BLOCK52:
        r = focus["near_by_frame"][fid]
        row[f"near_{fid}"] = r["mae_px"]
        row[f"near_{fid}_dy"] = r["dy_px"]
    for fid in ARC_FRAMES:
        row[f"arc_{fid}"] = focus["arc_by_frame"][fid]["mae_px"]
    for fid in BOX_FRAMES:
        row[f"box_{fid}"] = focus["box_by_frame"][fid]["mae_px"]
    row.update(global_all=s["global_anchors"]["all"]["mae_px"], global_withheld=s["global_anchors"]["removed"]["mae_px"],
               sift_all=s["sift"]["bbox_all"]["mean_px"], sift_all_p90=s["sift"]["bbox_all"]["p90_px"],
               sift_withheld=s["sift"]["bbox_held_out"]["mean_px"], sift_withheld_p90=s["sift"]["bbox_held_out"]["p90_px"])
    for k, vals in s["reserve"].items():
        row["reserve_" + k] = vals["mae_px"]
    for k, vals in s["goal_side_globals"].items():
        row["goal_globals_" + k] = vals["mae_px"]
    return row


def write_report(out):
    document = json.loads((out / "scores.json").read_text(encoding="utf-8"))
    results = document["results"]
    note = ["# 球场长宽的像素验证", "",
            "两种相机解都拟合场宽。fixed105 将场长固定为 105 m，joint 同时拟合共享场长。"
            "下列四组结果使用同一批 52 帧、同一套世界坐标规则和同一张按球员框过滤的混合 SIFT 图。"
            "表中的变化量是联合解减固定解，误差越小越好。", ""]

    def table(headers, rows):
        note.extend(["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"])
        note.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
        note.append("")

    def compared(label, n, v, w):
        return [label, n, f"{v:.3f}", f"{w:.3f}", f"{w-v:+.3f}"]

    def pair(s, key):
        values = [s[tag] for tag in TAGS]
        for k in key:
            values = [d[k] for d in values]
        return values

    for cond, heading in (("held", "空间留出"), ("full", "全量拟合")):
        s = {tag: results[tag + "/" + cond] for tag in TAGS}
        note.extend([f"## {heading}", "", "场长 × 场宽分别为 " +
                     " 和 ".join(f"{s[t]['length_m']:.4f} × {s[t]['width_m']:.4f} m" for t in TAGS) + "。", ""])
        rows = []
        for label, key in (("39934 三个截线", "target3"), ("39934 另一截线 x=648", "target_fresh"),
                           ("52xxx 四帧等权", "near_block52"), ("中圈三个弧段等权", "arc_three"),
                           ("左禁区两帧等权", "box_left_primary"), ("右禁区两帧等权", "box_right_primary")):
            v, w = pair(s, ("focus", key))
            rows.append(compared(label, v["readings"], v["mae_px"], w["mae_px"]))
        for label, key in (("全部全局地标", "all"), ("空间留出地标", "removed")):
            v, w = pair(s, ("global_anchors", key))
            rows.append(compared(label, v["points"], v["mae_px"], w["mae_px"]))
        for label, graph in (("全图 SIFT", "bbox_all"), ("空间留出 SIFT", "bbox_held_out")):
            v, w = pair(s, ("sift", graph))
            for k, stat in (("mean_px", "均值"), ("p90_px", "P90")):
                rows.append(compared(label + " " + stat, v["matches"], v[k], w[k]))
        table(["误差（px）", "观测数", "fixed105", "joint", "变化"], rows)
        rows = []
        for scale in ("1", "0.1"):
            v, w = pair(s, ("sift_by_residual_scale", "residual_scale_" + scale))
            for k, stat in (("mean_px", "均值"), ("p90_px", "P90")):
                rows.append(compared(scale + " × · " + stat, v["matches"], v[k], w[k]))
        table(["按求解残差倍率分组的 SIFT（px）", "对应数", "fixed105", "joint", "变化"], rows)
        rows = []
        for label, key, frames in (("近边", "near_by_frame", BLOCK52), ("中圈", "arc_by_frame", ARC_FRAMES),
                                   ("禁区", "box_by_frame", BOX_FRAMES)):
            for fid in frames:
                v, w = pair(s, ("focus", key, str(fid)))
                name = f"{fid:05d} {label}"
                if key == "box_by_frame":
                    name += "（左）" if BOX_FRAMES[fid] == "left" else "（右）"
                rows.append([*compared(name, v["readings"], v["mae_px"], w["mae_px"]),
                             f"{v['dy_px']:+.2f} → {w['dy_px']:+.2f}"])
        table(["逐帧 MAE（px）", "漆心数", "fixed105", "joint", "变化", "dy（px）"], rows)
        rows = []
        for k, label in (("39934", "39934 近边"), ("52k_equal_frame", "52xxx 近边等权"),
                         *((str(f), f"{f} 近边") for f in BLOCK52),
                         ("8442_arc", "08442 中圈"), ("14414_box", "14414 右禁区")):
            v, w = pair(s, ("reserve", k))
            rows.append(compared(label, v["readings"], v["mae_px"], w["mae_px"]))
        table(["此前冻结的额外漆心（px）", "观测数", "fixed105", "joint", "变化"], rows)
        rows = []
        for side, name in (("left", "左"), ("right", "右")):
            for part, head in (("all", "全部"), ("held_out", "空间留出")):
                v, w = pair(s, ("goal_side_globals", side + "_" + part))
                if v["points"]:
                    rows.append(compared(head + " · " + name + "侧", v["points"], v["mae_px"], w["mae_px"]))
        table(["随场长平移的全局地标（px）", "观测数", "fixed105", "joint", "变化"], rows)
        note.extend([f"[近边原图对照](focus_near_{cond}.png) · [中圈原图对照](focus_circle_{cond}.png) · "
                     f"[左右禁区原图对照](focus_boxes_{cond}.png)", ""])
    held = results["joint/held"]
    audit = document["holdout"]["counts"]
    note.extend(["## 留出范围和读数", "",
                 f"近边以 39xxx、52xxx 整段移除标线，左右禁区线以 8xxx、12xxx、52xxx 和 152xxx 整段移除。"
                 f"冻结位置与线段周边使用 40 px 排除带，中圈训练样本在冻结弧段附近使用 62 px 排除带。"
                 f"留出求解保留 {audit['global_after']} / {audit['global_before']} 个全局点、"
                 f"{audit['line_after']} / {audit['line_before']} 个标线点和 {audit['matches_after']:,} / "
                 f"{audit['matches_before']:,} 对 SIFT。保留的对应、权重、全局点和标线逐项与各解的实际缓存核对。", "",
                 "以下最小距离在同帧原图上计算。同线仍参与训练的读数按标线名统计。"
                 "中圈的其他弧段仍可约束相机。四个 52xxx 帧位于同一时段，其七个主读数在合计前先按帧求均值。", ""])
    rows = []
    for k, label in (("near", "近边主读数"), ("circle", "中圈主读数"), ("boxes", "禁区主读数"), ("reserve", "额外读数")):
        c = held["clearance"][k]
        rows.append([label, c["readings"], c["same_mark_in_training"],
                     *(f"{c[f]:.1f}" if c[f] is not None else "—" for f in (
                         "nearest_training_paint_px", "nearest_training_circle_px", "nearest_training_global_px",
                         "nearest_actual_training_sift_px"))])
    table(["分组", "漆心数", "同线在训", "最近标线 px", "最近圆弧 px", "最近地标 px", "最近 SIFT px"], rows)
    note.extend(["11 个额外位置沿用此前从原图冻结的坐标。9 个近边读数位于整段留出的标线上，"
                 "08442 的中圈和 14414 的右禁区属于辅助检查。所有漆心误差取到有限物理标线或圆弧的最近距离，"
                 "dy 为最近投影 y 减观测 y。所有 SIFT 分数均对两方向的单位射线投影像素距离先求平均，再按对应数等权。"
                 "P90 对全部逐对应距离计算。拟合用的残差倍率 1 和 0.1 保留在求解缓存中。", "",
                 "[逐点漆心与训练距离](per_site.csv) · [汇总表](summary.csv) · [评分和输入指纹](scores.json)", ""])
    (out / "results.md").write_text("\n".join(note), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=DEST)
    p.add_argument("--out", type=Path, help="Default: comparison inside results.")
    p.add_argument("--core", type=int, default=29)
    args = p.parse_args()
    pin(args.core)
    cv2.setNumThreads(1)
    out = args.out or args.results / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    caches, graphs = observations()
    refs, reserve, hashes = frozen_inputs()
    summaries, sites, tables = {}, [], []
    for cond in CONDITIONS:
        scored = {}
        for tag in TAGS:
            scored[tag] = score(tag, cond, args.results / tag / cond, out / tag / cond,
                                caches, graphs, refs, reserve, hashes)
            s, groups, mapper = scored[tag]
            summaries[tag + "/" + cond] = s
            tables.append(dict(tag=tag, condition=cond, **flat_summary(s)))
            for k, rows in groups.items():
                for r in rows:
                    sites.append(dict(tag=tag, condition=cond, category=k, **{field: r[field] for field in
                        ("frame", "label", "group", "x", "y", "proj_x", "proj_y", "error_px", "dy_px",
                         "signed_px", "nearest_actual_training_sift_px", "nearest_training_paint_px",
                         "nearest_training_global_px", "nearest_training_circle_px", "same_mark_in_training")}))
        for k in ("near", "circle", "boxes"):
            draw_plate(out / f"focus_{k}_{cond}.png", cond, k, {t: scored[t][1][k] for t in TAGS},
                       {t: scored[t][2] for t in TAGS})
    write_csv(out / "summary.csv", tables)
    write_csv(out / "per_site.csv", sites)
    write_json(out / "scores.json", dict(results=summaries, references=hashes, holdout=caches["held"]["heldout_audit"],
        units="Native distorted source pixels. dy = projected y minus frozen paint y. Paint groups weight frames equally.",
        sift="Evaluation uses unweighted two-way rotation-only unit-ray transfer on the same 15,926 bbox-clean matches in all four fits.",
        reserve="Previously frozen 11 RGB sites. Near rows are on withheld 39k/52k markings. The 8442 arc and 14414 box are auxiliary."))
    write_report(out)


if __name__ == "__main__":
    main()
