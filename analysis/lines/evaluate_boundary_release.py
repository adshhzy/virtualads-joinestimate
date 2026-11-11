"""Compare a full boundary refit with V3 on fixed original-pixel observations."""
import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analysis.circle.compare_circle_calibrations import FOCUS, load_solution, painted, read_rows, visible_paths
from analysis.circle.compare_circle_objectives import CACHE, camera_args, evaluate_frames, paired_stats
from analysis.circle.holdout_circle_arcs import FitInputs, Ring, clearance, scored
from analysis.lines.lower_line_transects import read_stripe
from analysis.lines.straight_projection_errors import ProjectedSegment, write_csv

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils import project
from soccer_lsd import SoccerLSD


TARGETS = {"Side line bottom", "Big rect. left bottom", "Big rect. right bottom"}
# Selected using the original images, V3 observation locations and earlier paint readings;
# no calibration predictions or residuals were used to choose these stations.
NEW_STATIONS = ((151645, 1116, 990), (39934, 648, 1015), (48999, 384, 959))


def labels(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    return groups


def stats(rows, before="old_px", after="new_px"):
    result = paired_stats([r[before] for r in rows], [r[after] for r in rows])
    groups = labels(rows, "frame_id")
    result["frames"] = len(groups)
    result["equal_frame_px"] = {
        side: float(np.mean([np.mean([r[key] for r in group]) for group in groups.values()])) if groups else None
        for side, key in (("old", before), ("new", after))
    }
    return result


def geometry_inputs(a, b):
    np.testing.assert_array_equal(a["frame_ids"], b["frame_ids"])
    old, new = (cache["estimate_kwargs"] for cache in (a, b))
    for key in ("kpidx", "pts3d"):
        for x, y in zip(old["gb_matching_dict"][key], new["gb_matching_dict"][key], strict=True):
            np.testing.assert_array_equal(x, y)
    if old["loc_matching_dict"].keys() != new["loc_matching_dict"].keys():
        raise ValueError("SIFT pair IDs differ")
    for edge, ends in old["loc_matching_dict"].items():
        for x, y in zip(ends, new["loc_matching_dict"][edge], strict=True):
            np.testing.assert_array_equal(x, y)
    segments = {}
    for first, second in zip(old["paired_lines_lst"], new["paired_lines_lst"], strict=True):
        if first.keys() != second.keys():
            raise ValueError("Marking coverage differs")
        for label, r in first.items():
            np.testing.assert_array_equal(r["2d_pts"], second[label]["2d_pts"])
            # Circle records also retain a diameter under 3d_line for initial ROI search.
            if "circle" not in label.lower():
                np.testing.assert_array_equal(r["3d_line"], second[label]["3d_line"])
                segments[label] = r["3d_line"]
            else:
                for x, y in zip(r["3d_circle"], second[label]["3d_circle"], strict=True):
                    np.testing.assert_array_equal(x, y)
    return segments


def fixed_globals(caches, cameras, corners):
    corner_set = {(int(r["frame"]), int(r["key_id"])): r for r in corners}
    args = [c["estimate_kwargs"]["gb_matching_dict"] for c in caches]
    rows, corner_rows = [], []
    for i, fid in enumerate(caches[0]["frame_ids"]):
        observed, changed = [np.asarray(a["pts2d"][i]) for a in args]
        world = args[0]["pts3d"][i]
        predicts = [project(world, *camera_args(c[fid])) for c in cameras]
        for j, kid in enumerate(args[0]["kpidx"][i]):
            kid = int(kid)
            row = dict(frame_id=int(fid), key_id=kid, x=float(observed[j, 0]), y=float(observed[j, 1]),
                       candidate_input_x=float(changed[j, 0]), candidate_input_y=float(changed[j, 1]),
                       input_changed=bool(np.any(changed[j] != observed[j])))
            for name, predicted in zip(("old", "new"), predicts, strict=True):
                xy = predicted[j]
                row[name+"_x"], row[name+"_y"] = map(float, xy)
                row[name+"_px"] = float(np.linalg.norm(xy-observed[j]))
                row[name+"_vs_candidate_input_px"] = float(np.linalg.norm(xy-changed[j]))
            rows.append(row)
            r = corner_set.get((int(fid), kid))
            if r is None:
                if row["input_changed"]:
                    raise ValueError("An unreviewed anchor changed")
                continue
            paint = np.array([float(r["paint_x"]), float(r["paint_y"])])
            if row["input_changed"]:
                np.testing.assert_array_equal(changed[j], paint)
            corner_rows.append(dict(frame_id=int(fid), key_id=kid, label=r["marking"], x=paint[0], y=paint[1],
                                    replaced=row["input_changed"],
                                    old_px=float(np.linalg.norm(predicts[0][j]-paint)),
                                    new_px=float(np.linalg.norm(predicts[1][j]-paint))))
    if len(corner_rows) != len(corner_set):
        raise ValueError("Missing reviewed intersection in the global observations")
    return rows, corner_rows


def nearest(points, pixel):
    pts = [np.asarray(p).reshape(-1, 2) for p in points if p is not None and len(p)]
    return float(np.min(np.linalg.norm(np.concatenate(pts)-pixel, axis=1))) if pts else None


def gaps(cache, fid, pixel):
    i = cache["frame_ids"].index(fid)
    kw = cache["estimate_kwargs"]
    marks = kw["paired_lines_lst"][i]
    return dict(global_px=nearest([kw["gb_matching_dict"]["pts2d"][i]], pixel),
                sift_px=nearest([p[edge.index(i)] for edge, p in kw["loc_matching_dict"].items() if i in edge], pixel),
                fitted_mark_px=nearest([v["2d_pts"] for v in marks.values()], pixel),
                selected_support_px=nearest([v.get("selected_points") for v in marks.values()], pixel))


def new_stations(data):
    result = []
    for fid, x, seed in NEW_STATIONS:
        path = data/"warmup_frames"/f"{fid:05d}.png"
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        scans = np.asarray([read_stripe(rgb, x+d, seed) for d in (-3, -1, 0, 1, 3)])
        y = float(np.median(scans[:, 0]))
        spread = float(np.ptp(scans[:, 0]))
        delta = float(abs(y - np.median(scans[:, 1])))
        if spread > 2 or delta > 1:
            raise ValueError(f"Ambiguous paint at {fid}/{x}")
        result.append(dict(fid=fid, label="Side line bottom", x=x, y=y, seed=seed, spread_px=spread,
                           method_difference_px=delta, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return result


def straight_scores(data, baseline, caches, cameras, geometry, corners, out):
    source = read_rows(baseline/"comparison/fixed_paint.csv")
    sites = [(r["group"], int(r["frame_id"]), r["label"], float(r["x"]), float(r["y"])) for r in source]
    old_reserve = json.loads((baseline/"validation/reserve_sites.json").read_text())
    fresh = new_stations(data)
    (out/"new_stations.json").write_text(json.dumps(fresh, indent=2), encoding="utf8")
    for mode, readings in (("reserve", old_reserve), ("new_station", fresh)):
        for r in readings:
            path = data/"warmup_frames"/f"{r['fid']:05d}.png"
            if hashlib.sha256(path.read_bytes()).hexdigest() != r["source_sha256"]:
                raise ValueError(f"Image changed for station {r}")
            sites.append((mode, r["fid"], r["label"], r["x"], r["y"]))
    for fid, frame in zip(caches[0]["frame_ids"], caches[0]["estimate_kwargs"]["paired_lines_lst"], strict=True):
        for label, mark in frame.items():
            if label in geometry and mark["2d_pts"] is not None:
                sites.extend(("fit", int(fid), label, x, y) for x, y in mark["2d_pts"])
    curves, rows = {}, []
    for group, fid, label, x, y in sites:
        key = (fid, label)
        if key not in curves:
            curves[key] = [ProjectedSegment(c[fid], geometry[label]) for c in cameras]
        xy = np.array([x, y])
        row = dict(group=group, frame_id=fid, label=label, x=float(x), y=float(y))
        corners_in_frame = [[float(r["paint_x"]), float(r["paint_y"])] for r in corners if int(r["frame"]) == fid]
        row["reviewed_corner_px"] = nearest([corners_in_frame], xy)
        for side, curve, cache in zip(("old", "new"), curves[key], caches, strict=True):
            hit = curve.nearest(xy)
            row.update({side+"_px":hit["dist_px"], side+"_x":hit["x"], side+"_y":hit["y"]})
            measured = gaps(cache, fid, xy) if group in ("reserve", "new_station") else {}
            for name in ("global_px", "sift_px", "fitted_mark_px", "selected_support_px"):
                row[side+"_nearest_"+name] = measured.get(name)
            if group == "new_station":
                for name, threshold in (("global_px", 62), ("sift_px", 62), ("fitted_mark_px", 62),
                                        ("selected_support_px", 42)):
                    if measured[name] is not None and measured[name] < threshold:
                        raise ValueError(f"New station too close to {side} {name} at {fid}: {measured[name]}")
                if row["reviewed_corner_px"] is not None and row["reviewed_corner_px"] < 105:
                    raise ValueError("New station too close to native corner patch")
        rows.append(row)
    np.testing.assert_allclose([r["old_px"] for r in rows[:len(source)]], [float(r["new_px"]) for r in source], atol=1e-7)
    write_csv(out/"straight_points.csv", rows)
    result = {}
    for group, subs in labels(rows, "group").items():
        lower = [r for r in subs if r["label"] in TARGETS]
        result[group] = dict(all=stats(subs), lower=stats(lower),
                             by_marking={k:stats(g) for k,g in labels(subs, "label").items()},
                             by_frame={k:stats(g) for k,g in labels(subs, "frame_id").items()})
    return rows, result


def frozen_circle(data, baseline, caches, cameras, corners, out):
    manifest = data/"joint_refine_result_circle_normal/holdout/arc_manifest.json"
    approved = [r for r in json.loads(manifest.read_text())["records"] if r["accepted"]]
    rows = scored(approved, *cameras)
    frozen_reference = read_rows(baseline/"comparison/fixed_circle.csv")
    np.testing.assert_allclose([r["old_abs_px"] for r in rows], [float(r["new_abs_px"]) for r in frozen_reference], atol=1e-7)
    v2 = load_solution(data/"joint_refine_result_circle_v2", caches[0]["frame_ids"])
    arc_rows = []
    for fid, subset in labels(rows, "frame_id").items():
        ring = Ring(v2[fid])
        fits = [FitInputs(c["estimate_kwargs"], c["frame_ids"].index(fid), ring) for c in caches]
        corner_xy = [[float(r["paint_x"]), float(r["paint_y"])] for r in corners if int(r["frame"])==fid]
        for r in subset:
            p = np.array([r["x"], r["y"]])
            s = ring.locate(p)[0]
            for side, fit in zip(("old", "new"), fits, strict=True):
                dist = fit.gaps(p, ring, s)
                r.update({side+"_current_"+k+"_px":v for k,v in dist.items()})
                r[side+"_current_clear"] = clearance(dist)
            dcorner = nearest([corner_xy], p)
            r["nearest_reviewed_corner_px"] = dcorner
            r["clear_both"] = r["old_current_clear"] and r["new_current_clear"] and (dcorner is None or dcorner >= 105)
        for key, group in labels(subset, "key").items():
            span = max(r["offset_px"] for r in group)-min(r["offset_px"] for r in group)
            arc_rows.append(dict(frame_id=fid, key=key, location=group[0]["arc_location"], span_px=span, n=len(group),
                                 clear_both=all(r["clear_both"] for r in group),
                                 old_px=float(np.mean([r["old_abs_px"] for r in group])),
                                 new_px=float(np.mean([r["new_abs_px"] for r in group]))))
    write_csv(out/"circle_points.csv", rows)
    primary = [r for r in arc_rows if r["span_px"] > 0]
    return rows, dict(arcs=arc_rows, primary=stats(primary), clear_primary=stats([r for r in primary if r["clear_both"]]),
                      manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())


def report_page(out, report, with_images):
    def table(title, pairs):
        lines = ["", "## "+title, "", "| 测量 | 数量 | V3（px） | 本次（px） | 变化（px） |",
                 "|---|---:|---:|---:|---:|"]
        for label, s in pairs:
            if s["count"]:
                lines.append(f"| {label} | {s['count']} | {s['old']['mean']:.4f} | "
                             f"{s['new']['mean']:.4f} | {s['delta_mean']:+.4f} |")
        return lines
    fit = report["training_reference"]
    g = report["global"]
    lines = report["straights"]
    c = report["circle"]
    text = ["# 边界观测与共享机位的 52 帧评估", "", f"候选目录为 `{Path(report['candidate']).name}`。"
            "两组相机使用同一组原图坐标评分，全部距离均为带畸变原图中的像素。负变化表示更靠近参考漆心。"]
    if with_images:
        text += ["", "三帧整图和原图局部放大均可从[逐帧对照](focus.html)打开。"]
    text += table("全局点与 SIFT", [
        ("原有全部全局标注，共同固定参考", fit["anchors"]), ("已复核的角点位置，原全局标注", g["reviewed_original"]),
        ("其他全局标注", g["other"]), ("复核的漆心角点", g["reviewed_paint"]),
        ("SIFT 双向，两个方向分别计数", fit["sift"]), ("中圈拟合点", fit["circle"])])
    text += ["", f"全局点中 {g['replaced_count']} 个在本次拟合中换为漆心，完整求解中的全局点、SIFT、"
            "拟合中圈和上述角点仅作描述。按本次实际输入评价两组相机的全局点均值为 "
            f"{g['actual_candidate_input']['old']['mean']:.4f} → {g['actual_candidate_input']['new']['mean']:.4f} px。"
            "SIFT 包含 92 个帧对、7,429 个匹配。"]
    text += table("冻结漆心与新增局部留出", [
        ("中圈既有短弧，逐弧等权", c["primary"]), ("两版均满足当前空间间距的非零跨度短弧", c["clear_primary"]),
        ("13 条近侧重点截线", lines["manual"]["lower"]), ("31 个近侧原有漆心", lines["strict"]["lower"]),
        ("7 处原有备用漆心", lines["reserve"]["lower"]), ("3 处新增近侧边线测量", lines["new_station"]["lower"])])
    for name in ("reserve", "new_station"):
        text += table("7 个原备用站点分帧" if name == "reserve" else "3 个新增测量分帧",
                      [(str(fid), s) for fid,s in sorted(lines[name]["by_frame"].items())])
    text += ["", "31 处沿原训练采样附近读取。13 条截线与 7 个备用站点是既有 RGB 读数，"
            "在本次完整拟合中可能和训练白线或其他约束共享邻域。新取三处检测前在原图选定，"
            "各位于一个帧号区间。它们距两版任一训练白线、全局点和 SIFT 端点至少 62 px，"
            "距任一白线选中支持点至少 42 px、所有复核角点至少 105 px。"
            "三处均属于本次求解中的帧和标线，检验的是新的漆心位置。SIFT 间距按端点计算。"
            "[新增 RGB 读数](new_stations.json) · [各站训练间距](straight_points.csv)",
            "", "中圈短弧使用冻结的像素清单和同一条带畸变投影曲线。每弧内先平均，再对三弧等权。"
            "按冻结依据复查实际训练支持、全局点与匹配端点的间距，并检查距全部复核角点的距离。"
            "同段漆上的邻近截线具有相关性。[短弧逐站](circle_points.csv)"]
    text += table("其他可见直线及近侧线，按线种",
                  [(k+" · 固定漆心", s) for k,s in sorted(lines["strict"]["by_marking"].items())])
    text += table("同一批 711 个直线拟合点，按线种",
                  [(k+" · 拟合点", s) for k,s in sorted(lines["fit"]["by_marking"].items())])
    text += table("三张重点原图的短弧",
                  [(f"{r['frame_id']:05d} {r['location']}（{r['n']} 个读数）", stats([r]))
                   for r in c["arcs"] if r["span_px"]])
    text += table("独立单点，单列且不计入短弧平均",
                  [(f"{r['frame_id']:05d} {r['location']}", stats([r]))
                   for r in c["arcs"] if r["span_px"] == 0])
    text += ["", "## 三帧的全局点与直线", "",
             "| 帧 | 原全局点 V3 → 本次（px） | SIFT 双向 V3 → 本次（px） | 同帧固定直线漆心 V3 → 本次（px） |",
             "|---|---:|---:|---:|"]
    for fid in FOCUS:
        row = report["focus"][str(fid)]
        straight = lines["strict"]["by_frame"].get(fid)
        line = f"{straight['old']['mean']:.2f} → {straight['new']['mean']:.2f}（{straight['count']}）" if straight else "无可靠读数"
        text += [f"| {fid:05d} | {row['anchors_old_px']:.2f} → {row['anchors_new_px']:.2f}（{row['anchors_n']}）"
                 f" | {row['sift_old_px']:.2f} → {row['sift_new_px']:.2f} | {line} |"]
    text += table("三张重点原图的近侧边线，按原有截线逐帧平均",
                  [(f"{fid:05d}",lines["manual"]["by_frame"][fid]) for fid in FOCUS if fid in lines["manual"]["by_frame"]])
    text += ["", "08442 的近侧边线没有可读的冻结截线；该帧有两处中线漆心和一段中圈短弧。"]
    text += ["", "[52 帧分数](frame_metrics.csv) · [各 SIFT 帧对](sift_pair_metrics.csv) · "
             "[逐全局点](global_points.csv) · [复核角点](corner_points.csv) · [完整统计](metrics.json)", ""]
    (out/"report.md").write_text("\n".join(text), encoding="utf8")


def run(data, baseline, new, out, with_images):
    if out.is_relative_to(baseline):
        raise ValueError("The comparison output must be outside V3")
    out.mkdir(exist_ok=True, parents=True)
    caches = [np.load(p/CACHE, allow_pickle=True).item() for p in (baseline, new)]
    geometry = geometry_inputs(*caches)
    cameras = [load_solution(p, caches[0]["frame_ids"]) for p in (baseline, new)]
    frames, pairs, _, fit, _ = evaluate_frames(caches[0], *cameras)
    def sensible_headings(row):
        return {key.replace("_ground_px","_old_px").replace("_normal_px","_new_px"):v for key,v in row.items()}
    frames = [sensible_headings(r) for r in frames]
    write_csv(out/"frame_metrics.csv", frames)
    write_csv(out/"sift_pair_metrics.csv", [sensible_headings(r) for r in pairs])
    corners = read_rows(baseline/"geometry/corner_readings.csv")
    anchors, native = fixed_globals(caches, cameras, corners)
    write_csv(out/"global_points.csv", anchors)
    write_csv(out/"corner_points.csv", native)
    reviewed = {(r["frame_id"],r["key_id"]) for r in native}
    group = lambda r: (r["frame_id"],r["key_id"]) in reviewed
    g = dict(reviewed_paint=stats(native), reviewed_original=stats([r for r in anchors if group(r)]),
             other=stats([r for r in anchors if not group(r)]), replaced_count=sum(r["input_changed"] for r in anchors),
             actual_candidate_input=stats(anchors, "old_vs_candidate_input_px", "new_vs_candidate_input_px"),
             paint_by_marking={k:stats(v) for k,v in labels(native,"label").items()})
    for i, root in enumerate((baseline, new)):
        summary = json.loads((root/"summary.json").read_text(encoding="utf8"))
        side = ("old","new")[i]
        observed = (fit["anchors"],g["actual_candidate_input"])[i]
        np.testing.assert_allclose(observed[side]["mean"], summary["reprojection_error_after_px"], atol=1e-8)
        np.testing.assert_allclose(fit["sift"][side]["mean"], summary["loc_rotation_only_reproj_error_after_px"], atol=1e-8)
    straight_rows, lines = straight_scores(data, baseline, caches, cameras, geometry, corners, out)
    ring_rows, circle = frozen_circle(data, baseline, caches, cameras, corners, out)
    if (len(frames), len(pairs), fit["anchors"]["count"], fit["sift"]["count"], fit["circle"]["count"],
        lines["fit"]["all"]["count"], lines["manual"]["lower"]["count"],
        lines["strict"]["lower"]["count"]) != (52,92,823,14858,220,711,13,31):
        raise ValueError("Expected the fixed 52-frame observation inventory")
    if any("circle" in r["label"].lower() for r in straight_rows):
        raise ValueError("A circle observation entered the straight-line evaluation")
    report = dict(baseline=str(baseline), candidate=str(new), training_reference=fit, global_=g, straights=lines,
                  circle=circle, focus={str(r["frame_id"]):r for r in frames if r["frame_id"] in FOCUS})
    report["global"] = report.pop("global_")
    (out/"metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    if with_images:
        render_focus(data, out, cameras, anchors, native, straight_rows, ring_rows)
    report_page(out, report, with_images)
    print("Verified and wrote", out, flush=True)


def projected_field(camera, size, template):
    # Include nominal paint even when that frame contributed no samples for a visible line.
    paths = list(visible_paths(camera, size)[0])
    for name, world in template.items():
        if name[-1].isdigit() or "circle" in name or "ads" in name:
            continue
        xyz = np.linspace(world[0], world[1], 1101)
        pixels = project(xyz, *camera_args(camera))
        depth = xyz @ camera["w2c"][2, :3] + camera["w2c"][2, 3]
        valid = np.flatnonzero((depth > 0) & (pixels >= -12).all(axis=1) &
                               (pixels < np.asarray(size)+12).all(axis=1))
        for run in np.split(valid, np.flatnonzero(np.diff(valid)!=1)+1):
            if len(run) > 1:
                paths.append(pixels[run])
    return paths


def anchor_layer(image, points, side):
    for r in points:
        original = tuple(np.rint([r["x"], r["y"]]).astype(int))
        predicted = tuple(np.rint([r[side+"_x"], r[side+"_y"]]).astype(int))
        cv2.line(image, original, predicted, (50,50,50), 1, cv2.LINE_AA)
        cv2.drawMarker(image, predicted, (50,55,30), cv2.MARKER_CROSS, 13, 4, cv2.LINE_AA)
        cv2.drawMarker(image, predicted, (239,88,239), cv2.MARKER_CROSS, 13, 2, cv2.LINE_AA)
        cv2.circle(image, original, 4, (52,47,31), 3, cv2.LINE_AA)
        cv2.circle(image, original, 4, (32,226,249), 1, cv2.LINE_AA)
        if r["input_changed"] and side == "new":
            center = tuple(np.rint([r["candidate_input_x"], r["candidate_input_y"]]).astype(int))
            cv2.drawMarker(image, center, (85,90,255), cv2.MARKER_DIAMOND, 13, 2, cv2.LINE_AA)


def crop_sheet(fid, out, panels, straight, rings, anchors, native):
    primary = next(r for r in rings if r["key"]=="A1" and not r["offset_px"])
    cx = {151438:1100, 8442:1195, 39934:804}[fid]
    line = min([r for r in straight if r["group"]==("strict" if fid == 8442 else "manual")],
               key=lambda r:abs(r["x"]-cx))
    kid = {151438:25, 8442:1, 39934:28}[fid]
    anchor = next(r for r in anchors if r["key_id"] == kid)
    paint = next((r for r in native if r["key_id"] == kid), None)
    targets = [("独立中圈", primary["x"], primary["y"], primary["old_abs_px"], primary["new_abs_px"]),
               (line["label"], line["x"], line["y"], line["old_px"], line["new_px"])]
    ref = paint or anchor
    targets.append((f"K{kid} " + ("复核漆心" if paint else "原全局点"), ref["x"], ref["y"], ref["old_px"], ref["new_px"]))
    width, height, col = 1074, 624, 350
    canvas = Image.new("RGB", (width, height), "#f4f3ef")
    draw = ImageDraw.Draw(canvas)
    family = "C:/Windows/Fonts/msyh.ttc"
    font = lambda n: ImageFont.truetype(family,n)
    draw.text((12,7),f"{fid:05d}　同一原图位置的局部比较", fill="#243833", font=font(24))
    headers = ["原图", "V3 · 橙色虚线", "本次 · 青色实线"]
    for j,h in enumerate(headers):
        draw.text((14+j*col,47),h,fill="#224239",font=font(18))
    h, w = panels[0].shape[:2]
    for i,(name, x, y, before, after) in enumerate(targets):
        top = 83+i*179
        draw.text((14,top), f"{name}　({x:.0f}, {y:.0f})　{before:.2f} → {after:.2f} px",
                  fill="#344a43",font=font(17))
        left = int(np.clip(round(x)-80,0,w-160))
        upper = int(np.clip(round(y)-33,0,h-66))
        for j,panel in enumerate(panels):
            patch = panel[upper:upper+66,left:left+160]
            tx, ty = 14+j*col, top+30
            tile = Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)).resize((328,135), Image.Resampling.NEAREST)
            canvas.paste(tile, (tx, ty))
            mx = tx+(x-left+.5)*328/160
            my = ty+(y-upper+.5)*135/66
            draw.line((mx,ty,mx,ty+6),fill="#ffe065",width=2)
            draw.line((tx,my,tx+6,my),fill="#ffe065",width=2)
    canvas.save(out/f"detail_{fid:05d}.png")


def render_focus(data, out, cameras, anchors, native, straight, circles):
    template = SoccerLSD().lines_dict_3d
    rows = []
    for fid in FOCUS:
        raw_path = data/"warmup_frames"/f"{fid:05d}.png"
        frame = cv2.imread(str(raw_path))
        if frame is None:
            raise FileNotFoundError(raw_path)
        groups = [[r for r in seq if r["frame_id"] == fid] for seq in (anchors,native,straight,circles)]
        paths = [projected_field(c[fid], frame.shape[1::-1], template) for c in cameras]
        panels = [frame, painted(frame,*paths,{"old"}), painted(frame,*paths,{"new"})]
        both = painted(frame,*paths,{"old","new"})
        for side, panel in zip(("old", "new"), panels[1:], strict=True):
            anchor_layer(panel, groups[0], side)
        urls = [Path(os.path.relpath(raw_path, out)).as_posix()]
        for name, img in (("v3",panels[1]),("candidate",panels[2]),("both",both)):
            path = out/f"{fid:05d}_{name}.png"
            if not cv2.imwrite(str(path),img):
                raise OSError(path)
            urls.append(path.name)
        crop_sheet(fid, out, panels, groups[2], groups[3], groups[0], groups[1])
        menu = " ".join(f'<button data-src="{u}">{n}</button>' for u,n in zip(urls,
                        ("原图","V3（含全局点）","本次（含全局点）","双投影"),strict=True))
        fixed = [r for r in groups[2] if r["group"] == "strict"]
        metrics = []
        for name, pts in [("原全局点", groups[0]), ("复核漆心角点",groups[1]), *labels(fixed,"label").items()]:
            if pts:
                s = stats(pts)
                metrics.append(f"<tr><th>{name}</th><td>{s['count']}</td><td>{s['old']['mean']:.2f}</td>"
                               f"<td>{s['new']['mean']:.2f}</td></tr>")
        rows.append(f'<section><h2>{fid:05d}</h2><nav>{menu}</nav><a class="full" href="{urls[-1]}">'
                    f'<img alt="{fid:05d} 全帧原图投影" src="{urls[-1]}"></a>'
                    '<p>点击整图打开原始分辨率。在单版图上，黄环是原全局点，洋红十字是相机投影，红菱形标出替换后的角点。</p>'
                    f'<a href="detail_{fid:05d}.png"><img alt="三处原图放大" src="detail_{fid:05d}.png"></a>'
                    '<table><thead><tr><th>同帧观察</th><th>点数</th><th>V3（px）</th><th>本次（px）</th></tr></thead>'
                    f'<tbody>{"".join(metrics)}</tbody></table></section>')
    html = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>三帧原图与投影</title><style>
*{box-sizing:border-box}body{margin:auto;max-width:1100px;padding:22px;font-family:system-ui,sans-serif;background:#f4f3ef;color:#233a33}
h1{font-size:31px}section{margin:32px 0 60px}img{max-width:100%;height:auto;display:block}nav{margin:12px 0}
button{font:inherit;padding:6px 11px;margin:2px;border:1px solid #a8b5ad;border-radius:4px;background:white;cursor:pointer}
button[aria-pressed=true]{background:#28483c;color:white}p{line-height:1.65}table{border-collapse:collapse;width:min(640px,100%)}
td,th{padding:7px;border-bottom:1px solid #c9cfc7;text-align:right}th:first-child{text-align:left}</style>
<h1>三帧原图与相机投影</h1><p>橙色虚线为 V3，青色实线为本次。双投影图不加点，便于沿整条线检查白漆。</p>"""
    script = """<script>document.querySelectorAll('section').forEach(s=>{const a=s.querySelector('.full'),bs=[...s.querySelectorAll('button')];
const set=b=>{a.href=b.dataset.src;a.querySelector('img').src=b.dataset.src;bs.forEach(x=>x.setAttribute('aria-pressed',x===b))};
bs.forEach(b=>b.onclick=()=>set(b));set(bs[3])})</script></html>"""
    (out/"focus.html").write_text(html+"".join(rows)+script, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("D:/work_data/virtualAds_data"))
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--metrics-only", action="store_true")
    args = parser.parse_args()
    run(args.data.resolve(), (args.baseline or args.data/"joint_refine_result_lower_v3").resolve(),
        args.new.resolve(), (args.out or args.new/"comparison").resolve(), not args.metrics_only)
