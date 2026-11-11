"""Frozen image-space checks and a shared leakage-audited holdout for the width experiment."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from analysis.geometry.geometry_probe_common import BASE, CACHE, DATA, json_default
from analysis.geometry.score_geometry_probe import circle_curve, read_csv
from analysis.lines.straight_projection_errors import write_csv, ProjectedSegment
import joint_refine_estimate as entry
import utils
from joinestimate.geometry.pitch_result import ResultPitch
from scipy.spatial import cKDTree


OUT = DATA / "joint_refine_result_spatial_width"
NEAR = "Side line bottom"
NEAR_BLOCKS = {39, 52}
BOX_BLOCKS = {8, 12, 52, 152}
BOXES = {f"Big rect. {side} bottom" for side in ("left", "right")}
BOX_FRAMES = {12124: "left", 52104: "left", 8773: "right", 152657: "right"}
OTHER = (13788, 52006, 52038, 52055, 52104, 151406, 151438, 151449)
PER_SAMPLE = ("2d_pts", "independent_span_px", "paint_sigma_px", "paint_contrast")


def frozen_refs():
    straight = read_csv(BASE / "comparison/straight_points.csv")
    arcs = read_csv(BASE / "comparison/circle_points.csv")
    sites = defaultdict(list)
    for r in straight:
        fid, label, source = int(r["frame_id"]), r["label"], r["group"]
        target = label == NEAR and fid // 1000 in NEAR_BLOCKS
        box = label in BOXES and fid // 1000 in BOX_BLOCKS
        if source != "fit" and (target or box):
            sites[fid].append((float(r["x"]), float(r["y"]), "near" if target else "box"))
    for r in arcs:
        if r["clear_both"] == "True" and r["eligibility"] == "eligible":
            sites[int(r["frame_id"])].append((float(r["x"]), float(r["y"]), "arc"))
    return straight, arcs, sites


def excluded_label(fid, label):
    return fid // 1000 in NEAR_BLOCKS and label == NEAR or fid // 1000 in BOX_BLOCKS and label in BOXES


def excluded_global(fid, xyz):
    near = (fid // 1000 in NEAR_BLOCKS) & np.isclose(xyz[:, 1], 34., rtol=0, atol=1e-6)
    box = ((fid // 1000 in BOX_BLOCKS) & np.isclose(xyz[:, 1], 20.16, rtol=0, atol=1e-6)
           & (abs(xyz[:, 0]) >= 36. - 1e-6))
    return near | box


def holdout(cache):
    """Filter the installed match graph as well as actual V4 observations before transforming width."""
    ids = list(map(int, cache["frame_ids"]))
    kw = cache["estimate_kwargs"]
    if cache.get("heldout_audit", {}).get("condition") not in (None, "full"):
        raise ValueError("Call holdout once on a full, unfiltered observation cache.")
    _, _, sites = frozen_refs()
    paths = defaultdict(list)
    for fid, frame in zip(ids, kw["paired_lines_lst"], strict=True):
        for name, mark in frame.items():
            if excluded_label(fid, name):
                xy = np.asarray(mark["2d_pts"])
                paths[fid].append(xy[np.argsort(xy[:, 0])])

    def clear(fid, pts, circle_sample=False):
        points = np.asarray(pts, float).reshape(-1, 2)
        keep = np.ones(len(points), bool)
        for x, y, kind in sites.get(fid, []):
            radius = 62. if kind == "arc" and circle_sample else 40.
            keep &= np.sum((points - [x, y]) ** 2, axis=1) > radius ** 2
        # A match can sit on the same withheld piece of paint between the recorded stations.
        for path in paths.get(fid, []):
            if len(path) == 1:
                keep &= np.sum((points - path[0]) ** 2, axis=1) > 40. ** 2
                continue
            for a, b in zip(path[:-1], path[1:]):
                step = b - a
                t = np.clip((points - a) @ step / max(step @ step, 1e-12), 0., 1.)
                keep &= np.sum((points - a - t[:, None] * step) ** 2, axis=1) > 40. ** 2
        return keep

    counts = Counter()
    removed = defaultdict(Counter)
    gb = kw["gb_matching_dict"]
    selected = {k: [] for k in gb}
    frames = []
    for i, fid in enumerate(ids):
        xyz = np.asarray(gb["pts3d"][i])
        if np.any((abs(xyz[:, 1]) > 31) & ~np.isclose(abs(xyz[:, 1]), 34., atol=1e-6, rtol=0)):
            raise ValueError("Holdout needs the saved nominal-world cache before the width transform.")
        on_edge = excluded_global(fid, xyz)
        keep = ~on_edge & clear(fid, gb["pts2d"][i])
        counts["global_before"] += len(keep)
        counts["global_edge_removed"] += int(on_edge.sum())
        counts["global_locality_removed"] += int((~keep & ~on_edge).sum())
        removed[fid]["global"] += int((~keep).sum())
        for k in gb:
            selected[k].append(np.asarray(gb[k][i])[keep])
        frame = {}
        for name, mark in kw["paired_lines_lst"][i].items():
            points = mark["2d_pts"]
            counts["line_before"] += len(points)
            if excluded_label(fid, name):
                counts["line_edge_removed"] += len(points)
                removed[fid]["line"] += len(points)
                continue
            keep = clear(fid, points, "circle" in name)
            counts["line_locality_removed"] += int((~keep).sum())
            removed[fid]["line"] += int((~keep).sum())
            if keep.any():
                obj = dict(mark)
                for k in PER_SAMPLE:
                    if k in obj:
                        obj[k] = np.asarray(obj[k])[keep]
                frame[name] = obj
        frames.append(frame)
    loc = {}
    weights = cache.get("loc_residual_weights")
    kept_weights = {}
    if weights is not None and weights.keys() != kw["loc_matching_dict"].keys():
        raise ValueError("Every installed match edge needs corresponding residual scales.")
    for (i, j), (p, q) in kw["loc_matching_dict"].items():
        a, b = clear(ids[i], p), clear(ids[j], q)
        keep = a & b
        counts["matches_before"] += len(keep)
        counts["matches_removed"] += int((~keep).sum())
        removed[ids[i]]["own_sift_endpoints_in_exclusion"] += int((~a).sum())
        removed[ids[j]]["own_sift_endpoints_in_exclusion"] += int((~b).sum())
        if keep.any():
            loc[i, j] = np.asarray(p)[keep], np.asarray(q)[keep]
        if weights is not None:
            scale=np.asarray(weights[i,j],dtype=float)
            if scale.shape!=(len(p),) or not np.isfinite(scale).all() or (scale<0).any():
                raise ValueError("Expected one finite nonnegative residual scale per SIFT match.")
            if keep.any():
                kept_weights[i,j]=scale[keep]
    counts["edges_before"] = len(kw["loc_matching_dict"])
    counts["edges_after"] = len(loc)
    for i, fid in enumerate(ids):
        assert not excluded_global(fid, selected["pts3d"][i]).any()
        assert clear(fid, selected["pts2d"][i]).all()
        assert all(not excluded_label(fid, n) and clear(fid, d["2d_pts"], "circle" in n).all()
                   for n, d in frames[i].items())
    assert all(clear(ids[i], p).all() and clear(ids[j], q).all() for (i, j), (p, q) in loc.items())
    counts["matches_after"] = sum(len(p) for p, _ in loc.values())
    counts["global_after"] = sum(len(p) for p in selected["pts3d"])
    counts["line_after"] = sum(len(m["2d_pts"]) for frame in frames for m in frame.values())
    assert counts["matches_after"] == counts["matches_before"] - counts["matches_removed"]
    assert counts["global_after"] == counts["global_before"] - counts["global_edge_removed"] - counts["global_locality_removed"]
    assert counts["line_after"] == counts["line_before"] - counts["line_edge_removed"] - counts["line_locality_removed"]
    report = dict(condition="spatial-held", near_blocks=sorted(NEAR_BLOCKS), box_blocks=sorted(BOX_BLOCKS),
                  radius_px=40, circle_sample_arc_radius_px=62, polyline_buffers=True, counts=dict(counts),
                  excluded_per_frame={f:dict(v) for f,v in sorted(removed.items()) if any(v.values())},
                  sites={f:rows for f,rows in sorted(sites.items())}, verified=True)
    if weights is not None:
        assert kept_weights.keys()==loc.keys() and all(len(s)==len(loc[e][0]) for e,s in kept_weights.items())
        before=np.concatenate(list(weights.values())) if weights else np.empty(0)
        after=np.concatenate(list(kept_weights.values())) if kept_weights else np.empty(0)
        report["match_weight_audit"] = dict(
            before_sum_sq=float(before@before),after_sum_sq=float(after@after),
            before_by_scale={str(s):int(np.sum(before==s)) for s in np.unique(before)},
            after_by_scale={str(s):int(np.sum(after==s)) for s in np.unique(after)})
        cache["loc_residual_weights"]=kept_weights
    kw.update(gb_matching_dict=selected, paired_lines_lst=frames, loc_matching_dict=loc)
    cache["heldout_audit"] = report
    return report


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def graph_keys(graph):
    """Treat an unordered frame pair as one edge and match exchanged endpoints in native pixels."""
    keys = set()
    for (i, j), (p, q) in graph.items():
        if i > j:
            i, j, p, q = j, i, q, p
        keys.update((i, j, *np.round(point, 4)) for point in np.column_stack((p, q)))
    return keys


def match_parts(graph, reference):
    old = graph_keys(reference)
    old_pairs = {key[:2] for key in old}
    novel, new_pairs = {}, {}
    for edge, (p,q) in graph.items():
        i, j = edge
        if tuple(sorted(edge)) not in old_pairs:
            new_pairs[edge] = (p,q)
        values = np.column_stack((p,q) if i < j else (q,p))
        mask = [(min(i,j), max(i,j), *row) not in old for row in np.round(values, 4)]
        if any(mask):
            novel[edge] = (p[mask],q[mask])
    return novel, new_pairs


def graph_errors(graph, cameras, ids, name):
    """Full two-way unit-ray transfer at a common optical center in native distorted pixels."""
    frames = []
    for fid in ids:
        cam = cameras[fid]
        pose = cam["w2c"].copy()
        pose[:3,3] = 0
        frames.append((cam["K"], pose, cam["dist_coeffs"]))
    rows = []
    for (i,j), (p,q) in graph.items():
        errors = []
        for a,b,source,target in ((i,j,p,q),(j,i,q,p)):
            xyz, _ = utils.unproject(source, *frames[a], grounding=False)
            errors.append(np.linalg.norm(utils.project(xyz, *frames[b]) - target, axis=1))
        bidirectional = np.mean(errors,axis=0)
        rows.append(dict(graph=name, frame_a=ids[i], frame_b=ids[j], matches=len(p),
                         mean_px=float(bidirectional.mean()), p90_px=float(np.percentile(bidirectional,90)),
                         forward_px=float(np.mean(errors[0])), reverse_px=float(np.mean(errors[1]))))
    n = sum(r["matches"] for r in rows)
    return rows, dict(matches=n, edges=len(rows), unique_pairs=len({tuple(sorted((r["frame_a"],r["frame_b"]))) for r in rows}),
                      mean_px=sum(r["matches"]*r["mean_px"] for r in rows)/n if n else None)


def metrics(rows):
    if not rows:
        return dict(readings=0, distinct_sites=0, frames=0, mae_px=None, dy_px=None)
    distinct = {(r["frame"],r["label"],r["x"],r["y"]) for r in rows}
    if len(distinct) != len(rows):
        raise ValueError("The aggregate contains repeated paint coordinates.")
    by_frame = defaultdict(list)
    for r in rows:
        by_frame[r["frame"]].append(r)
    def equal_frame(key):
        return float(np.mean([np.mean([r[key] for r in group]) for group in by_frame.values()]))
    return dict(readings=len(rows), distinct_sites=len(distinct), frames=len(by_frame),
                mae_px=equal_frame("error_px"), dy_px=equal_frame("dy_px"),
                signed_px=equal_frame("signed_px"), max_px=max(r["error_px"] for r in rows))


def verify_fit_cache(folder, model, expected):
    """Establish exact membership of measurements in the cache handed to the solver."""
    path=folder/CACHE
    if digest(path)!=model["solver_cache_sha256"]:
        raise ValueError(f"Solver-cache fingerprint mismatch: {folder}")
    actual=np.load(path,allow_pickle=True).item()
    if actual["frame_ids"]!=expected["frame_ids"]:
        raise ValueError("Solver frame order changed.")
    observed,wanted=(cache["estimate_kwargs"] for cache in (actual,expected))
    for key in wanted["gb_matching_dict"]:
        for a,b in zip(observed["gb_matching_dict"][key],wanted["gb_matching_dict"][key],strict=True):
            np.testing.assert_array_equal(a,b)
    for a,b in zip(observed["paired_lines_lst"],wanted["paired_lines_lst"],strict=True):
        assert a.keys()==b.keys()
        for name in a:
            for key in PER_SAMPLE:
                if key in b[name]:
                    np.testing.assert_array_equal(a[name][key],b[name][key])
    loc=observed["loc_matching_dict"]
    assert loc.keys()==wanted["loc_matching_dict"].keys()
    for edge in loc:
        np.testing.assert_array_equal(loc[edge],wanted["loc_matching_dict"][edge])
    if "loc_residual_weights" in expected:
        actual_weights,expected_weights=(s["loc_residual_weights"] for s in (actual,expected))
        assert actual_weights.keys()==expected_weights.keys()
        for edge,value in expected_weights.items():
            np.testing.assert_array_equal(actual_weights[edge],value)
    endpoints=defaultdict(list)
    for (i,j),(p,q) in loc.items():
        endpoints[actual["frame_ids"][i]].append(p)
        endpoints[actual["frame_ids"][j]].append(q)
    return {fid:cKDTree(np.vstack(points)) for fid,points in endpoints.items()}


def score_one(folder, destination, original, held, refs, graphs, source_hashes, training):
    model = json.loads((folder/"model.json").read_text(encoding="utf-8"))
    cams = {int(r["frame_id"]):r for r in np.load(folder/"refined_frames.npy",allow_pickle=True)}
    ids = original["frame_ids"]
    if set(ids) != cams.keys() or len(ids) != 52:
        raise ValueError("Camera frame IDs differ from the 52-frame cache.")
    pitch = ResultPitch.read(model)
    endpoints = verify_fit_cache(folder,model,training)
    kw = original["estimate_kwargs"]
    heldkw = held["estimate_kwargs"]
    arcs, circles_by_frame = {}, {}
    geometry = {}
    for fid, frame in zip(ids,kw["paired_lines_lst"],strict=True):
        circles_by_frame[fid] = {}
        for name, d in frame.items():
            if d.get('3d_circle') is not None:
                circles_by_frame[fid][name] = d['3d_circle']
            else:
                line = np.asarray(d["3d_line"])
                if name in geometry:
                    np.testing.assert_allclose(geometry[name],line)
                geometry[name] = line
    curves, paint = {}, []
    for r in refs[0]:
        fid, label, group = int(r["frame_id"]), r["label"], r["group"]
        key = fid, label
        if key not in curves:
            curves[key] = ProjectedSegment(cams[fid], pitch.segment(geometry[label]))
        xy = [float(r["x"]),float(r["y"])]
        k=ids.index(fid)
        samples = heldkw["paired_lines_lst"][k].get(label,{}).get("2d_pts", [])
        exact = bool(len(samples) and np.any(np.linalg.norm(np.asarray(samples)-xy,axis=1)<1e-5))
        hit = curves[key].nearest(xy)
        dy = hit["y"] - xy[1]
        paint.append(dict(frame=fid, label=label, group=group, x=xy[0], y=xy[1], proj_x=hit["x"], proj_y=hit["y"],
                          error_px=hit["dist_px"], dy_px=dy, signed_px=float(np.copysign(hit["dist_px"],dy)),
                          separated_by_holdout=excluded_label(fid,label), exact_held_fit_sample=exact,
                          endpoint=hit["endpoint"], in_image=hit["in_image"]))
    arc_rows = []
    for r in refs[1]:
        fid,xy=int(r["frame_id"]),[float(r["x"]),float(r["y"])]
        label = r.get('label', 'Middle circle')
        if (fid, label) not in arcs:
            arcs[fid, label] = circle_curve(cams[fid], pitch, label, circles_by_frame[fid], model)
        signed, x,y,_ = arcs[fid, label].nearest(np.array(xy))
        arc_rows.append(dict(frame=fid,label=label,group=r["key"],x=xy[0],y=xy[1],proj_x=x,proj_y=y,
                             error_px=abs(signed),signed_px=signed,dy_px=y-xy[1],
                             eligible=r["eligibility"]=="eligible" and r["clear_both"]=="True"))
    glob, corners = [], []
    for i,fid in enumerate(ids):
        cam,gb=cams[fid],kw["gb_matching_dict"]
        kept = {tuple(p) for p in heldkw["gb_matching_dict"]["pts2d"][i]}
        observed=gb["pts2d"][i]
        xyz_world = pitch.anchors(gb['pts3d'][i], gb['kpidx'][i])
        projected=utils.project(xyz_world,cam["K"],cam["w2c"],cam["dist_coeffs"])
        for kid,xyz,p,q in zip(gb["kpidx"][i].ravel(),xyz_world,observed,projected,strict=True):
            delta=q-p
            glob.append(dict(frame=fid,key_id=int(kid),x=p[0],y=p[1],world_y=xyz[1],
                             error_px=np.linalg.norm(delta),dy_px=delta[1],removed_by_holdout=tuple(p) not in kept))
    for r in refs[2]:
        fid = int(r["frame"])
        c = cams[fid]
        p = np.array([float(r["paint_x"]),float(r["paint_y"])])
        xyz = pitch.corner([float(r["world_x"]),float(r["world_y"]),0.])
        q = utils.project(xyz,c["K"],c["w2c"],c["dist_coeffs"])[0]
        corners.append(dict(frame=fid, marking=r["marking"], x=p[0], y=p[1], error_px=np.linalg.norm(q-p), dy_px=q[1]-p[1]))
    per_frame, graph_rows, graph_summary = [], [], {}
    for name, graph in graphs.items():
        pairs,stats = graph_errors(graph,cams,ids,name)
        graph_rows.extend(pairs)
        graph_summary[name] = stats
    focus = {k:metrics([r for r in paint if r["label"]==NEAR and r["frame"]==39934 and r["group"]==group])
             for k,group in (("target3","manual"),("target_fresh","new_station"))}
    near8 = [r for r in paint if r["label"]==NEAR and r["group"]=="strict" and r["frame"] in OTHER]
    block52 = [r for r in near8 if r["frame"]//1000==52]
    focus.update(near_eight=metrics(near8),near_block52=metrics(block52),
                 near_by_frame={fid:metrics([r for r in near8 if r["frame"]==fid]) for fid in OTHER})
    assert focus["near_eight"]["readings"] == 15 and focus["near_block52"]["readings"] == 7
    boxes = [r for r in paint if r["frame"] in BOX_FRAMES and r["label"]==f'Big rect. {BOX_FRAMES[r["frame"]]} bottom']
    for side in ("left","right"):
        for name,groups in (("primary",{"manual","reserve"}),("strict",{"strict"})):
            subset=[r for r in boxes if BOX_FRAMES[r["frame"]]==side and r["group"] in groups]
            focus[f"box_{side}_{name}"]=metrics(subset)
    focus["box_by_frame"]={f:metrics([r for r in boxes if r["frame"]==f and r["group"] in ("manual","reserve")]) for f in BOX_FRAMES}
    primary = [r for r in arc_rows if r['label']=='Middle circle' and r["group"]=="A1" and r["eligible"]]
    focus["arc_three"]=metrics(primary)
    focus["arc_by_frame"]={f:metrics([r for r in primary if r["frame"]==f]) for f in (8442,39934,151438)}
    assert [len(primary),focus["arc_three"]["frames"]] == [12,3]
    for fid in sorted(ids):
        frame_paint = [r for r in paint if r["frame"]==fid and r["label"]==NEAR]
        source = [r for r in frame_paint if r["group"]!="fit"]
        fitted = [r for r in frame_paint if r["group"]=="fit"]
        g = [r for r in glob if r["frame"]==fid]
        row=dict(frame=fid,camera_focal_px=float(cams[fid]["K"][0,0]),near_source_n=len(source),
                 near_source_mae_px=metrics(source)["mae_px"],near_source_dy_px=metrics(source)["dy_px"],
                 near_cached_fit_samples_n=len(fitted),near_cached_fit_samples_mae_px=metrics(fitted)["mae_px"],
                 global_n=len(g),global_mae_px=float(np.mean([r["error_px"] for r in g])) if g else None)
        for name in graphs:
            pairs=[r for r in graph_rows if r["graph"]==name and fid in (r["frame_a"],r["frame_b"])]
            total=sum(r["matches"] for r in pairs)
            row[name+"_incident_matches"]=total
            row[name+"_mae_px"]=sum(r["mean_px"]*r["matches"] for r in pairs)/total if total else None
        per_frame.append(row)
    def average(rs):
        return dict(points=len(rs),frames=len({r["frame"] for r in rs}),
                    mae_px=float(np.mean([r["error_px"] for r in rs])) if rs else None,
                    dy_px=float(np.mean([r["dy_px"] for r in rs])) if rs else None)
    global_summary={name:average(subset) for name,subset in
                    (("all",glob),("removed",[r for r in glob if r["removed_by_holdout"]]),
                     ("retained",[r for r in glob if not r["removed_by_holdout"]]))}
    straight_summary={}
    cached_samples={}
    for name in (NEAR,*sorted(BOXES)):
        straight_summary[name]={source:metrics([r for r in paint if r["label"]==name and r["group"]==source])
                                for source in ("strict","reserve","manual","new_station","fit")}
        samples=[r for r in paint if r["label"]==name and r["group"]=="fit"]
        cached_samples[name]={s:metrics([r for r in samples if r["exact_held_fit_sample"]==v])
                              for s,v in (("retained_in_spatial_holdout",True),("removed_in_spatial_holdout",False))}
    # Geometry measurements come from the frozen V4 image manifest for every candidate.
    summary = dict(model_folder=str(folder),model_sha256=digest(folder/"model.json"),width_m=pitch.width_m,
                   camera_sha256=digest(folder/"refined_frames.npy"),condition=model.get("condition",folder.name),
                   model_run={k:model.get(k) for k in ("width_mode","near_weight","near_gain","cost","solve_seconds","nfev",
                             "observations","heldout_audit","solver_cache_sha256","match_result","match_sha256")},
                   references=source_hashes,focus=focus,global_anchors=global_summary,sift=graph_summary,
                   corner_summary={key:average([r for r in corners if r["marking"]==key]) for key in sorted({r["marking"] for r in corners})},
                   all52_straight=straight_summary,cached_sample_partition=cached_samples, frames=52)
    for rows in (paint,arc_rows):
        for r in rows:
            tree=endpoints.get(r["frame"])
            r["nearest_actual_training_sift_px"]=float(tree.query([r["x"],r["y"]])[0]) if tree is not None else None
    summary["saved_fit_cache_verified"]=True
    if pitch.version:
        summary.update(length_m=pitch.length_m, pitch_geometry_version=pitch.version)
    destination.mkdir(parents=True,exist_ok=True)
    for name,rows in (("paint",paint),("arcs",arc_rows),("globals",glob),("corners",corners),("matches",graph_rows),("frames",per_frame)):
        write_csv(destination/f"{name}.csv",rows)
    (destination/"score.json").write_text(json.dumps(summary,default=json_default,indent=2,allow_nan=False),encoding="utf-8")
    return summary


def acceptance(candidate, fixed65, fixed68):
    """Compare on identical frozen coordinates with the factors fixed in the protocol."""
    c, f, n = (s["focus"] for s in (candidate,fixed65,fixed68))
    checks = {}
    for key in ("target3","target_fresh"):
        limit = min(f[key]["mae_px"]+1., n[key]["mae_px"]-.8*(n[key]["mae_px"]-f[key]["mae_px"]))
        checks[key] = dict(value=c[key]["mae_px"],ceiling=limit,passed=c[key]["mae_px"]<=limit)
    diffs = {int(fid):vals["mae_px"]-f["near_by_frame"][fid]["mae_px"]
             for fid,vals in c["near_by_frame"].items() if int(fid)//1000==52}
    block_change = c["near_block52"]["mae_px"]-f["near_block52"]["mae_px"]
    bias_change = abs(c["near_block52"]["dy_px"])-abs(f["near_block52"]["dy_px"])
    checks["block52"] = dict(mae_change=block_change,abs_dy_change=bias_change,individual_mae_change=diffs,
                             passed=block_change<=-1. and bias_change<=-1. and sum(d<0 for d in diffs.values())>=3)
    for label, this, ref, nominal, margin in (
        ("box_left",c["box_left_primary"]["mae_px"],f["box_left_primary"]["mae_px"],n["box_left_primary"]["mae_px"],1.),
        ("box_right",c["box_right_primary"]["mae_px"],f["box_right_primary"]["mae_px"],n["box_right_primary"]["mae_px"],1.),
        ("three_arcs",c["arc_three"]["mae_px"],f["arc_three"]["mae_px"],n["arc_three"]["mae_px"],1.),
        ("39934_arc",c["arc_by_frame"]["39934"]["mae_px"],f["arc_by_frame"]["39934"]["mae_px"],n["arc_by_frame"]["39934"]["mae_px"],1.),
        ("anchors",candidate["global_anchors"]["all"]["mae_px"],fixed65["global_anchors"]["all"]["mae_px"],
         fixed68["global_anchors"]["all"]["mae_px"],.25),
        ("common_sift",candidate["sift"]["original"]["mean_px"],fixed65["sift"]["original"]["mean_px"],
         fixed68["sift"]["original"]["mean_px"],.10)):
        checks[label]=dict(value=this,delta_fixed65=this-ref,delta_fixed68=this-nominal,
                           max_delta_px=margin,passed=this<=ref+margin,within_nominal_margin=this<=nominal+margin)
    return dict(passes=all(v["passed"] for v in checks.values()),checks=checks)


def main():
    from analysis.geometry.mount_probe import pin
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",nargs="*",type=Path,help="Scored folders. Default is the whole fit tree.")
    parser.add_argument("--core",type=int,default=30)
    parser.add_argument("--matches",type=Path,default=OUT/"matching/match_result.npy")
    parser.add_argument("--skip-existing",action="store_true")
    args=parser.parse_args()
    pin(args.core)
    cachepath=BASE/CACHE
    original=np.load(cachepath,allow_pickle=True).item()
    frozen=np.load(cachepath,allow_pickle=True).item()
    holdout(frozen)
    refs=(*frozen_refs()[:2],read_csv(DATA/"joint_refine_result_lower_v3/geometry/corner_readings.csv"))
    paths=[cachepath,BASE/"comparison/straight_points.csv",BASE/"comparison/circle_points.csv",
           DATA/"joint_refine_result_lower_v3/geometry/corner_readings.csv"]
    graphs={"original":original["estimate_kwargs"]["loc_matching_dict"]}
    inputs={("old","full"):original,("old","held"):frozen}
    if args.matches.is_file():
        paths.append(args.matches)
        idx={f:i for i,f in enumerate(original["frame_ids"])}
        graph=entry.build_loc_matching_dict(np.load(args.matches,allow_pickle=True),idx)
        novel,new_pairs=match_parts(graph,graphs["original"])
        graphs.update(spatial_all=graph,spatial_novel_observations=novel,spatial_novel_edges=new_pairs)
        for condition in ("full","held"):
            copy=np.load(cachepath,allow_pickle=True).item()
            copy["estimate_kwargs"]["loc_matching_dict"]=graph
            if condition=="held":
                holdout(copy)
            inputs["new",condition]=copy
        removed, _ = match_parts(graph,inputs["new","held"]["estimate_kwargs"]["loc_matching_dict"])
        graphs["spatial_excluded_by_holdout"]=removed
    hashes={str(path):digest(path) for path in paths}
    for folder in args.folders or sorted(p.parent for p in (OUT/"fits").rglob("model.json")):
        tag = folder.parent.name
        prefix=tag.split("_")[0]
        if (prefix,folder.name) not in inputs:
            meta=json.loads((folder/"model.json").read_text())
            path=Path(meta["match_result"])
            assert meta["match_sha256"]==digest(path)
            rows=[r for r in np.load(path,allow_pickle=True) if r["num_matches"]>=meta["min_matches"]]
            idx={f:i for i,f in enumerate(original["frame_ids"])}
            graph=entry.build_loc_matching_dict(rows,idx)
            weights={(idx[r["frame_id_i"]],idx[r["frame_id_j"]]):np.asarray(r["residual_weights"],float)
                     for r in rows}
            for cond in ("full","held"):
                prepared=np.load(cachepath,allow_pickle=True).item()
                prepared["estimate_kwargs"]["loc_matching_dict"]=graph
                prepared["loc_residual_weights"]=weights
                if cond=="held":
                    holdout(prepared)
                inputs[prefix,cond]=prepared
        dest=OUT/"scoring"/tag/folder.name
        scorepath=dest/"score.json"
        if scorepath.is_file() and args.skip_existing:
            prior=json.loads(scorepath.read_text())
            if prior.get("cached_sample_partition") and prior["references"]==hashes and prior["model_sha256"]==digest(folder/"model.json") and prior["camera_sha256"]==digest(folder/"refined_frames.npy"):
                continue
        s=score_one(folder,dest,original,frozen,refs,graphs,hashes,inputs[prefix,folder.name])
        print(tag,folder.name,s["width_m"],{k:round(s["focus"][k]["mae_px"],3) for k in
              ("target3","target_fresh","near_block52","arc_three","box_left_primary","box_right_primary")},flush=True)
    allscores={}
    for path in (OUT/"scoring").glob("*/*/score.json"):
        d=json.loads(path.read_text())
        if d["references"]==hashes:
            allscores[path.parent.parent.name,path.parent.name]=d
    table=[]
    for (tag,condition),s in sorted(allscores.items()):
        f=s["focus"]
        row=dict(tag=tag,condition=condition,width_m=s["width_m"],
                 **{name:f[name]["mae_px"] for name in ("target3","target_fresh","near_block52","near_eight",
                                                        "arc_three","box_left_primary","box_right_primary")},
                 near_block52_dy=f["near_block52"]["dy_px"],global_px=s["global_anchors"]["all"]["mae_px"],
                 common_sift=s["sift"]["original"]["mean_px"],spatial_sift=s["sift"].get("spatial_all",{}).get("mean_px"))
        row.update({f"near_{fid}":f["near_by_frame"][str(fid)]["mae_px"] for fid in OTHER})
        row.update({f"near_dy_{fid}":f["near_by_frame"][str(fid)]["dy_px"] for fid in OTHER})
        row.update({f"arc_{fid}":f["arc_by_frame"][str(fid)]["mae_px"] for fid in (8442,39934,151438)})
        table.append(row)
    if table:
        write_csv(OUT/"scoring/summary.csv",table)
    gates={}
    oldref={}
    for (tag,condition),s in allscores.items():
        prefix=tag.split("_")[0]
        pair=[allscores.get((prefix+"_"+k,condition)) for k in ("fixed65","fixed68")]
        if all(pair) and "fixed" not in tag:
            gates[f"{tag}/{condition}"]=acceptance(s,*pair)
        oldpair=[allscores.get(("old_"+k,condition)) for k in ("fixed65","fixed68")]
        if all(oldpair):
            oldref[f"{tag}/{condition}"]=acceptance(s,*oldpair)
    if gates:
        (OUT/"scoring/gates.json").write_text(json.dumps(gates,indent=2,allow_nan=False),encoding="utf-8")
    if oldref:
        (OUT/"scoring/gates_vs_old.json").write_text(json.dumps(oldref,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
