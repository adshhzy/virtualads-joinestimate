"""Compare solver-consumable SIFT graphs on the same camera geometry and image cells."""
import csv
import hashlib
import json

import cv2
import networkx as nx
import numpy as np
import torch

if __package__ and __package__.endswith(".analysis.matching"):
    from ...joinestimate.joint_refine_estimate import find_frame_path
    from ...joinestimate.matching.match_frames import warp_error
    from ...joinestimate.matching.match_spatial_frames import cells, image_size
    from ...joinestimate.utils import project, undistort_2d_points
else:
    from joint_refine_estimate import find_frame_path
    from joinestimate.matching.match_frames import warp_error
    from joinestimate.matching.match_spatial_frames import cells, image_size
    from utils import project, undistort_2d_points


def quantiles(values):
    if not len(values):
        return {}
    return dict(zip(("median", "p90", "p99", "max"), np.percentile(values, [50, 90, 99, 100]).tolist()))


def symmetric_error(H, a, b):
    if H is None or np.linalg.matrix_rank(H) != 3:
        return np.full(len(a), np.nan)
    return np.maximum(warp_error(H, a, b), warp_error(np.linalg.inv(H), b, a))


def score_graph(records, frames, overlap):
    ids = [int(f["index"]) for f in frames]
    pos = {fid: i for i, fid in enumerate(ids)}
    sizes = [image_size(f) for f in frames]
    legacy_points = {}
    for f in frames:
        data = f.get("loc_feats", f.get("loc_feat"))
        points = torch.as_tensor(data["keypoints"], device="cpu").numpy().reshape(-1, 2)
        if "local_features_mask" in data:
            mask = torch.as_tensor(data["local_features_mask"], device="cpu").numpy().ravel().astype(bool)
            points = points[mask]
        legacy_points[int(f["index"])] = {tuple(p) for p in points}
    graph = nx.Graph()
    graph.add_nodes_from(ids)
    endpoints = {fid: [] for fid in ids}
    pairs, err, validation = [], [], []
    native, all_norm = [], []
    recovered = 0
    for r in records:
        a, b = r["frame_id_i"], r["frame_id_j"]
        if len(r["pts_cur"]) < 10:
            continue
        i, j = pos[a], pos[b]
        xy = [np.asarray(r["pts_cur"]), np.asarray(r["pts_nb"])]
        if (i, j) in overlap:
            meta = overlap[i, j]
            oi, oj = meta["field_overlap_i"], meta["field_overlap_j"]
        else:
            meta = overlap[j, i]
            oi, oj = meta["field_overlap_j"], meta["field_overlap_i"]
        u, v = [undistort_2d_points(p, frames[k]["K"], frames[k]["dist_coeffs"]) for p, k in zip(xy, [i, j])]
        full_error = symmetric_error(cv2.findHomography(u, v, 0)[0], u, v)
        # A deterministic fifth of each verified record is not used in this
        # diagnostic refit. All points already passed the matching RANSAC first.
        rng = np.random.default_rng([a, b, 2026])
        order = rng.permutation(len(u))
        test, fit = np.split(order, [max(2, round(.2*len(u)))])
        cv_error = symmetric_error(cv2.findHomography(u[fit], v[fit], 0)[0], u[test], v[test])
        err.extend(full_error[np.isfinite(full_error)])
        validation.extend(cv_error[np.isfinite(cv_error)])
        graph.add_edge(a, b)
        endpoints[a].append(xy[0])
        endpoints[b].append(xy[1])
        for coords, idx in zip(xy, (i, j)):
            all_norm.append(coords/sizes[idx])
        if "native_i" in r:
            native.extend(np.r_[r["native_i"], r["native_j"]])
            for fid, points, fresh in zip((a, b), xy, (r["native_i"], r["native_j"])):
                recovered += sum(tuple(p) not in legacy_points[fid] for p in points[~fresh])
        pairs.append(dict(frame_id_i=a, frame_id_j=b, n=len(u), angle_deg=meta["look_angle_deg"], overlap_i=oi,
                          overlap_j=oj, field_iou=meta["field_iou"], partial=int(meta["partial"]),
                          cells_i=len(np.unique(cells(xy[0], sizes[i]))), cells_j=len(np.unique(cells(xy[1], sizes[j]))),
                          symmetric_refit_median=float(np.median(full_error)),
                          post_selection_holdout_median=float(np.median(cv_error))))
    rows = []
    for fid, endpoints_ in endpoints.items():
        xy = np.unique(np.concatenate(endpoints_), axis=0) if endpoints_ else np.empty((0,2))
        z = xy/sizes[pos[fid]]
        outer = ((z < .2) | (z > .8)).any(1)
        rows.append(dict(frame_id=fid, degree=graph.degree(fid), unique_endpoints=len(xy),
                         cells_8x6=len(np.unique(cells(xy, sizes[pos[fid]]))),
                         outside_center60=int(outer.sum()), outside_center60_fraction=float(outer.mean()) if len(z) else 0.))
    norm = np.concatenate(all_norm)
    partial = [p for p in pairs if p["partial"]]
    unique = sum(r["unique_endpoints"] for r in rows)
    stats = dict(edges=len(pairs), observations=sum(p["n"] for p in pairs), covered_frames=int(sum(graph.degree(k)>0 for k in graph)),
                 component_sizes=sorted(map(len, nx.connected_components(graph)), reverse=True), unique_frame_endpoints=unique,
                 unique_outer_count=sum(r["outside_center60"] for r in rows),
                 unique_outer_fraction=sum(r["outside_center60"] for r in rows)/unique,
                 observation_endpoint_outer_fraction=float(((norm < .2)|(norm > .8)).any(1).mean()),
                 left_20pct_fraction=float((norm[:,0]<.2).mean()), right_20pct_fraction=float((norm[:,0]>.8).mean()),
                 bottom_20pct_fraction=float((norm[:,1]>.8).mean()), top_20pct_fraction=float((norm[:,1]<.2).mean()),
                 frames_with_peripheral_endpoint=sum(r["outside_center60"]>0 for r in rows),
                 median_unique_cells_per_frame=float(np.median([r["cells_8x6"] for r in rows])),
                 partial_edges=len(partial), partial_observations=sum(p["n"] for p in partial),
                 above_5_degree_edges=sum(p["angle_deg"]>5 for p in pairs),
                 above_10_degree_edges=sum(p["angle_deg"]>10 for p in pairs),
                 angle_degrees=quantiles([p["angle_deg"] for p in pairs]),
                 symmetric_refit_px=quantiles(err), post_selection_holdout_symmetric_px=quantiles(validation),
                 cached_recovered_endpoints=int(recovered), native_detected_endpoints=int(sum(native)),
                 native_endpoint_fraction=float(np.mean(native)) if native else 0.)
    return stats, rows, pairs, endpoints


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def patch_agreement(records, frames, images):
    """Check observed grayscale patches against an adjacent turf patch in the very same frame."""
    axis = np.arange(-12, 13, 3)
    offsets = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    center = len(offsets) // 2
    true_scores, controls, partial = [], [], []

    def samples(im, grid):
        return cv2.remap(im, grid[:, :, 0].astype(np.float32), grid[:, :, 1].astype(np.float32),
                         cv2.INTER_LINEAR).astype(np.float64)

    def normalize(patches):
        centered = patches - patches.mean(axis=1, keepdims=True)
        return centered / np.maximum(1e-6, np.linalg.norm(centered, axis=1, keepdims=True))

    for r in records:
        if r["num_matches"] < 10:
            continue
        a, b = r["frame_id_i"], r["frame_id_j"]
        f0, f1 = frames[a], frames[b]
        grid = r["pts_cur"][:, None, :] + offsets
        uv = undistort_2d_points(grid.reshape(-1, 2), f0["K"], f0["dist_coeffs"])
        rays = np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(f0["K"]).T @ f0["w2c"][:3, :3]
        target_rot = f1["w2c"].copy()
        target_rot[:3, 3] = 0
        warped = project(rays, f1["K"], target_rot, f1["dist_coeffs"]).reshape(grid.shape)
        # Initial camera geometry determines only the patch shape. The measured
        # keypoints themselves determine the two centers and do not move here.
        warped += r["pts_nb"][:, None, :] - warped[:, center:center+1, :]
        shift = np.array([25., 0.])
        size0 = np.array(images[a].shape[::-1]) - 1
        size1 = np.array(images[b].shape[::-1]) - 1
        inside = ((grid.min(1) >= 0) & (grid.max(1) <= size0) &
                  (warped.min(1) >= 0) & (warped.max(1) + shift <= size1)).all(1)
        if not inside.any():
            continue
        x = samples(images[a], grid[inside])
        y = samples(images[b], warped[inside])
        c = samples(images[b], warped[inside] + shift)
        visible = (x.std(1) > 1) & (y.std(1) > 1) & (c.std(1) > 1)
        x, y, c = (normalize(p[visible]) for p in (x, y, c))
        true_scores.extend((x*y).sum(1))
        controls.extend((x*c).sum(1))
        partial.extend([bool(r.get("partial"))] * len(x))
    true_scores, controls = np.asarray(true_scores), np.asarray(controls)
    out = {}
    for label, mask in [("all", np.ones(len(true_scores), bool)), ("partial", np.asarray(partial, bool))]:
        if mask.any():
            out[label] = dict(evaluated=int(mask.sum()), median_ncc=float(np.median(true_scores[mask])),
                              shifted_median_ncc=float(np.median(controls[mask])),
                              fraction_beating_shifted=float((true_scores[mask] > controls[mask]).mean()))
    return out


def examples(frames, by_id, selected, old_pts, new_pts, frame_dir, out):
    # Display three geometrically separated views that genuinely share measured pitch.
    partial = [r for r in selected if r["partial"]]
    if not partial:
        return
    targets = (.25, .45, .65)
    chosen, used = [], set()
    for target in targets:
        def merit(r):
            used_count = sum(i in used for i in [r["frame_id_i"], r["frame_id_j"]])
            return (used_count, abs(target-r["field_iou"]) + max(0, 30-r["num_matches"])/100, -r["cell_support"])
        r = min((r for r in partial if not any(r is prior for prior in chosen)), key=merit, default=None)
        if r is not None:
            chosen.append(r)
            used.update([r["frame_id_i"], r["frame_id_j"]])
    output, coverage = [], []
    for r in chosen:
        a,b = r["frame_id_i"], r["frame_id_j"]
        tiles = []
        for fid in [a,b]:
            im = cv2.imread(find_frame_path(frame_dir, fid))
            tiles.append(cv2.resize(im, (720,405)))
        board = np.concatenate(tiles,axis=1)
        scale0, scale1 = (np.array([720, 405]) / image_size(frames[by_id[fid]]) for fid in (a, b))
        for k, (u, v) in enumerate(zip(r["pts_cur"], r["pts_nb"])):
            p0 = tuple(np.rint(u * scale0).astype(int))
            p1 = tuple(np.rint(v * scale1).astype(int) + [720, 0])
            color = cv2.applyColorMap(np.uint8([[[int((k*97)%255)]]]), cv2.COLORMAP_TURBO)[0,0].tolist()
            for p in [p0, p1]:
                cv2.circle(board,p,4,(8,8,8),2,cv2.LINE_AA)
                cv2.circle(board,p,3,color,1,cv2.LINE_AA)
            if k % max(1,r["num_matches"]//8)==0:
                cv2.line(board,p0,p1,color,1,cv2.LINE_AA)
        label = (f"{a}   /   {b}      {r['look_angle_deg']:.1f} deg      visible turf shared "
                 f"{r['field_overlap_i']:.0%} / {r['field_overlap_j']:.0%}      {r['num_matches']} verified points")
        strip=np.zeros((37,1440,3),np.uint8)
        cv2.putText(strip,label,(12,25),cv2.FONT_HERSHEY_SIMPLEX,.64,(242,242,242),1,cv2.LINE_AA)
        output.extend([strip,board])
        im = cv2.imread(find_frame_path(frame_dir, a))
        h,w=im.shape[:2]
        for records,label in [(old_pts,"Original"),(new_pts,"Spatial")]:
            canvas=cv2.resize(im,(720,405))
            xy=np.unique(np.concatenate(records[a]),axis=0) if records[a] else np.empty((0,2))
            for x,y in xy:
                p=(int(round(x/w*720)),int(round(y/h*405)))
                cv2.circle(canvas,p,2,(12,12,12),2,cv2.LINE_AA)
                cv2.circle(canvas,p,2,(255,255,15),1,cv2.LINE_AA)
            cv2.rectangle(canvas,(144,81),(576,324),(184,184,184),1,cv2.LINE_AA)
            cv2.rectangle(canvas,(0,0),(720,30),(18,18,18),-1)
            cv2.putText(canvas,f"{a}  |  {label}  |  {len(xy)} distinct endpoints",(8,21),cv2.FONT_HERSHEY_SIMPLEX,.57,(255,255,255),1,cv2.LINE_AA)
            tiles.append(canvas)
        coverage.append(np.concatenate(tiles[-2:],axis=1))
    cv2.imwrite(str(out/"wide_pair_examples.jpg"),np.concatenate(output),[cv2.IMWRITE_JPEG_QUALITY,91])
    cv2.imwrite(str(out/"endpoint_examples.jpg"),np.concatenate(coverage),[cv2.IMWRITE_JPEG_QUALITY,91])


def report(frames, selected, overlap, args, feature_stats, n_candidates, n_verified):
    old = np.load(args.reference, allow_pickle=True)
    baseline = score_graph(old, frames, overlap)
    spatial = score_graph(selected, frames, overlap)
    by_id = {f["index"]: f for f in frames}
    images = {fid: cv2.imread(find_frame_path(args.frame_dir, fid), cv2.IMREAD_GRAYSCALE) for fid in by_id}
    baseline[0]["photometric_patch_check"] = patch_agreement(old, by_id, images)
    spatial[0]["photometric_patch_check"] = patch_agreement(selected, by_id, images)
    out = args.output.parent
    for label, result in [("reference",baseline),("spatial",spatial)]:
        write_rows(out/f"{label}_frame_coverage.csv",result[1])
        write_rows(out/f"{label}_edge_quality.csv",result[2])
    write_rows(out/"sift_feature_pool.csv",feature_stats)
    oldkeys = {(min(r["frame_id_i"],r["frame_id_j"]),max(r["frame_id_i"],r["frame_id_j"])) for r in old if r["num_matches"]>=10}
    novel = [r for r in selected if (r["frame_id_i"],r["frame_id_j"]) not in oldkeys]
    report = dict(reference_file=str(args.reference), spatial_file=str(args.output), evaluated_candidate_pairs=n_candidates,
                  spatial_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
                  geometrically_verified_candidate_pairs=n_verified, selected_new_edges=len(novel),
                  observations_on_new_edges=sum(r["num_matches"] for r in novel),
                  thresholds=dict(min_matches=10, min_cells_per_end=4, min_hull_fraction=.007,
                                  min_feature_spacing_px=8, symmetric_prior_px=args.prior_px,
                                  symmetric_ransac_px=args.ransac_px, max_per_edge=args.max_per_edge),
                  feature_pool=dict(cached=sum(r["cached"] for r in feature_stats), supplementary=sum(r["supplemented"] for r in feature_stats),
                                    eligible_cells=sum(r["eligible_cells"] for r in feature_stats),
                                    sparse_cells_before=sum(r["sparse_cells_before"] for r in feature_stats),
                                    covered_after=sum(r["covered_after"] for r in feature_stats)),
                  definitions=dict(partial="1 m equal-area pitch samples; overlap 10%-90% of each view's visible pitch and optical axes >=3 degrees apart.",
                                   outside_center60="x or y outside [0.20, 0.80] in normalized original image, endpoints deduplicated per frame unless marked.",
                                   geometric_transfer="Maximum of forward/backward homography transfer distances in undistorted pixels; both graphs refit with identical method.",
                                   photometric_patch_check="Grayscale ZNCC on a 9x9 sample lattice in a 25px patch centered at observed points under the raw camera's local rotation/zoom. Compare the same image 25px right of the true mate, using only non-flat and fully visible patches. These scores do not select any matches.",
                                   post_selection_holdout="Random deterministic 20% of already accepted matches per pair, scored on a diagnostic homography fitted to the remaining 80%. Not independent of initial geometric selection."),
                  reference=baseline[0], spatial=spatial[0])
    (out/"spatial_match_qa.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    examples(frames,{int(f["index"]):i for i,f in enumerate(frames)},selected,baseline[3],spatial[3],args.frame_dir,out)
