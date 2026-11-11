"""Diagnose lower touchline geometry on the two saved fits, without changing calibration."""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils import parse_params, project, unproject
from analysis.lines.straight_projection_errors import ProjectedSegment, write_csv

GROUPS = ("center_xy", "height", "roll", "pan_tilt", "fovy", "k1_curve")


def state(root):
    with np.load(root / "refined_result.npz") as f:
        tripod = f["tripod_params"].copy()
        polynomial = f["distort_params"].copy()
        cameras = dict(zip(map(int, f["frame_ids"]), f["camera_params"].copy(), strict=True))
    return cameras, tripod, polynomial


def hybrid(old, new, fid, mask, resolution):
    select = [new if mask & (1 << i) else old for i in range(len(GROUPS))]
    a = select[3][0][fid].copy()
    a[0] = select[4][0][fid][0]
    tripod = np.r_[select[0][1][:2], select[1][1][2], select[2][1][3]]
    return parse_params(resolution, a, tripod, select[5][2])


def shapley(values):
    # Average each block's projection change over every order of substitution.
    n = len(GROUPS)
    effects = []
    for j in range(n):
        term = np.zeros_like(values[0])
        for m in range(1 << n):
            if m & (1 << j):
                continue
            k = m.bit_count()
            multiplier = 1 / (n * math.comb(n-1, k))
            term += multiplier * (values[m | (1 << j)]-values[m])
        effects.append(term)
    np.testing.assert_allclose(sum(effects), values[-1]-values[0], atol=1e-9)
    return effects


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["label"], r["source"])].append(r)
    result = []
    for (name, source), g in sorted(groups.items()):
        def val(k):
            return np.array([r[k] for r in g])
        row = dict(label=name, source=source, n=len(g), frames=len({r["frame_id"] for r in g}),
                   endpoint_count=sum(r["endpoint"] for r in g),
                   signed_down_mean_px=val("signed_dy").mean(),
                   signed_ground_mean_m=val("signed_ground_m").mean(),
                   signed_ground_median_m=np.median(val("signed_ground_m")),
                   frame_mean_ground_offset_m=np.mean([np.mean([r["signed_ground_m"] for r in g if r["frame_id"]==fid])
                                                         for fid in sorted({r["frame_id"] for r in g})]),
                   ground_offset_p10_m=np.quantile(val("signed_ground_m"),.1),
                   ground_offset_p90_m=np.quantile(val("signed_ground_m"),.9),
                   fraction_positive_ground=(val("signed_ground_m")>0).mean(),
                   normal_scale_median_px_per_m=np.median(val("normal_scale_px_per_m")),
                   ground_residual_px_factor_median=np.median(val("ground_residual_px_factor")),
                   distance_median_m=np.median(val("range_m")),
                   incidence_median_deg=np.median(val("elevation_deg")),
                   image_y_median=np.median(val("y")),
                   delta_projection_down_mean_px=val("delta_projection_down").mean(),
                   delta_projection_down_median_px=np.median(val("delta_projection_down")),
                   rel_focal_mean=val("df_over_f").mean(),
                   image_radius_median_norm=np.median(val("normalized_radius")))
        for j in GROUPS:
            row[j+"_down_mean_px"] = val(j+"_dy").mean()
            row[j+"_normal_abs_mean_px"]=np.mean(abs(val(j+"_dn")))
        result.append(row)
    return result


def transfer_offset(rows, endpoints, fitted, resolution):
    """Fixed-camera diagnostic: infer a local apparent Y offset on one side, score the opposite side."""
    labels = ("Big rect. left bottom", "Big rect. right bottom")
    output = []
    for train, test in (labels, labels[::-1]):
        training = defaultdict(list)
        for row in rows:
            if row["label"] == train and row["source"] == "paint":
                training[row["frame_id"]].append(row["signed_ground_m"])
        offset = float(np.median([np.median(frame) for frame in training.values()]))
        for row in rows:
            if row["label"] != test or row["source"] != "paint":
                continue
            fid = row["frame_id"]
            assert fid not in training
            K, W, dist = parse_params(resolution, fitted[0][fid], fitted[1], fitted[2])
            camera = dict(K=K, w2c=W, dist_coeffs=dist)
            segment = np.array(endpoints[test])
            xy = np.array([row["x"], row["y"]])
            before = ProjectedSegment(camera, segment).nearest(xy)["dist_px"]
            segment[:,1] += offset
            after = ProjectedSegment(camera, segment).nearest(xy)["dist_px"]
            output.append(dict(train=train, test=test, training_frames=len(training),
                               test_frame=fid, source_sample_index=row["index"], offset_m=offset,
                               reference_distance_px=before, shifted_distance_px=after))
    return output


def run(data):
    v2, normal = data/"joint_refine_result_circle_v2", data/"joint_refine_result_circle_normal"
    out = normal/"lower_line_diagnosis/geometry"
    out.mkdir(parents=True, exist_ok=True)
    with (normal/"straight_line_review/points.csv").open(encoding="utf-8-sig") as f:
        image_rows = list(csv.DictReader(f))
    prob = np.load(normal/"analysis/solver_benchmark/problem.npy", allow_pickle=True).item()
    kwargs = prob["estimate_kwargs"]
    old, new = state(v2), state(normal)
    by_fid = defaultdict(list)
    for r in image_rows:
        by_fid[int(r["frame_id"])].append(r)
    output, endpoints, anchors, width_rows = [], {}, [], []
    for i, fid in enumerate(prob["frame_ids"]):
        marks = kwargs["paired_lines_lst"][i]
        cameras = [hybrid(old, new, int(fid), m, kwargs["resolution"]) for m in range(1 << len(GROUPS))]
        K, W, dist = cameras[-1]
        cc = np.linalg.inv(W)[:3,3]
        gb = kwargs["gb_matching_dict"]
        worlds = gb["pts3d"][i]
        pixels = gb["pts2d"][i]
        sources, valid = unproject(np.asarray(pixels, dtype=np.float64), K, W, dist, grounding=True)
        for y in [-34., -20.16, 20.16, 34.]:
            picks = np.flatnonzero(np.isclose(worlds[:,1], y, rtol=0, atol=1e-5) & valid)
            anchors.extend(dict(frame_id=int(fid), y=y,
                                key_id=int(gb["kpidx"][i][j]), x=float(worlds[j,0]),
                                apparent_dy_m=float(sources[j,1]-y)) for j in picks)
        world_by_y = defaultdict(list)
        for j in np.flatnonzero(valid):
            for y in (-34., 34.):
                if abs(worlds[j,1]-y) < 1e-5:
                    world_by_y[y].append(sources[j,1])
        if len(world_by_y) == 2:
            width_rows.append(dict(frame_id=int(fid), inferred_width_m=float(np.mean(world_by_y[34.])-np.mean(world_by_y[-34.]))))
        details = []
        for r in by_fid[int(fid)]:
            name = r["label"]
            a,b=np.asarray(marks[name]["3d_line"])
            endpoints[name] = [a.tolist(),b.tolist()]
            horizontal = np.isclose(a[1],b[1])
            gnormal = np.array([0.,1.,0.]) if horizontal else np.array([1.,0.,0.])
            for source, pre in (("solver",""),("paint","paint_")):
                if source == "paint" and r["paint_status"]!="supported":
                    continue
                source_pixel = np.array([float(r[pre+"x"]),float(r[pre+"y"])])
                wt = a+(b-a)*float(r[pre+"normal_t"])
                old_wt = a+(b-a)*float(r[pre+"v2_t"])
                nin = np.array([float(r[pre+"normal_nx"]),float(r[pre+"normal_ny"])])
                dr = project(np.array([wt-.001*gnormal,wt+.001*gnormal]), K,W,dist)
                jac = (dr[1]-dr[0])/.002
                if jac @ nin < 0: nin = -nin
                scale = np.dot(jac,nin)
                # At endpoints this is the local implicit supporting curve normal, not total Euclidean distance.
                bp, valid = unproject(source_pixel[None,:], K, W, dist, grounding=True)
                assert valid[0]
                distance = np.linalg.norm(wt-cc)
                row = dict(frame_id=int(fid),label=name,source=source,index=int(r["sample_index"]),
                           x=source_pixel[0],y=source_pixel[1], endpoint=r[pre+"normal_endpoint"]=="True",
                           signed_dy=float(r[pre+"y"])-float(r[pre+"normal_y"]),
                           signed_ground_m=(bp[0]-a)@gnormal,normal_scale_px_per_m=scale,
                           ground_residual_px_factor=8*kwargs["line_points_total_weights"]/scale,
                           range_m=distance, elevation_deg=np.degrees(np.arcsin(abs(wt[2]-cc[2])/distance)),
                           normalized_radius=np.linalg.norm((source_pixel-K[:2,2])/np.diag(K)[:2]),
                           df_over_f=K[0,0]/cameras[0][0][0,0]-1)
                details.append((row,old_wt,nin))
        if not details: continue
        points=np.asarray([w for _,w,_ in details])
        xy=np.stack([project(points,*camera) for camera in cameras])
        effects=shapley(xy)
        for j,(row,w,nin) in enumerate(details):
            delta=xy[-1,j]-xy[0,j]
            row["delta_projection_down"],row["delta_projection_normal"]=delta[1],delta @ nin
            for label,effect in zip(GROUPS,effects):
                row[label+"_dy"],row[label+"_dn"]=effect[j,1],effect[j]@nin
            # Fixed world location vs nearest-distance evaluation: they agree to first order.
            output.append(row)
    write_csv(out/"geometry_points.csv", output)
    all_groups=summary(output)
    write_csv(out/"geometry_by_label.csv",all_groups)
    write_csv(out/"horizontal_anchors.csv",anchors)
    if width_rows: write_csv(out/"paired_touchline_anchor_width.csv",width_rows)
    transfers = transfer_offset(output, endpoints, new, kwargs["resolution"])
    write_csv(out/"opposite_penalty_paint_transfer.csv", transfers)
    info = dict(template_endpoints=endpoints, paired_touchline_apparent_widths=width_rows,
                global_row_anchors={str(y):dict(n=len(rows),frames=len({r["frame_id"] for r in rows}),
                                                median_apparent_dy_m=np.median([r["apparent_dy_m"] for r in rows]))
                                    for y in (-34.,-20.16,20.16,34.)
                                    if (rows:=[r for r in anchors if r["y"]==y])})
    (out/"geometry_info.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    for r in all_groups:
        if r["label"] in ("Side line bottom","Big rect. left bottom","Big rect. right bottom","Middle line","Big rect. right main"):
            print(r["label"],r["source"],"g",round(r["normal_scale_median_px_per_m"],2),
                  "res/px",round(r["ground_residual_px_factor_median"],3),
                  "Y-ground",round(r["signed_ground_mean_m"],3),"dpix",round(r["delta_projection_down_mean_px"],2),
                  "parts",*[round(r[group+"_down_mean_px"],2) for group in GROUPS])
    print(info["global_row_anchors"])
    for train in sorted({r["train"] for r in transfers}):
        test = [r for r in transfers if r["train"] == train]
        print("opposite side transfer", train, test[0]["offset_m"],
              np.mean([r["reference_distance_px"] for r in test]),
              np.mean([r["shifted_distance_px"] for r in test]))
    print(width_rows)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("D:/work_data/virtualAds_data"))
    run(p.parse_args().data)
