"""Matched shot-bucket cross-validation of three choices for near horizontal pitch marks."""
import argparse
import csv
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix, vstack
from joinestimate.solver.problem import OfflineProblem, nodal_distortion
from analysis.lines.straight_projection_errors import ProjectedSegment


LABELS = ("Side line bottom", "Big rect. left bottom", "Big rect. right bottom")
# Separate clusters of nearby frame numbers, including consecutive keyframes.
TEST_BUCKETS = ({13, 14, 151}, {52, 60, 152})
MODES = ("original_ground", "confirmed_ground", "confirmed_pixels")
PILOT_MODES = ("original_ground", "pilot_ground", "pilot_pixels")


def confirmed_xy(row):
    return [float(row["paint_x"]), float(row["paint_y"])]


def projected_normals(pixels, frame_indices, ends, matrices, poses, distortion):
    """Signed nearest normal of finite projected segments in the actual one-k1 model."""
    if not len(pixels):
        return np.empty(0)
    pose = np.asarray(poses)[frame_indices]
    xyz = np.einsum("nij,nkj->nki", pose[:,:3,:3], ends) + pose[:,None,:3,3]
    if np.any(xyz[:,:,2] < 1.e-6):
        raise ValueError("Target line crosses the camera plane")
    xy = xyz[:,:,:2] / xyz[:,:,2:]
    first, vector = xy[:,0], xy[:,1] - xy[:,0]
    K = np.asarray(matrices)[frame_indices]
    f = np.stack((K[:,0,0], K[:,1,1]), axis=1)
    center = K[:,:2,2]
    k1 = np.asarray(distortion)[frame_indices,0,None]
    def dot(a,b):
        return np.einsum("ij,ij->i", a,b)[:,None]
    def proj(p):
        return center + f*p*(1+k1*dot(p,p))
    chord = proj(first+vector)-proj(first)
    s = np.clip(dot(pixels-proj(first), chord)/dot(chord,chord),0,1)
    for _ in range(6):
        p = first + s*vector
        gradient = 2*k1*dot(p,vector)
        deriv = f*(vector*(1+k1*dot(p,p)) + p*gradient)
        hess = f*(2*vector*gradient + 2*k1*p*dot(vector,vector))
        delta = proj(p) - pixels
        step = dot(delta,deriv) / (dot(deriv,deriv)+dot(delta,hess))
        s = np.clip(s-np.clip(step,-.25,.25),0,1)
    p = first + s*vector
    deriv = f*(vector*(1+k1*dot(p,p)) + p*2*k1*dot(p,vector))
    normal = np.column_stack((-deriv[:,1],deriv[:,0]))/np.linalg.norm(deriv,axis=1)[:,None]
    return dot(pixels-proj(p),normal).ravel()


def fitted(data, variant, fold, out, double_lines=False, pilot_check=False):
    root = data/"joint_refine_result_circle_normal"
    saved = np.load(root/"analysis/solver_benchmark/problem.npy",allow_pickle=True).item()
    records = list(csv.DictReader((root/"straight_line_review/points.csv").open(encoding="utf-8-sig")))
    selected = defaultdict(list)
    for row in records:
        if row["label"] in LABELS and row["paint_status"] == "supported":
            selected[int(row["frame_id"]),row["label"]].append(row)
    assert sum(map(len,selected.values())) == 31 and len(selected)==16
    training_rows=selected
    evaluation_rows=defaultdict(list, {key: list(rows) for key,rows in selected.items()})
    inputs={}
    if pilot_check:
        source=root/"lower_line_diagnosis/measurement/samples.csv"
        transect_file=root/"lower_line_diagnosis/raw_transects/transects.csv"
        inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (source,transect_file)}
        training_rows=defaultdict(list)
        for r in csv.DictReader(source.open(encoding="utf-8-sig")):
            if r["variant"] == "distorted_paint":
                training_rows[int(r["frame"]),r["label"]].append({"paint_x":r["x"], "paint_y":r["y"],
                    "check_distance":r["new_error_px"]})
        extra_readings=list(csv.DictReader(transect_file.open(encoding="utf-8-sig")))
        for j,r in enumerate(extra_readings):
            evaluation_rows[int(r["frame"]),r["label"]].append({"paint_x":r["x"],"paint_y":r["paint_y"],
                "sample_index":j,"direct":True})
        assert len(extra_readings)==13 and sum(map(len,training_rows.values()))==238
    buckets = (TEST_BUCKETS+({39},) if pilot_check else TEST_BUCKETS)[fold]
    args = saved["estimate_kwargs"].copy()
    ids = list(map(int,saved["frame_ids"]))
    marks, pixels, frames, solids, training_keys, held = [], [], [], [], [], {}
    training_count = 0
    training_by_label=defaultdict(int)
    training_groups=set()
    geometry={}
    for mark_dict in args["paired_lines_lst"]:
        for name in LABELS:
            if name in mark_dict:
                endpoints=mark_dict[name]["3d_line"]
                if name in geometry:
                    np.testing.assert_array_equal(geometry[name],endpoints)
                geometry[name]=endpoints
    for i, (fid, frame) in enumerate(zip(ids,args["paired_lines_lst"],strict=True)):
        group = {}
        observed_geometry=dict(frame)
        if pilot_check:
            for name in LABELS:
                if name not in frame and ((fid,name) in training_rows or (fid,name) in evaluation_rows):
                    observed_geometry[name]={"3d_line":geometry[name],"2d_pts":None}
        for name, mark in observed_geometry.items():
            if name not in LABELS:
                group[name]=mark
                continue
            rows=training_rows.get((fid,name), [])
            if fid//1000 in buckets:
                test=evaluation_rows.get((fid,name),[])
                if test:
                    held[(i,name)]=(mark["3d_line"],test)
                continue
            if variant=="original_ground":
                if mark["2d_pts"] is None:
                    continue
                group[name]=mark
                training_count+=len(mark["2d_pts"])
                training_by_label[name]+=len(mark["2d_pts"])
                training_groups.add((fid,name))
            elif rows:
                values=np.array([confirmed_xy(row) for row in rows])
                training_count+=len(rows)
                training_by_label[name]+=len(rows)
                training_groups.add((fid,name))
                if variant in ("confirmed_ground","pilot_ground"):
                    group[name]={**mark, "2d_pts":values}
                else:
                    pixels.extend(values)
                    frames.extend([i]*len(rows))
                    solids.extend([mark["3d_line"]]*len(rows))
                    training_keys.extend(rows)
        if double_lines:
            # Undistortion inherits its input dtype. The sensitivity run retains the
            # recorded coordinates but removes float32 roundoff in small differences.
            group={name: dict(mark, **{"2d_pts": np.asarray(mark["2d_pts"],dtype=np.float64)})
                   if "circle" not in name else mark for name,mark in group.items()}
        marks.append(group)
    args["paired_lines_lst"]=marks
    problem=OfflineProblem({**saved, "estimate_kwargs":args})
    initial, original, _=nodal_distortion(problem)
    px=np.asarray(pixels,float).reshape(-1,2)
    frame_np=np.asarray(frames,int)
    ends=np.asarray(solids,float).reshape(-1,2,3)
    extra=np.zeros((len(px),len(initial)),bool)
    if len(px):
        extra[:,-8:]=True
        extra[np.arange(len(px))[:,None],3*frame_np[:,None]+np.arange(3)]=True
    pattern=vstack([problem.pattern,csr_matrix(extra)],format="csr")
    def residual(z):
        x=original(z)
        values=problem.residual(x)
        if not len(px):
            return values
        *_, cameras=problem.cameras_at(x)
        return np.r_[values, projected_normals(px,frame_np,ends,*cameras)]
    if len(px):
        final=np.load(root/"refined_result.npz")
        reference=np.concatenate([final[k].ravel() for k in ("camera_params","tripod_params","distort_params")])
        *_, cameras=problem.cameras_at(reference)
        actual=projected_normals(px,frame_np,ends,*cameras)
        if not pilot_check:
            np.testing.assert_allclose(actual,[float(row["paint_normal_normal_px"]) for row in training_keys],atol=1.e-6,rtol=0)
        else:
            # At a physical endpoint normal distance can be smaller than Euclidean distance.
            assert all(abs(a)<=float(r["check_distance"])+1.e-5 for a,r in zip(actual,training_keys,strict=True))
    start=time.perf_counter()
    fit=least_squares(residual,initial,jac_sparsity=pattern,x_scale="jac",
                      tr_solver="lsmr",tr_options=dict(atol=1.e-10,btol=1.e-10,maxiter=500),
                      max_nfev=60,ftol=1.e-8,xtol=1.e-8)
    x=original(fit.x)
    *_, cameras=problem.cameras_at(x)
    point_scores=[]
    for (i,name),(geo,rows) in held.items():
        K,W,dc=(series[i] for series in cameras)
        seg=ProjectedSegment(dict(K=K,w2c=W,dist_coeffs=dc),geo)
        for row in rows:
            score=seg.nearest(confirmed_xy(row))
            point_scores.append(dict(frame=ids[i],label=name,sample_index=int(row["sample_index"]),
                                     source="direct_transect" if row.get("direct") else "previous_31",
                                     px=score["dist_px"],end=score["endpoint"]))
    metrics=problem.metrics(x)
    assert not any(fid//1000 in buckets for fid,_ in training_groups)
    result=dict(fold=fold,mode=variant,held_buckets=sorted(buckets),training_target_points=training_count,
                double_straight_undistortion=double_lines,
                training_by_label=dict(training_by_label),training_frame_marks=len(training_groups),inputs=inputs,
                held_frame_marks=len(held),held_points=len(point_scores),scores=point_scores,
                global_mae=metrics["global_reprojection_px"], sift_mae=metrics["local_rotation_only_px"],
                nfev=fit.nfev,seconds=time.perf_counter()-start,cost=fit.cost,
                status=fit.status,message=fit.message,optimality=fit.optimality)
    if not fit.success:
        raise RuntimeError(result)
    out.mkdir(parents=True,exist_ok=True)
    (out/f"{variant}_fold{fold}.json").write_text(json.dumps(result,indent=2))
    print(variant,fold,fit.status,fit.nfev,len(point_scores),
          np.mean([row["px"] for row in point_scores]), result["seconds"],flush=True)


def summarize_pilot(out):
    report={}
    for mode in PILOT_MODES:
        folds=[json.loads((out/f"{mode}_fold{i}.json").read_text()) for i in range(3)]
        rows=[r for fold in folds for r in fold["scores"]]
        report[mode]={"folds":[{k:f[k] for k in ("fold","training_target_points","training_frame_marks",
                                                    "training_by_label","global_mae","sift_mae")} for f in folds]}
        for source,n in (("previous_31",31),("direct_transect",13)):
            section=[r for r in rows if r["source"]==source]
            assert len(section)==n and len({(r["frame"],r["label"],r["sample_index"]) for r in section})==n
            scores={}
            for label in (*LABELS,"overall"):
                pts=section if label=="overall" else [r for r in section if r["label"]==label]
                groups=defaultdict(list)
                for p in pts:
                    groups[p["frame"],p["label"]].append(p["px"])
                scores[label]={"n":len(pts),"mae_px":np.mean([r["px"] for r in pts]),
                    "equal_frame_mark_mae_px":np.mean([np.mean(e) for e in groups.values()]),
                    "frame_means":{f"{id}/{name}":np.mean(e) for (id,name),e in groups.items()}}
            report[mode][source]=scores
    (out/"summary.json").write_text(json.dumps(report,indent=2))
    for k,rec in report.items():
        print(k,rec["previous_31"]["overall"]["mae_px"],rec["direct_transect"]["overall"]["mae_px"],
              rec["direct_transect"]["overall"]["equal_frame_mark_mae_px"])


def summarize(out):
    report={}
    for mode in MODES:
        folds=[json.loads((out/f"{mode}_fold{i}.json").read_text()) for i in range(2)]
        rows=[r for fold in folds for r in fold["scores"]]
        assert len({(r["frame"],r["label"],r["sample_index"]) for r in rows})==31
        report[mode]={}
        for label in (*LABELS,"overall"):
            subset=rows if label=="overall" else [r for r in rows if r["label"]==label]
            groups=defaultdict(list)
            for r in subset:
                groups[r["frame"],r["label"]].append(r["px"])
            report[mode][label]=dict(n=len(subset),groups=len(groups),mean_px=np.mean([r["px"] for r in subset]),
                                     equal_group_mae_px=np.mean([np.mean(g) for g in groups.values()]))
        report[mode]["mean_fold_global_mae_px"]=np.mean([f["global_mae"] for f in folds])
        report[mode]["mean_fold_sift_mae_px"]=np.mean([f["sift_mae"] for f in folds])
    (out/"summary.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path("D:/work_data/virtualAds_data"))
    parser.add_argument("--mode",choices=(*MODES,"pilot_ground","pilot_pixels","summary"),required=True)
    parser.add_argument("--fold",type=int,choices=(0,1,2))
    parser.add_argument("--double-lines",action="store_true")
    parser.add_argument("--pilot",action="store_true")
    options=parser.parse_args()
    dest=options.data/"joint_refine_result_circle_normal/lower_line_diagnosis/experiment"
    if options.double_lines:
        dest=dest/"numerical_check"
    if options.pilot:
        dest=dest/"pilot_variant"
    if options.mode=="summary":
        (summarize_pilot if options.pilot else summarize)(dest)
    else:
        if options.mode not in (PILOT_MODES if options.pilot else MODES):
            parser.error("Mode incompatibile with selected data")
        fitted(options.data,options.mode,options.fold,dest,options.double_lines,options.pilot)
