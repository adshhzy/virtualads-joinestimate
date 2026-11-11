"""Blocked comparison using exact production lower residuals and the frozen paint locations."""
import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.optimize import least_squares

from analysis.circle.center_circle_metrics import PhysicalCircle
from joinestimate.solver.problem import OfflineProblem, nodal_distortion
from analysis.lines.straight_projection_errors import ProjectedSegment
from joinestimate.solver.lower_line_residual import LOWER_MARKINGS


MODES = ("legacy_ground", "ground", "weighted_normal", "unit_normal")
NEW = "joint_refine_result_lower_v3"
OLD = "joint_refine_result_circle_normal"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def references(data):
    old = data/OLD
    src = {"previous_31":old/"straight_line_review/points.csv",
           "direct_13":old/"lower_line_diagnosis/raw_transects/transects.csv",
           "circle":old/"holdout/arc_manifest.json"}
    readings = []
    for key in ("previous_31", "direct_13"):
        with src[key].open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if r["label"] not in LOWER_MARKINGS or (key=="previous_31" and r["paint_status"]!="supported"):
                    continue
                readings.append(dict(source=key, label=r["label"], frame=int(r.get("frame_id",r.get("frame"))),
                                     xy=[float(r.get("paint_x",r["x"])),float(r["paint_y"])]))
    assert len(readings)==44
    patches = defaultdict(list)
    for r in json.loads(src["circle"].read_text())["records"]:
        if r["accepted"]:
            patches[int(r["frame_id"]),r["key"]].append([r["x"],r["y"]])
    return readings,{k:v for k,v in patches.items() if len(v)>1},{k:digest(p) for k,p in src.items()}


def mean_by_group(rows, group_keys):
    values = defaultdict(list)
    for row in rows:
        values[tuple(row[k] for k in group_keys)].append(row["distance_px"])
    return {"observations":len(rows),"groups":len(values),"point_mean":float(np.mean([r["distance_px"] for r in rows])),
            "equal_group_mean":float(np.mean([np.mean(v) for v in values.values()])),
            "group_means":{"/".join(map(str,k)):float(np.mean(v)) for k,v in values.items()}}


def run(job):
    data, out, mode, fold = job
    cfg = json.loads((out/"protocol.json").read_text())
    buckets = set(cfg["folds_frame_id_floor_div_1000"][fold])
    path = (data/OLD/"analysis/solver_benchmark/problem.npy" if mode=="legacy_ground"
            else data/NEW/"run_record/prepared_problem.npy")
    saved = np.load(path,allow_pickle=True).item()
    args = saved["estimate_kwargs"].copy()
    # All cameras are estimated, including held frame IDs, using their remaining measured constraints.
    ids = list(saved["frame_ids"])
    lines = []
    geometries = {}
    train = defaultdict(int)
    for fid, marks in zip(ids,args["paired_lines_lst"],strict=True):
        current={}
        for label, mark in marks.items():
            if label in LOWER_MARKINGS:
                if label in geometries:
                    np.testing.assert_array_equal(mark["3d_line"],geometries[label])
                geometries[label] = mark["3d_line"]
                if fid//1000 in buckets:
                    continue
                train[label] += len(mark["2d_pts"])
            current[label]=mark
        lines.append(current)
    args["paired_lines_lst"]=lines
    args["lower_residual"]="ground" if mode=="legacy_ground" else mode
    problem=OfflineProblem(dict(frame_ids=ids,estimate_kwargs=args))
    initial, original, _=nodal_distortion(problem)
    start=perf_counter()
    fit=least_squares(lambda z:problem.residual(original(z)),initial,jac_sparsity=problem.pattern,
                      method="trf",x_scale="jac",tr_solver="lsmr",tr_options=dict(atol=1.e-10,btol=1.e-10,maxiter=500),
                      max_nfev=60,ftol=1.e-8,xtol=1.e-8)
    if not fit.success: raise RuntimeError(fit.message)
    params=original(fit.x)
    *_, (Ks, poses, lenses)=problem.cameras_at(params)
    cameras={fid:dict(K=K,w2c=W,dist_coeffs=dist) for fid,K,W,dist in zip(ids,Ks,poses,lenses,strict=True)}
    readings, arcs, ref_hash=references(data)
    scores=[]
    for r in readings:
        if r["frame"]//1000 not in buckets: continue
        seg=ProjectedSegment(cameras[r["frame"]],geometries[r["label"]])
        scores.append(dict(**r,distance_px=seg.nearest(r["xy"])["dist_px"]))
    arc_errors = []
    for (fid,key),sites in arcs.items():
        circle=PhysicalCircle(cameras[fid],np.zeros(3),9.15)
        for point in sites:
            arc_errors.append(dict(frame=fid,key=key,distance_px=abs(circle.nearest(point)[0])))
    assert len(arcs)==3 and len(arc_errors)==12
    metrics=problem.metrics(params)
    report=dict(mode=mode, fold=fold, buckets=sorted(buckets), train=dict(train), seconds=perf_counter()-start,
                nfev=fit.nfev,status=fit.status,optimality=fit.optimality,reference_hashes=ref_hash,cache_sha256=digest(path),
                lower=scores,circle=mean_by_group(arc_errors,("frame","key")),
                global_mae_px=metrics["global_reprojection_px"],sift_mae_px=metrics["local_rotation_only_px"])
    save=out/f"{mode}_fold{fold}.json"
    save.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(mode,fold,round(report["seconds"],1),train,flush=True)


def summarize(out):
    protocol=json.loads((out/"protocol.json").read_text())
    metrics={}
    for mode in MODES:
        folds=[json.loads((out/f"{mode}_fold{i}.json").read_text()) for i in range(3)]
        rows=[r for f in folds for r in f["lower"]]
        entry={}
        for source,n in (("previous_31",31),("direct_13",13)):
            pool=[r for r in rows if r["source"]==source]
            assert len(pool)==n and len({(r["frame"],r["label"],*r["xy"]) for r in pool})==n
            entry[source]={key:mean_by_group(sr,("frame","label")) for key,sr in
                           [("overall",pool)]+[(key,[r for r in pool if r["label"]==key]) for key in sorted(LOWER_MARKINGS)]}
        entry.update(global_mae_px=np.mean([f["global_mae_px"] for f in folds]),
                     sift_mae_px=np.mean([f["sift_mae_px"] for f in folds]),
                     circle_arc_mae_px=np.mean([f["circle"]["equal_group_mean"] for f in folds]),
                     per_fold_training_counts=[f["train"] for f in folds],
                     per_fold_circle_arc_mae=[f["circle"] for f in folds])
        metrics[mode]=entry
    checks={}
    available=[]
    for mode in protocol["candidates"]:
        base=metrics["ground"]; new=metrics[mode]
        diffs={}
        for key in ("direct_13","previous_31"):
            diffs[key]={label:new[key][label]["equal_group_mean"]-base[key][label]["equal_group_mean"]
                        for label in ("overall",*LOWER_MARKINGS)}
        changes=[diffs[key]["overall"] for key in ("direct_13","previous_31")]
        guard={k:new[k]-base[k] for k in ("global_mae_px","sift_mae_px","circle_arc_mae_px")}
        qualifies=(max(changes)<=0 and np.mean(changes)<=-.15 and
                   max(v for group in diffs.values() for name,v in group.items() if name!="overall")<=.5 and
                   guard["global_mae_px"]<=.10 and guard["sift_mae_px"]<=.01 and guard["circle_arc_mae_px"]<=.25)
        checks[mode]=dict(equal_group_differences=diffs, mean_differences=guard,
                          equal_dataset_improvement=-np.mean(changes),eligible=bool(qualifies))
        if qualifies: available.append((np.mean(changes),mode))
    selected=min(available)[1] if available else "ground"
    report=dict(selected_lower_residual=selected,selection_protocol_sha256=digest(out/"protocol.json"),
                comparisons_vs_new_ground=checks,metrics=metrics)
    (out/"selection.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print("Selected",selected,flush=True)
    for name,row in metrics.items():
        print(name,*[round(row[k]["overall"]["equal_group_mean"],4) for k in ("previous_31","direct_13")],
              *[round(row[k],4) for k in ("global_mae_px","sift_mae_px","circle_arc_mae_px")],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("D:/work_data/virtualAds_data"))
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--summarize",action="store_true")
    opt=p.parse_args(); dest=opt.data/NEW/"validation"
    if not opt.summarize:
        jobs=[(opt.data,dest,mode,fold) for mode in opt.modes for fold in range(3)]
        with ProcessPoolExecutor(max_workers=opt.workers) as pool:
            list(pool.map(run,jobs))
    if opt.summarize or all((dest/f"{m}_fold{i}.json").is_file() for m in MODES for i in range(3)):
        summarize(dest)
