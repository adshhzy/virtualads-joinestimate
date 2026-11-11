"""Preselect additional native paint checks, then test the selected mode on unused time intervals."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import cv2
import numpy as np
from scipy.optimize import least_squares
from analysis.lines.lower_line_transects import read_stripe
from analysis.lines.run_lower_refit import TARGETS
from joinestimate.solver.problem import OfflineProblem, nodal_distortion
from analysis.lines.straight_projection_errors import ProjectedSegment

# Selected on the unmarked images, without loading either final camera.
SITES = {(12124,"Big rect. left bottom"):[(45,760),(90,765)],
         (8773,"Big rect. right bottom"):[(1510,949),(1540,946)],
         (48999,"Side line bottom"):[(118,942),(255,951),(765,991)]}


def freeze(data, out):
    rows = []
    for (fid,label),seeds in SITES.items():
        path=data/"warmup_frames"/f"{fid:05d}.png"
        rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        for x,y in seeds:
            scans=np.array([read_stripe(rgb,x+offset,y) for offset in (-3,-1,0,1,3)])
            paint=float(np.median(scans[:,0]))
            spread=float(np.ptp(scans[:,0]))
            methods=abs(paint-float(np.median(scans[:,1])))
            if spread>2 or methods>1:
                raise ValueError(f"Ambiguous paint at {fid}/{x}")
            rows.append(dict(fid=fid,label=label,x=x,y=paint,seed=y,spread_px=spread,
                             method_difference_px=methods,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    blob=json.dumps(rows,indent=2).encode()
    path=out/"reserve_sites.json"
    if path.is_file() and path.read_bytes()!=blob:
        raise ValueError("Existing evaluation pixels differ")
    path.write_bytes(blob)
    print("Frozen image positions:",len(rows),hashlib.sha256(blob).hexdigest())


def fit(root, mode, records):
    saved=np.load(root/"analysis/solver_benchmark/problem.npy",allow_pickle=True).item()
    buckets={r["fid"]//1000 for r in records}
    kw=dict(saved["estimate_kwargs"],lower_residual=mode)
    geometry={k:m["3d_line"] for frame in kw["paired_lines_lst"] for k,m in frame.items() if k in TARGETS}
    kw["paired_lines_lst"]=[{k:m for k,m in frame.items() if k not in TARGETS or fid//1000 not in buckets}
                            for fid,frame in zip(saved["frame_ids"],kw["paired_lines_lst"],strict=True)]
    p=OfflineProblem(dict(saved,estimate_kwargs=kw))
    z0,convert,_=nodal_distortion(p)
    opt=least_squares(lambda z:p.residual(convert(z)),z0,method="trf",jac_sparsity=p.pattern,tr_solver="lsmr",
                      x_scale="jac",max_nfev=150,tr_options=dict(atol=1e-10,btol=1e-10,maxiter=500))
    if not opt.success:
        raise RuntimeError(opt.message)
    K,W,D=p.cameras_at(convert(opt.x))[-1]
    rows=[]
    for r in records:
        i=p.frame_ids.index(r["fid"])
        camera=dict(K=K[i],w2c=W[i],dist_coeffs=D[i])
        d=ProjectedSegment(camera,geometry[r["label"]]).nearest([r["x"],r["y"]])
        rows.append(dict(frame=r["fid"],x=r["x"],label=r["label"],distance_px=d["dist_px"]))
    groups={fid:float(np.mean([r["distance_px"] for r in rows if r["frame"]==fid])) for fid in SITES_FRAMES}
    return dict(mode=mode,source=str(root),held_buckets=sorted(buckets),rows=rows,
                by_frame=groups,equal_frame_mae_px=float(np.mean(list(groups.values()))),
                solver_evaluations=opt.nfev,termination=opt.message)


SITES_FRAMES=sorted({fid for fid,_ in SITES})
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["freeze","test"])
    parser.add_argument("--data",type=Path,default=Path("D:/work_data/virtualAds_data"))
    parser.add_argument("--mode",choices=["ground","weighted_normal","unit_normal"])
    args=parser.parse_args()
    root=args.data/"joint_refine_result_lower_v3"
    out=root/"validation"
    out.mkdir(parents=True,exist_ok=True)
    if args.stage=="freeze":
        freeze(args.data,out)
    else:
        if not args.mode: parser.error("--mode required for reserve test")
        measured=json.loads((out/"reserve_sites.json").read_text())
        previous=fit(args.data/"joint_refine_result_circle_normal","ground",measured)
        current=fit(root,args.mode,measured)
        (out/"reserve_test.json").write_text(json.dumps(dict(previous=previous,current=current),indent=2))
        print("Equal-frame MAE",previous["equal_frame_mae_px"],current["equal_frame_mae_px"])
