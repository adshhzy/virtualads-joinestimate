"""Finite-difference single-frame right-line correction with all shared parameters fixed."""
import csv
import json
import os
import sys
from pathlib import Path
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT))
import numpy as np
from joinestimate.solver.problem import OfflineProblem
from joinestimate.solver.shared_pitch_width import WidthGeometry,local_row_scales
from joinestimate.solver.straight_line_residual import signed_pixel_normal
from utils import parse_params
ROOT=Path('D:/work_data/virtualAds_data')
OUT=ROOT/'two_stage_residual_diagnosis/model_audit'


def run(fid):
    folder=ROOT/'joint_refine_result_two_stage/raw_original/stage2'
    saved=np.load(folder/'analysis/solver_benchmark/problem.npy',allow_pickle=True).item()
    model=json.loads((folder/'model.json').read_text())
    info=json.loads((OUT/'energy_audit.json').read_text())['raw_original']
    p=OfflineProblem(saved)
    g=WidthGeometry(p,model['length_m'],joint_length=True)
    g.set_dimensions(model['width_m'],model['length_m'])
    with np.load(folder/'refined_result.npz') as n:
        camera=n['camera_params'].copy();tripod=n['tripod_params'].copy();lens=n['distort_params'].copy()
    i=saved['frame_ids'].index(fid)
    x=np.r_[camera.ravel(),tripod,lens.ravel()]
    scale=np.ones(len(p.labels))
    scale[p.labels=='local']=local_row_scales(p.kwargs['loc_matching_dict'],saved['loc_residual_weights'])[0]
    with (folder/'near_weights.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):scale[int(row['residual_row'])]=float(row['residual_multiplier'])
    marks=p.kwargs['paired_lines_lst'][i]['Side line right']
    points=marks['2d_pts'];world=marks['3d_line']
    block=next(row for row in info['lines'] if row['frame_id']==fid and row['label']=='Side line right')
    rows=slice(block['start'],block['stop'])
    def pixel(q):
        return signed_pixel_normal(points,world,*parse_params(p.kwargs['resolution'],q,tripod,lens))
    q=camera[i].copy();r0=pixel(q)
    J=np.column_stack([(pixel(q+np.eye(3)[axis]*1e-6)-pixel(q-np.eye(3)[axis]*1e-6))/2e-6 for axis in range(3)])
    u,s,vh=np.linalg.svd(J,full_matrices=False)
    # One physical image line provides two strong location/orientation constraints.
    # Discard weak curvature/zoom information to avoid exploiting a near-null mode.
    keep=s>=s[0]*.01
    d=-(vh[keep].T/s[keep])@(u[:,keep].T@r0)
    baseline=p.residual(x)*scale
    Jall=np.column_stack([(p.residual(x+np.eye(1,len(x),3*i+axis)[0]*1e-6)-p.residual(x-np.eye(1,len(x),3*i+axis)[0]*1e-6))*scale/2e-6 for axis in range(3)])
    h=Jall.T@Jall
    grad=Jall.T@baseline
    A=J.mean(axis=0,keepdims=True)
    b=np.array([-r0.mean()])
    norm=np.sqrt(np.diag(h));hn=h/norm[:,None]/norm[None,:]
    an=A/norm[None,:]
    eqscale=np.linalg.norm(an);an/=eqscale;bn=b/eqscale
    kkt=np.block([[hn,an.T],[an,np.zeros((1,1))]])
    solution=np.linalg.solve(kkt,np.r_[-grad/norm,bn])
    min_energy_step=solution[:3]/norm
    results=[]
    for mode,a,step in [('minimum_angle',a,d) for a in (0.,.25,.5,1.)]+[('minimum_energy_linearization',1.,min_energy_step)]:
        current=x.copy();current[3*i:3*i+3]=q+a*step
        r=p.residual(current)*scale
        native=pixel(q+a*step)
        costs={name:float(.5*r[p.labels==name]@r[p.labels==name]) for name in np.unique(p.labels)}
        delta={name:float(.5*(r[p.labels==name]@r[p.labels==name]-baseline[p.labels==name]@baseline[p.labels==name])) for name in np.unique(p.labels)}
        results.append(dict(mode=mode,fraction=a,camera_delta_deg=np.rad2deg(a*step).tolist(),target_mae_px=float(np.mean(abs(native))),target_signed_px=native.tolist(),
                            target_energy=float(.5*r[rows]@r[rows]),total_energy=float(.5*r@r),block_costs=costs,block_delta=delta,
                            focal_px=float(parse_params(p.kwargs['resolution'],q+a*step,tripod,lens)[0][0,0])))
    return dict(frame_id=fid,target_count=len(points),singular_values=s.tolist(),retained_rank=int(keep.sum()),
                relative_singular_values=(s/s[0]).tolist(),camera_delta_deg=np.rad2deg(d).tolist(),states=results,
                method='Minimum-angle step discards line Jacobian singular values <1% of largest. An alternative minimum_energy_linearization step minimizes the quadratic approximation of the entire original weighted objective subject to zero mean line pixel residual. Shared xyz/roll/lens polynomial/L/W fixed. Actual original energy evaluated nonlinearly. No calibrated output is written.',
                caveat='One line underdetermines a camera. This is a feasibility/sensitivity direction, not a valid calibration or proof of model correctness.')


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    results={str(fid):run(fid) for fid in (8773,151438)}
    (OUT/'right_goal_local_ptz.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2))
