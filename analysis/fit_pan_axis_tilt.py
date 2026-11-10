"""Fit two shared pan-axis tilt angles on exactly the retained stage-two observations."""
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from unittest.mock import patch

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
PROJECT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PROJECT),str(PROJECT/'analysis')]
import numpy as np
import scipy
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix,hstack
import utils
from analysis.calibration_cache import CACHE_PATH
from analysis.solver_benchmark import OfflineProblem,nodal_distortion
from pan_axis_tilt import AxisTiltParser,MODEL_VERSION,axis_rotation,world_camera_angles
from pitch_geometry import LENGTH_BOUNDS,WIDTH_BOUNDS,PITCH_GEOMETRY_VERSION
from shared_pitch_width import SOURCE_FILES,WidthGeometry,local_row_scales,file_digest,write_fit

DATA=Path('D:/work_data/virtualAds_data')
OUT=DATA/'joint_refine_result_axis_tilt'
SOURCE=DATA/'joint_refine_result_two_stage'
CASES=('raw_original','mount_plus')
VARIANTS=('baseline_refit','axis_tilt')


def prepare(out):
    if (out/'plan.json').exists():
        raise FileExistsError(out/'plan.json')
    out.mkdir(parents=True,exist_ok=True)
    sources={}
    names=(*SOURCE_FILES,'pan_axis_tilt.py','analysis/fit_pan_axis_tilt.py')
    hashes={}
    for name in names:
        target=out/'run_record'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(PROJECT/name,target)
        hashes[name]=file_digest(target)
    for case in CASES:
        root=SOURCE/case/'stage2'
        sources[case]=dict(folder=str(root),sha256={name:file_digest(root/name) for name in
                          ('model.json','refined_result.npz','refined_frames.npy',str(CACHE_PATH),'near_weights.csv')})
    plan=dict(cases=CASES,variants=VARIANTS,sources=sources,source_hashes=hashes,
              model=MODEL_VERSION,axis_bounds_deg=[-3.,3.],axis_initial_deg=[0.,0.],
              protocol='Retain all stage2 samples, correspondence coordinates, weights and near reference. Warm start camera, tripod, cubic k1 and shared L/W at actual stage2 output. Add only shared base Exp([rx,ry,0]) rotation, fixed common optical center. No re-detection or new priors. 166-parameter baseline polish controls numerical stopping; 168-parameter challenger.')
    (out/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    print(json.dumps(plan,indent=2),flush=True)


def warm_start(source):
    original=np.load(source/CACHE_PATH,allow_pickle=True).item()
    saved=copy.deepcopy(original)
    with np.load(source/'refined_result.npz') as result:
        kw=saved['estimate_kwargs']
        for key,name in (('camera_params_init','camera_params'),('tripod_params_init','tripod_params'),
                         ('distort_params_init','distort_params')):
            kw[key]=result[name].copy()
        saved['pitch_width_options'].update(width_m=float(result['pitch_width_m']),length_m=float(result['pitch_length_m']))
    return original,saved


def build_problem(saved,source):
    """Mirror the current objective, loading the exact saved residual multipliers."""
    options=saved['pitch_width_options']
    assert options['mode']=='joint' and options['length_mode']=='joint' and options['near_weight']=='strong'
    problem=OfflineProblem(saved)
    geometry=WidthGeometry(problem,options['length_m'],joint_length=True)
    geometry.set_dimensions(options['width_m'],options['length_m'])
    z0,convert,nodes=nodal_distortion(problem)
    core_size=len(z0)
    width_col,length_col=core_size,core_size+1
    z0=np.r_[z0,options['width_m'],options['length_m']]
    pattern=hstack((problem.pattern,csr_matrix(geometry.width_rows[:,None]),csr_matrix(geometry.length_rows[:,None])),format='csr')
    scale=np.ones(len(problem.labels))
    factors,histogram=local_row_scales(problem.kwargs['loc_matching_dict'],saved['loc_residual_weights'])
    scale[problem.labels=='local']=factors
    with (source/'near_weights.csv').open(encoding='utf-8-sig',newline='') as f:
        near_rows=list(csv.DictReader(f))
    for row in near_rows:
        scale[int(row['residual_row'])]=float(row['residual_multiplier'])
    return problem,geometry,z0,convert,nodes,core_size,width_col,length_col,pattern,scale,histogram,near_rows


def fit_case(out,case,variant):
    wall_start=perf_counter()
    plan=json.loads((out/'plan.json').read_text(encoding='utf-8'))
    source=Path(plan['sources'][case]['folder'])
    for name,sha in plan['sources'][case]['sha256'].items():
        assert file_digest(source/name)==sha,(case,name)
    for name,sha in plan['source_hashes'].items():
        assert file_digest(PROJECT/name)==sha,name
    original,saved=warm_start(source)
    before=json.loads((source/'model.json').read_text(encoding='utf-8'))
    values=build_problem(saved,source)
    problem,geometry,z0,convert,nodes,core_size,wcol,lcol,pattern,scale,histogram,near_rows=values
    parser=AxisTiltParser()
    enabled=variant=='axis_tilt'
    if enabled:
        # With one common optical center the common base rotation cancels from
        # all relative-ray SIFT projections. Only world-referenced rows depend
        # directly on these two new shared columns.
        affected=np.isin(problem.labels,('global','straight','arc'))
        pattern=hstack((pattern,csr_matrix(np.repeat(affected[:,None],2,axis=1))),format='csr')
        z0=np.r_[z0,0.,0.]
    lower,upper=np.full(len(z0),-np.inf),np.full(len(z0),np.inf)
    lower[wcol],upper[wcol]=WIDTH_BOUNDS
    lower[lcol],upper[lcol]=LENGTH_BOUNDS
    if enabled:
        lower[-2:],upper[-2:]=plan['axis_bounds_deg'][0],plan['axis_bounds_deg'][1]

    def objective(z):
        parser.set_tilt(z[-2:] if enabled else (0.,0.))
        geometry.set_dimensions(z[wcol],z[lcol])
        return problem.residual(convert(z[:core_size]))*scale

    with patch.object(utils,'parse_params',parser):
        initial=objective(z0)
        initial_cost=float(.5*initial@initial)
        np.testing.assert_allclose(initial_cost,before['cost'],rtol=1e-10,atol=1e-7)
        print(json.dumps(dict(case=case,variant=variant,initial_cost=initial_cost,parameters=len(z0))),flush=True)
        start=perf_counter()
        solution=least_squares(objective,z0,method='trf',jac_sparsity=pattern,tr_solver='lsmr',x_scale='jac',
                               tr_options=dict(atol=1e-10,btol=1e-10,maxiter=500),bounds=(lower,upper),
                               max_nfev=150)
        seconds=perf_counter()-start
        if not solution.success:
            raise RuntimeError(solution.message)
        residual=objective(solution.x)
        np.testing.assert_allclose(residual,solution.fun,rtol=1e-9,atol=1e-7)
        params=convert(solution.x[:core_size])
        cams,tripod,poly,(Ks,Ws,Ds)=problem.cameras_at(params)
        global_mae=problem.metrics(params)['global_reprojection_px']
    angles=solution.x[-2:].copy() if enabled else np.zeros(2)
    report=dict(before)
    report.update(case=case,stage=variant,condition='full',parameter_count=len(z0),
                  pan_axis_model=MODEL_VERSION,pan_axis_tilt_deg=angles.tolist(),
                  pan_axis_unit_world=(axis_rotation(angles)@np.array([0.,0.,1.])).tolist(),
                  pan_axis_tilt_bounds_deg=plan['axis_bounds_deg'] if enabled else None,
                  pan_axis_active_bounds=solution.active_mask[-2:].tolist() if enabled else [0,0],
                  base_rotation_matrix=axis_rotation(angles).tolist(),
                  width_m=float(geometry.width),length_m=float(geometry.length_m),
                  width_start_m=float(saved['pitch_width_options']['width_m']),
                  length_start_m=float(saved['pitch_width_options']['length_m']),
                  width_active_bound=int(solution.active_mask[wcol]),length_active_bound=int(solution.active_mask[lcol]),
                  pitch_geometry_version=PITCH_GEOMETRY_VERSION,tripod_params=tripod.tolist(),distort_params=poly.tolist(),
                  initial_cost=initial_cost,cost=float(.5*residual@residual),
                  block_costs={label:float(.5*residual[problem.labels==label]@residual[problem.labels==label]) for label in np.unique(problem.labels)},
                  near_cost=float(.5*sum(residual[i]**2 for i,*_ in geometry.near_indices)),
                  global_reprojection_px=global_mae,solve_seconds=seconds,nfev=int(solution.nfev),njev=int(solution.njev),
                  optimality=float(solution.optimality),termination=str(solution.message),success=bool(solution.success),
                  residual_count=len(residual),residual_calls=problem.calls,nodal_abscissae=nodes.tolist(),
                  solver_sources_sha256=plan['source_hashes'],source_stage2=str(source),
                  source_model_sha256=plan['sources'][case]['sha256']['model.json'],
                  frozen_observations=True,redetection=False,new_soft_priors=False,numpy=np.__version__,scipy=scipy.__version__)
    folder=out/case/variant
    folder.mkdir(parents=True,exist_ok=False)
    saved.update(pan_axis_model=MODEL_VERSION,pan_axis_tilt_initial_deg=[0.,0.],pan_axis_tilt_fitted_deg=angles,
                 solver_sources_sha256=plan['source_hashes'],source_stage2=str(source))
    (folder/CACHE_PATH).parent.mkdir(parents=True,exist_ok=True)
    np.save(folder/CACHE_PATH,saved)
    report['solver_cache_sha256']=file_digest(folder/CACHE_PATH)
    write_fit(folder,saved,(Ks,Ws,Ds,cams,tripod,poly),report,near_rows)
    # Persist the extension explicitly; a four-element tripod alone cannot
    # reconstruct the new camera. Actual world-to-camera matrices are final.
    with np.load(folder/'refined_result.npz') as n:
        payload={key:n[key].copy() for key in n.files}
    effective=np.array([world_camera_angles(W) for W in Ws])
    payload.update(pan_axis_tilt_deg=angles,pan_axis_model=MODEL_VERSION,world_camera_angles_deg=effective)
    np.savez(folder/'refined_result.npz',**payload)
    frames=np.load(folder/'refined_frames.npy',allow_pickle=True)
    for row,world_angles in zip(frames,effective,strict=True):
        row.update(pan_axis_tilt_deg=angles.copy(),world_camera_angles_deg=world_angles,
                   effective_roll_deg=float(world_angles[2]))
    np.save(folder/'refined_frames.npy',frames)
    np.savez(folder/'optimization_state.npz',initial_z=z0,final_z=solution.x,residual=residual,initial_residual=initial,
             residual_scale=scale,residual_labels=problem.labels,active_mask=solution.active_mask)
    # Ensure the full serialized source observations remain identical, allowing
    # only warm-start parameter arrays and experiment metadata to change.
    from analysis.run_two_stage import verify_absolute_observations
    verify_absolute_observations(original,saved)
    for left,right in zip(original['estimate_kwargs']['paired_lines_lst'],saved['estimate_kwargs']['paired_lines_lst'],strict=True):
        for label in left:
            for key in ('2d_pts','2d_pts_ori','selected_points','paint_sigma_px','independent_span_px','paint_contrast'):
                if key in left[label]: np.testing.assert_array_equal(left[label][key],right[label][key])
    assert original['near_weight_reference']==saved['near_weight_reference']
    assert file_digest(source/'near_weights.csv')==file_digest(folder/'near_weights.csv')
    timing=dict(solve_seconds=seconds,wall_seconds=perf_counter()-wall_start,source_stage2_solve_seconds=before['solve_seconds'],redetection_seconds=0.)
    (folder/'timing.json').write_text(json.dumps(timing,indent=2),encoding='utf-8')
    print(json.dumps(dict(case=case,variant=variant,cost=report['cost'],axis_tilt_deg=angles.tolist(),
                         length_m=report['length_m'],width_m=report['width_m'],nfev=report['nfev'],**timing)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',choices=('prepare',*CASES))
    p.add_argument('--variant',choices=VARIANTS,default='axis_tilt')
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    if args.case=='prepare':prepare(args.out)
    else:fit_case(args.out,args.case,args.variant)
