"""Fit global/SIFT first, redetect paint with the result, then jointly refit all parameters."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
sys.path.insert(1,str(PROJECT/'analysis'))

import cv2
import numpy as np
from analysis.calibration_cache import CACHE_PATH
from analysis.end_to_end_initialization import ALL_CASES, DATA, SOURCE
from analysis.initialization_study import perturbed, initial_summary
from analysis.parallel_paint_detection import measure_frames, validate_workers
from joint_refine_estimate import load_warmup_data
from shared_pitch_width import SOURCE_FILES,file_digest,fit,frozen_near_rows,write_fit
from utils import parse_params

OUT=DATA/'joint_refine_result_two_stage'


def prepare(out, *, partial_jacobian=False):
    for path in (SOURCE/CACHE_PATH, SOURCE/'model.json'):
        if not path.is_file():
            raise FileNotFoundError(path)
    for path in (DATA/'warmup_frames', DATA/'warmup_frames_dir'):
        if not path.is_dir():
            raise NotADirectoryError(path)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    names=(*SOURCE_FILES,'analysis/initialization_study.py','analysis/end_to_end_initialization.py',
           'analysis/run_two_stage.py','analysis/parallel_paint_detection.py')
    for name in names:
        target=out/'run_record'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(PROJECT/name,target)
    plan=dict(cases=ALL_CASES,source=str(SOURCE.resolve()),data_root=str(DATA.resolve()),
              partial_jacobian=partial_jacobian,source_cache_sha256=file_digest(SOURCE/CACHE_PATH),
              source_hashes={name:file_digest(out/'run_record'/name) for name in names},
              detector=dict(lower_sampling='coherent',line_sample_density=.005,line_min_points=5,
                            line_sample_points_max=12,max_line_bend_ratio=.08),
              stages=['Global points and SIFT only, with original shared PTZ/pitch/lens model and roll regularization.',
                      'Detect and resample all images using the fitted stage1 cameras and fitted pitch dimensions.',
                      'Warm start all 166 parameters and use original global, SIFT, line and circle energy weights.'],
              timing='compute_total_seconds sums stage1 solve, per-frame detector calls and stage2 solve. Wall timing separately recorded.')
    (out/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    print(json.dumps(plan,indent=2),flush=True)


def verify_absolute_observations(original,current):
    left,right=(s['estimate_kwargs'] for s in (original,current))
    assert original['frame_ids']==current['frame_ids']
    for key in left['gb_matching_dict']:
        for a,b in zip(left['gb_matching_dict'][key],right['gb_matching_dict'][key],strict=True):
            np.testing.assert_array_equal(a,b)
    assert left['loc_matching_dict'].keys()==right['loc_matching_dict'].keys()
    for key,pair in left['loc_matching_dict'].items():
        np.testing.assert_array_equal(pair,right['loc_matching_dict'][key])
        np.testing.assert_array_equal(original['loc_residual_weights'][key],current['loc_residual_weights'][key])


def solve(folder,saved,case,stage,plan,extra=None):
    folder.mkdir(parents=True,exist_ok=False)
    (folder/CACHE_PATH).parent.mkdir(parents=True)
    saved['solver_sources_sha256']=plan['source_hashes']
    np.save(folder/CACHE_PATH,saved)
    options = saved['pitch_width_options'].copy()
    if plan.get('partial_jacobian', False):
        options['partial_jacobian'] = True
    fitted,report,rows=fit(saved,**options)
    old=json.loads((SOURCE/'model.json').read_text(encoding='utf-8'))
    kw=saved['estimate_kwargs']
    observations=dict(global_points=sum(map(len,kw['gb_matching_dict']['pts2d'])),sift_pairs=len(kw['loc_matching_dict']),
                      sift_matches=sum(len(p) for p,q in kw['loc_matching_dict'].values()),
                      line_points=sum(len(v['2d_pts']) for marks in kw['paired_lines_lst'] for v in marks.values()))
    report.update(case=case,stage=stage,condition='full',observations=observations,
                  match_sha256=old['match_sha256'],match_result=old['match_result'],
                  solver_cache_sha256=file_digest(folder/CACHE_PATH),solver_sources_sha256=plan['source_hashes'],
                  source_cache_sha256=plan['source_cache_sha256'])
    if extra:
        report.update(extra)
    write_fit(folder,saved,fitted,report,rows)
    print(json.dumps({key:report[key] for key in ('case','stage','length_m','width_m','observations','solve_seconds','nfev')}),flush=True)
    return fitted,report


def run(out,case,*,detection_workers=None,detector_cpus=None):
    start=perf_counter()
    cv2.setNumThreads(1)
    plan=json.loads((out/'plan.json').read_text(encoding='utf-8'))
    if detection_workers is None:
        detection_workers=plan.get('detection_workers',4)
    if detector_cpus is None:
        detector_cpus=plan.get('detector_cpus')
    validate_workers(detection_workers,detector_cpus)
    assert file_digest(SOURCE/CACHE_PATH)==plan['source_cache_sha256']
    original=np.load(SOURCE/CACHE_PATH,allow_pickle=True).item()
    saved=copy.deepcopy(original) if case in ('raw_original','shared_original') else perturbed(original,case)
    folder=out/case
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'initial.json').write_text(json.dumps(initial_summary(saved,original),indent=2),encoding='utf-8')
    saved['estimate_kwargs']['paired_lines_lst']=[{} for fid in saved['frame_ids']]
    saved['near_weight_reference']=[]
    verify_absolute_observations(original,saved)
    first,report1=solve(folder/'stage1',saved,case,'stage1',plan)
    Ks,poses,distort,cameras,tripod,polynomial=first
    warm=copy.deepcopy(saved)
    kw=warm['estimate_kwargs']
    kw['camera_params_init']=np.asarray(cameras).copy()
    kw['tripod_params_init']=np.asarray(tripod).copy()
    kw['distort_params_init']=np.asarray(polynomial).copy()
    warm['pitch_width_options'].update(length_m=report1['length_m'],width_m=report1['width_m'])
    detect_start=perf_counter()
    boxes={int(r['index']):r.get('bboxes') for r in load_warmup_data(DATA/'warmup_frames_dir')}
    jobs=[]
    for i,fid in enumerate(saved['frame_ids']):
        parsed=parse_params(kw['resolution'],cameras[i],tripod,polynomial)
        for a,b in zip(parsed,(Ks[i],poses[i],distort[i]),strict=True):
            np.testing.assert_allclose(a,b,rtol=1.e-12,atol=1.e-10)
        jobs.append((int(fid),*parsed,boxes[fid]))
    marks=[]
    audit=[]
    worker_info={}
    observations=measure_frames(jobs,DATA/'warmup_frames',plan['detector'],report1['width_m'],
                                report1['length_m'],workers=detection_workers,cpus=detector_cpus)
    for i,(current,frame_audit,info) in enumerate(observations):
        marks.append(current)
        audit.append(frame_audit)
        worker_info[info['pid']]=info
        if (i+1)%10==0 or i==len(saved['frame_ids'])-1:
            print(json.dumps(dict(case=case,stage='detect',frames=i+1,points=sum(sum(r['counts'].values()) for r in audit))),flush=True)
    detection_wall_seconds=perf_counter()-detect_start
    detection_seconds=sum(r['detect_seconds'] for r in audit)
    kw['paired_lines_lst']=marks
    warm['near_weight_reference']=frozen_near_rows(warm)
    (folder/'sampling.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    verify_absolute_observations(original,warm)
    second,report2=solve(folder/'stage2',warm,case,'stage2',plan,
                         dict(stage1_solve_seconds=report1['solve_seconds'],detection_seconds=detection_seconds,
                              detection_wall_seconds=detection_wall_seconds))
    timing=dict(stage1_solve_seconds=report1['solve_seconds'],detection_seconds=detection_seconds,
                detection_wall_seconds=detection_wall_seconds,stage2_solve_seconds=report2['solve_seconds'],
                compute_total_seconds=report1['solve_seconds']+detection_seconds+report2['solve_seconds'],
                stage_wall_seconds=report1['solve_seconds']+detection_wall_seconds+report2['solve_seconds'],
                detection_workers=detection_workers,detector_cpus=detector_cpus,
                detection_worker_details=list(worker_info.values()),
                timing_definition='detection_seconds sums individual frame compute times, which overlap in parallel. '
                                  'detection_wall_seconds times the phase including loading, pool startup, transfer and shutdown. '
                                  'compute_total_seconds is summed work; total_wall_seconds is elapsed pipeline time.',
                total_wall_seconds=perf_counter()-start)
    (folder/'timing.json').write_text(json.dumps(timing,indent=2),encoding='utf-8')
    print(json.dumps(dict(case=case,**timing)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',choices=('prepare',*ALL_CASES))
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--data-root',type=Path,help='prepare: directory containing warmup_frames and warmup_frames_dir')
    parser.add_argument('--prepared-source',type=Path,help='prepare: directory containing model.json and the solver input cache')
    parser.add_argument('--partial-jacobian',action='store_true',help='prepare: enable grouped partial numerical differences')
    parser.add_argument('--detection-workers',type=int,choices=(1,2,4),help='Number of paint detection workers (default 4).')
    parser.add_argument('--detector-cpus',type=int,nargs='+',help='Optional logical CPU per paint worker, e.g. 2 4 6 8.')
    args=parser.parse_args()
    if args.case=='prepare':
        if args.data_root is not None:
            DATA=args.data_root.resolve()
        if args.prepared_source is not None:
            SOURCE=args.prepared_source.resolve()
        prepare(args.out, partial_jacobian=args.partial_jacobian)
    else:
        if args.data_root is not None or args.prepared_source is not None or args.partial_jacobian:
            parser.error('Set data paths and Jacobian mode during prepare.')
        plan=json.loads((args.out/'plan.json').read_text(encoding='utf-8'))
        DATA=Path(plan.get('data_root',DATA))
        SOURCE=Path(plan['source'])
        run(args.out,args.case,detection_workers=args.detection_workers,detector_cpus=args.detector_cpus)
