"""Redetect from stage2 and jointly refit, retaining the existing camera/pitch and energy model."""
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
from analysis.end_to_end_initialization import DATA
from analysis.run_two_stage import verify_absolute_observations,solve
from joint_refine_estimate import load_warmup_data
from pitch_geometry import segment_world,circle_world
from shared_pitch_width import SOURCE_FILES,file_digest,frozen_near_rows
from soccer_lsd import SoccerLSD
from utils import parse_params

OUT=DATA/'joint_refine_result_third_stage'
PREVIOUS=DATA/'joint_refine_result_two_stage'
CASES=('raw_original','mount_plus')


def prepare(out):
    if (out/'plan.json').exists() or any((out/case).exists() for case in CASES):
        raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    names=(*SOURCE_FILES,'analysis/initialization_study.py','analysis/end_to_end_initialization.py',
           'analysis/run_two_stage.py','analysis/parallel_paint_detection.py','analysis/run_third_stage.py')
    for name in names:
        target=out/'run_record'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(PROJECT/name,target)
    previous_plan=json.loads((PREVIOUS/'plan.json').read_text(encoding='utf-8'))
    sources={case:dict(folder=str(PREVIOUS/case/'stage2'),
                       cache_sha256=file_digest(PREVIOUS/case/'stage2'/CACHE_PATH),
                       model_sha256=file_digest(PREVIOUS/case/'stage2/model.json'),
                       result_sha256=file_digest(PREVIOUS/case/'stage2/refined_result.npz')) for case in CASES}
    plan=dict(cases=CASES,sources=sources,detector=previous_plan['detector'],
              source_hashes={name:file_digest(out/'run_record'/name) for name in names},
              timing='Added compute = fresh detector calls + stage3 solve. Cumulative time sums recorded execution durations, excluding time between tasks.')
    (out/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    print(json.dumps(plan,indent=2),flush=True)


def run(out,case):
    start=perf_counter()
    cv2.setNumThreads(1)
    plan=json.loads((out/'plan.json').read_text(encoding='utf-8'))
    source=Path(plan['sources'][case]['folder'])
    assert file_digest(source/CACHE_PATH)==plan['sources'][case]['cache_sha256']
    assert file_digest(source/'model.json')==plan['sources'][case]['model_sha256']
    assert file_digest(source/'refined_result.npz')==plan['sources'][case]['result_sha256']
    original=np.load(source/CACHE_PATH,allow_pickle=True).item()
    saved=copy.deepcopy(original)
    kw=saved['estimate_kwargs']
    with np.load(source/'refined_result.npz') as params:
        kw['camera_params_init']=params['camera_params'].copy()
        kw['tripod_params_init']=params['tripod_params'].copy()
        kw['distort_params_init']=params['distort_params'].copy()
        saved['pitch_width_options'].update(length_m=float(params['pitch_length_m']),width_m=float(params['pitch_width_m']))
    cameras={int(c['frame_id']):c for c in np.load(source/'refined_frames.npy',allow_pickle=True)}
    folder=out/case
    folder.mkdir(parents=True,exist_ok=False)
    initial=dict(source_stage2=str(source),length_m=saved['pitch_width_options']['length_m'],
                 width_m=saved['pitch_width_options']['width_m'],
                 tripod_xyz_m_and_roll_deg=kw['tripod_params_init'].tolist(),
                 distortion_polynomial=kw['distort_params_init'].tolist())
    (folder/'initial.json').write_text(json.dumps(initial,indent=2),encoding='utf-8')
    detector=SoccerLSD(**plan['detector'])
    nominal_lines=copy.deepcopy(detector.lines_dict_3d)
    nominal_circles=copy.deepcopy(detector.circle_dict_3d)
    length,width=initial['length_m'],initial['width_m']
    detector.lines_dict_3d={name:segment_world(line,width,length) for name,line in nominal_lines.items()}
    detector.circle_dict_3d={name:circle_world(circle,width,length) for name,circle in nominal_circles.items()}
    detect_start=perf_counter()
    records={int(r['index']):r for r in load_warmup_data(DATA/'warmup_frames_dir')}
    marks,audit=[],[]
    for i,fid in enumerate(saved['frame_ids']):
        path=DATA/'warmup_frames'/f'{fid:05d}.png'
        image=cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        parsed=parse_params(kw['resolution'],kw['camera_params_init'][i],kw['tripod_params_init'],kw['distort_params_init'])
        expected=cameras[fid]
        for a,key in zip(parsed,('K','w2c','dist_coeffs'),strict=True):
            np.testing.assert_allclose(a,expected[key],rtol=1.e-12,atol=1.e-10)
        cv2.setRNGSeed(fid)
        np.random.seed(fid)
        t=perf_counter()
        current=detector(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),*parsed,records[fid].get('bboxes'))
        for name,item in current.items():
            item['3d_line']=copy.deepcopy(nominal_lines[name])
            if 'circle' in name:
                item['3d_circle']=copy.deepcopy(nominal_circles[name])
        marks.append(current)
        audit.append(dict(frame_id=fid,detect_seconds=perf_counter()-t,
                          counts={name:len(item['2d_pts']) for name,item in current.items()}))
        if (i+1)%10==0 or i==len(saved['frame_ids'])-1:
            print(json.dumps(dict(case=case,stage='redetect',frames=i+1,points=sum(sum(v['counts'].values()) for v in audit))),flush=True)
    detection_wall_seconds=perf_counter()-detect_start
    detection_seconds=sum(v['detect_seconds'] for v in audit)
    kw['paired_lines_lst']=marks
    saved['near_weight_reference']=frozen_near_rows(saved)
    (folder/'sampling.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    verify_absolute_observations(original,saved)
    run_plan=dict(plan,source_cache_sha256=plan['sources'][case]['cache_sha256'])
    _,report=solve(folder/'stage3',saved,case,'stage3',run_plan,
                   dict(source_stage2=str(source),detection_seconds=detection_seconds,detection_wall_seconds=detection_wall_seconds))
    previous=json.loads((PREVIOUS/case/'timing.json').read_text(encoding='utf-8'))
    added_wall=perf_counter()-start
    added_compute=detection_seconds+report['solve_seconds']
    timing=dict(detection_seconds=detection_seconds,detection_wall_seconds=detection_wall_seconds,
                stage3_solve_seconds=report['solve_seconds'],added_compute_seconds=added_compute,added_wall_seconds=added_wall,
                stage2_cumulative_compute_seconds=previous['compute_total_seconds'],
                stage2_cumulative_wall_seconds=previous['total_wall_seconds'],
                cumulative_compute_seconds=previous['compute_total_seconds']+added_compute,
                cumulative_wall_seconds=previous['total_wall_seconds']+added_wall)
    (folder/'timing.json').write_text(json.dumps(timing,indent=2),encoding='utf-8')
    print(json.dumps(dict(case=case,**timing)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',choices=('prepare',*CASES))
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    if args.case=='prepare':
        prepare(args.out)
    else:
        run(args.out,args.case)
