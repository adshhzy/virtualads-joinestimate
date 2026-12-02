"""Fit global/SIFT first, redetect paint with the result, then jointly refit all parameters."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))

import cv2
import numpy as np
from joinestimate.solver.calibration_cache import CACHE_PATH
from analysis.stages.end_to_end_initialization import ALL_CASES, DATA, SOURCE
from analysis.stages.initialization_study import perturbed, initial_summary
from joinestimate.detection.parallel_paint_detection import TWO_STAGE_DETECTOR, measure_frames, validate_workers
from joint_refine_estimate import load_warmup_data
from joinestimate.solver.shared_pitch_width import file_digest,fit,stage2_problem,write_fit
from joinestimate.solver.stage1_consensus import (GLOBAL_REJECT_1080P, GLOBAL_THRESHOLD_1080P,
                                                 SIFT_THRESHOLD_1080P, reweight_stage1_observations)
from joinestimate.matching.sift_occlusions import frame_occlusions, resolve_mask_dir
from joinestimate.solver.corner_constraints import CORNER_IDS
from joinestimate.sources import TWO_STAGE_SOURCES, freeze_sources
from utils import parse_params

OUT=DATA/'joint_refine_result_two_stage'


def prepare(out, *, partial_jacobian=False, post_stage1_filter=True, estimate_penalty_arc_center_offsets=True):
    for path in (SOURCE/CACHE_PATH, SOURCE/'model.json'):
        if not path.is_file():
            raise FileNotFoundError(path)
    for path in (DATA/'warmup_frames', DATA/'warmup_frames_dir'):
        if not path.is_dir():
            raise NotADirectoryError(path)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    hashes = freeze_sources(PROJECT, out / 'run_record', TWO_STAGE_SOURCES)
    plan=dict(cases=ALL_CASES,source=str(SOURCE.resolve()),data_root=str(DATA.resolve()),
              estimate_penalty_arc_center_offsets=estimate_penalty_arc_center_offsets,
              partial_jacobian=partial_jacobian,post_stage1_filter=post_stage1_filter,
              point_thresholds_1080p=dict(global_threshold_px=GLOBAL_THRESHOLD_1080P,
                                         global_reject_px=GLOBAL_REJECT_1080P, sift_threshold_px=SIFT_THRESHOLD_1080P),
              source_cache_sha256=file_digest(SOURCE/CACHE_PATH),
              source_hashes=hashes,
              detector=TWO_STAGE_DETECTOR,
              stages=['Global points and SIFT only, with original shared PTZ/pitch/lens model and roll regularization.',
                      'Detect and resample all images using the fitted stage1 cameras and fitted pitch dimensions.',
                      'Warm start stage two with paint and the chosen point-weight policy.'],
              timing='compute_total_seconds sums both solves, point filtering and per-frame detector calls. Wall timing separately recorded.')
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
    options = saved['pitch_width_options'].copy()
    options['estimate_penalty_arc_center_offsets'] = stage == 'stage2' and plan.get('estimate_penalty_arc_center_offsets', False)
    if plan.get('partial_jacobian', False):
        options['partial_jacobian'] = True
    saved['pitch_width_options'] = options
    np.save(folder/CACHE_PATH,saved)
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
    kw=saved['estimate_kwargs']
    detect_start=perf_counter()
    raw_frames = load_warmup_data(DATA/'warmup_frames_dir')
    boxes={int(r['index']):r.get('bboxes', r.get('bbox')) for r in raw_frames}
    mask_dir = resolve_mask_dir(DATA/'warmup_frames_dir', saved.get("sift_mask_dir"))
    masks = frame_occlusions(raw_frames, mask_dir)
    jobs=[]
    for i,fid in enumerate(saved['frame_ids']):
        parsed=parse_params(kw['resolution'],cameras[i],tripod,polynomial)
        for a,b in zip(parsed,(Ks[i],poses[i],distort[i]),strict=True):
            np.testing.assert_allclose(a,b,rtol=1.e-12,atol=1.e-10)
        jobs.append((int(fid),*parsed,boxes[fid],masks[fid],masks[fid]))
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
    filtered = saved
    filter_report = {"enabled": False}
    filter_seconds = 0.
    if plan.get("post_stage1_filter", False):
        filter_start = perf_counter()
        # Plans predating paint-based rejection reproduce their original soft-only policy.
        thresholds = plan.get("point_thresholds_1080p", dict(global_threshold_px=25., sift_threshold_px=12.,
                                                             global_reject_px=None))
        reviewed = ()
        if thresholds["global_reject_px"] is not None:
            corners = saved.get("corner_readings") or {}
            reviewed = corners.get("reviewed", ())
            if corners.get("count") and "reviewed" not in corners:
                # Legacy caches recorded a review count and hash but no IDs.
                reviewed = [dict(frame=fid, key_id=k) for fid in saved["frame_ids"] for k in CORNER_IDS]
        filtered, filter_report = reweight_stage1_observations(
            saved, first, report1, **thresholds, paint_marks=marks, reviewed_corners=reviewed,
            occlusion_masks=masks)
        filter_report["enabled"] = True
        filter_seconds = perf_counter() - filter_start
    del raw_frames
    warm=stage2_problem(filtered,first,report1,marks)
    (folder/'sampling.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    verify_absolute_observations(filtered,warm)
    second,report2=solve(folder/'stage2',warm,case,'stage2',plan,
                         dict(stage1_solve_seconds=report1['solve_seconds'],detection_seconds=detection_seconds,
                              detection_wall_seconds=detection_wall_seconds,
                              post_stage1_filter=filter_report,post_stage1_filter_seconds=filter_seconds))
    timing=dict(stage1_solve_seconds=report1['solve_seconds'],detection_seconds=detection_seconds,
                detection_wall_seconds=detection_wall_seconds,stage2_solve_seconds=report2['solve_seconds'],
                post_stage1_filter_seconds=filter_seconds,
                compute_total_seconds=report1['solve_seconds']+filter_seconds+detection_seconds+report2['solve_seconds'],
                stage_wall_seconds=report1['solve_seconds']+filter_seconds+detection_wall_seconds+report2['solve_seconds'],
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
    parser.add_argument('--no-post-stage1-filter',action='store_true',help='prepare: retain original point weights for stage two')
    parser.add_argument('--no-penalty-arc-center-offsets',action='store_true',help='prepare: keep penalty arcs centred on the penalty spots')
    parser.add_argument('--detection-workers',type=int,choices=(1,2,4),help='Number of paint detection workers (default 4).')
    parser.add_argument('--detector-cpus',type=int,nargs='+',help='Optional logical CPU per paint worker, e.g. 2 4 6 8.')
    args=parser.parse_args()
    if args.case=='prepare':
        if args.data_root is not None:
            DATA=args.data_root.resolve()
        if args.prepared_source is not None:
            SOURCE=args.prepared_source.resolve()
        prepare(args.out, partial_jacobian=args.partial_jacobian, post_stage1_filter=not args.no_post_stage1_filter,
                estimate_penalty_arc_center_offsets=not args.no_penalty_arc_center_offsets)
    else:
        if args.data_root is not None or args.prepared_source is not None or args.partial_jacobian or args.no_post_stage1_filter or args.no_penalty_arc_center_offsets:
            parser.error('Set data paths, Jacobian mode and filtering during prepare.')
        plan=json.loads((args.out/'plan.json').read_text(encoding='utf-8'))
        DATA=Path(plan.get('data_root',DATA))
        SOURCE=Path(plan['source'])
        run(args.out,args.case,detection_workers=args.detection_workers,detector_cpus=args.detector_cpus)
