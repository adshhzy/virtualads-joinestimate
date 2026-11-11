"""Compare full-cache SIFT without fresh extraction using the retained two-stage protocol."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
import cv2
import numpy as np
import torch
from match_spatial_frames import run as match_from_files
import analysis.run_two_stage as pipeline
from joinestimate.sources import TWO_STAGE_SOURCES, freeze_sources
from joinestimate.solver.calibration_cache import CACHE_PATH
from analysis.matching.build_hybrid_sift import build as build_hybrid
from joint_refine_estimate import load_sift_graph,load_warmup_data
from joinestimate.solver.shared_pitch_width import file_digest
from joinestimate.matching.sift_occlusions import frame_occlusions,resolve_mask_dir,valid_matches

DATA=Path('D:/work_data/virtualAds_data')
OUT=DATA/'joint_refine_result_cached_sift'
BASE=DATA/'joint_refine_result_two_stage'
ORIGINAL_SOURCE=pipeline.SOURCE
CHECKED=DATA/'joint_refine_result_spatial_width/bbox_checked'
CASES=('raw_original','mount_plus')


def no_fresh_features(*args,**kwargs):
    raise AssertionError('OpenCV SIFT extraction is forbidden in the cached-only experiment.')


def matching(out):
    target=out/'matching/spatial/match_result.npy'
    if target.exists():raise FileExistsError(target)
    args=argparse.Namespace(data_dir=DATA/'warmup_frames_dir',frame_dir=DATA/'warmup_frames',output=target,
                            reference=CHECKED/'spatial/match_result.npy',sift_mask_dir=None,
                            max_per_edge=48,ransac_px=3.,prior_px=80.,no_supplement=True)
    out.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    with patch.object(cv2,'SIFT_create',no_fresh_features):
        match_from_files(args)
    seconds=perf_counter()-start
    records=np.load(target,allow_pickle=True)
    assert all(not np.any(r['native_i']) and not np.any(r['native_j']) for r in records)
    qa=json.loads((target.parent/'spatial_match_qa.json').read_text())
    oldqa=json.loads((CHECKED/'spatial/spatial_match_qa.json').read_text())
    assert qa['feature_pool']['supplementary']==0
    assert qa['feature_pool']['cached']==oldqa['feature_pool']['cached']
    assert qa['evaluated_candidate_pairs']==oldqa['evaluated_candidate_pairs']
    mix_start=perf_counter()
    build_hybrid(CHECKED/'legacy/match_result.npy',target,out/'matching/hybrid',DATA/'warmup_frames_dir')
    mix_seconds=perf_counter()-mix_start
    result=dict(spatial_and_matching_quality_wall_seconds=seconds,hybrid_wall_seconds=mix_seconds,
                total_wall_seconds=perf_counter()-start,new_sift_extraction_calls=0,
                cached_features=qa['feature_pool']['cached'],fresh_features=0,
                candidate_pairs=qa['evaluated_candidate_pairs'],spatial_sha256=file_digest(target),
                hybrid_sha256=file_digest(out/'matching/hybrid/h10.npy'),
                meaning='Spatial time includes cache preparation, LightGlue matching, graph selection and quality report. No new SIFT detection or description executed.')
    (out/'matching/timing.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


def verify_globals_and_initials(before,after):
    assert before['frame_ids']==after['frame_ids']
    for key,value in before['estimate_kwargs']['gb_matching_dict'].items():
        for a,b in zip(value,after['estimate_kwargs']['gb_matching_dict'][key],strict=True):
            np.testing.assert_array_equal(a,b)
    for key in ('camera_params_init','tripod_params_init','distort_params_init'):
        np.testing.assert_array_equal(before['estimate_kwargs'][key],after['estimate_kwargs'][key])
    for key in ('global_points_total_weights','local_points_total_weights','line_points_total_weights','circle_residual',
                'lower_residual','straight_residual','tripod_prior','update_camera_params','update_tripod_params','update_distort_params'):
        np.testing.assert_equal(before['estimate_kwargs'].get(key),after['estimate_kwargs'].get(key))
    assert before['pitch_width_options']==after['pitch_width_options']


def prepare(out):
    if (out/'plan.json').exists() or any((out/case).exists() for case in CASES):raise FileExistsError(out)
    new_match=out/'matching/hybrid/h10.npy'
    if not new_match.is_file():raise FileNotFoundError(new_match)
    original=np.load(ORIGINAL_SOURCE/CACHE_PATH,allow_pickle=True).item()
    saved=copy.deepcopy(original)
    frames=load_warmup_data(DATA/'warmup_frames_dir')
    masks=frame_occlusions(frames,resolve_mask_dir(DATA/'warmup_frames_dir'))
    graph,weights=load_sift_graph(new_match,saved['frame_ids'],masks,10)
    saved['estimate_kwargs']['loc_matching_dict']=graph
    saved['loc_residual_weights']=weights
    verify_globals_and_initials(original,saved)
    root=out/'prepared_source'
    (root/CACHE_PATH).parent.mkdir(parents=True,exist_ok=True)
    saved['cached_sift_provenance']=dict(source_cache_sha256=file_digest(ORIGINAL_SOURCE/CACHE_PATH),
        new_match_sha256=file_digest(new_match),new_feature_extraction=False)
    np.save(root/CACHE_PATH,saved)
    model=json.loads((ORIGINAL_SOURCE/'model.json').read_text())
    model.update(match_result=str(new_match.resolve()),match_sha256=file_digest(new_match))
    (root/'model.json').write_text(json.dumps(model,indent=2),encoding='utf-8')
    old_plan=json.loads((BASE/'plan.json').read_text())
    names = (*TWO_STAGE_SOURCES, 'match_spatial_frames.py', 'joinestimate/matching/match_frames.py', 'joinestimate/matching/match_spatial_frames.py',
             'joinestimate/matching/hybrid.py', 'analysis/matching/spatial_match_quality.py',
             'analysis/matching/build_hybrid_sift.py', 'analysis/matching/spatial_pair_transfer.py',
             'analysis/geometry/geometry_probe_common.py', 'analysis/matching/run_cached_sift.py')
    hashes = freeze_sources(PROJECT, out / 'run_record', names)
    baseline={case:{name:file_digest(BASE/case/'stage2'/name) for name in
                       ('model.json','refined_result.npz','refined_frames.npy',str(CACHE_PATH))} for case in CASES}
    plan=dict(old_plan,cases=CASES,source=str(root.resolve()),source_cache_sha256=file_digest(root/CACHE_PATH),
              source_hashes=hashes,baseline_sha256=baseline,
              original_source=str(ORIGINAL_SOURCE),original_source_cache_sha256=file_digest(ORIGINAL_SOURCE/CACHE_PATH),
              match_result=str(new_match.resolve()),match_sha256=file_digest(new_match),
              protocol='Only disable fresh OpenCV SIFT extraction; recover original full cache and retain original validity, masks, 8x6 per-cell cap30, frame-pair selection, LightGlue and geometry thresholds. Legacy graph at multiplier1, disjoint new cached matches at .1. Same source initial PTZ/tripod/lens/LW and global data. Run original two-stage solve/detect/solve, no global-weight or camera-model changes.')
    (out/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    print(json.dumps(dict(source_cache_sha256=plan['source_cache_sha256'],match_sha256=plan['match_sha256'],
                          edges=len(graph),matches=sum(len(p) for p,q in graph.values()))),flush=True)


def run_case(out,case):
    plan=json.loads((out/'plan.json').read_text())
    for name,sha in plan['source_hashes'].items():assert file_digest(PROJECT/name)==sha,name
    for name,sha in plan['baseline_sha256'][case].items():assert file_digest(BASE/case/'stage2'/name)==sha,name
    pipeline.SOURCE=Path(plan['source'])
    pipeline.run(out,case)
    target=out/case
    with (target/'timing.json').open(encoding='utf-8') as f:timing=json.load(f)
    matching_time=json.loads((out/'matching/timing.json').read_text())
    timing['matching_once_wall_seconds']=matching_time['total_wall_seconds']
    timing['end_to_end_with_matching_wall_seconds']=timing['total_wall_seconds']+matching_time['total_wall_seconds']
    (target/'timing.json').write_text(json.dumps(timing,indent=2),encoding='utf-8')
    for stage in ('stage1','stage2'):
        cache=np.load(target/stage/CACHE_PATH,allow_pickle=True).item()
        initial=np.load(Path(plan['source'])/CACHE_PATH,allow_pickle=True).item()
        pipeline.verify_absolute_observations(initial,cache)
        model=json.loads((target/stage/'model.json').read_text())
        assert model['match_sha256']==plan['match_sha256']
        assert model['parameter_count']==166
    print(json.dumps(dict(case=case,**timing)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('step',choices=('matching','prepare',*CASES))
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    if args.step=='matching':matching(args.out)
    elif args.step=='prepare':prepare(args.out)
    else:run_case(args.out,args.step)
