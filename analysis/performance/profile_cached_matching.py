"""Instrument one isolated cache-only matching replay; do not replace calibration inputs."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
import cv2
import numpy as np
import torch
import match_spatial_frames as spatial_cli
import joinestimate.matching.match_spatial_frames as spatial
import analysis.matching.spatial_match_quality as quality

DATA=Path('D:/work_data/virtualAds_data')
OUT=DATA/'cached_sift_runtime_profile/matching'
OLD=DATA/'joint_refine_result_cached_sift/matching/spatial/match_result.npy'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'spatial/match_result.npy').exists():
        raise FileExistsError(OUT/'spatial/match_result.npy')
    args=argparse.Namespace(data_dir=DATA/'warmup_frames_dir',frame_dir=DATA/'warmup_frames',
        output=OUT/'spatial/match_result.npy',reference=DATA/'joint_refine_result_spatial_width/bbox_checked/spatial/match_result.npy',
        sift_mask_dir=None,max_per_edge=48,ransac_px=3.,prior_px=80.,no_supplement=True)
    seconds=defaultdict(float);calls=defaultdict(int);details=[]
    state={'phase':'main'}
    def sync():
        if torch.cuda.is_available():torch.cuda.synchronize()
    def measure(label,func,phase=None,gpu=False):
        def wrapped(*a,**kw):
            previous=state['phase']
            if phase:state['phase']=phase
            if gpu:sync()
            start=perf_counter()
            try:return func(*a,**kw)
            finally:
                if gpu:sync()
                elapsed=perf_counter()-start
                seconds[label]+=elapsed;calls[label]+=1
                if label in ('feature_pool','lightglue_forward','geometry_verify_pair'):
                    details.append(dict(module=label,index=calls[label],seconds=elapsed,
                                        frame_id=int(a[0]['index']) if label=='feature_pool' else None))
                state['phase']=previous
        return wrapped
    original_read=cv2.imread
    def read_image(*a,**kw):
        label='main_image_read' if state['phase']=='main' else 'quality_image_read_nested'
        return measure(label,original_read)(*a,**kw)
    original_save=np.save
    def save(*a,**kw):
        label='matching_npy_save' if state['phase']=='main' else 'quality_npy_save_nested'
        return measure(label,original_save)(*a,**kw)
    original_class=spatial_cli.LightGlue
    original_forward=original_class.forward
    def initialize(*a,**kw):
        sync();start=perf_counter()
        model=original_class(*a,**kw).eval().to('cuda' if torch.cuda.is_available() else 'cpu')
        sync();seconds['lightglue_initialization']+=perf_counter()-start;calls['lightglue_initialization']+=1
        return model
    def forbidden(*a,**kw):raise AssertionError('Fresh SIFT extraction forbidden')
    methods={
        'load_warmup_data':'data_load',
        'frame_occlusions':'mask_prepare',
        'feature_pool':'feature_pool',
        'overlap_pairs':'candidate_pair_selection',
        'verify_pair':'geometry_verify_pair',
        'clean_match_records':'final_mask_clean',
        'select_graph':'graph_selection',
    }
    from contextlib import ExitStack
    with ExitStack() as scope:
        scope.enter_context(patch.object(cv2,'SIFT_create',forbidden))
        scope.enter_context(patch.object(cv2,'imread',read_image))
        scope.enter_context(patch.object(np,'save',save))
        scope.enter_context(patch.object(spatial_cli,'LightGlue',initialize))
        scope.enter_context(patch.object(original_class,'forward',measure('lightglue_forward',original_forward,gpu=True)))
        for name,label in methods.items():
            module = spatial_cli if name in ('load_warmup_data', 'frame_occlusions') else spatial
            scope.enter_context(patch.object(module, name, measure(label, getattr(module, name),
                                     phase=label if name == 'feature_pool' else None)))
        scope.enter_context(patch.object(quality,'report',measure('matching_quality_report',quality.report,phase='quality')))
        start=perf_counter()
        spatial_cli.run(args)
        sync()
        total=perf_counter()-start
    top=['data_load','mask_prepare','main_image_read','feature_pool','candidate_pair_selection','lightglue_initialization',
         'lightglue_forward','geometry_verify_pair','final_mask_clean','graph_selection','matching_npy_save','matching_quality_report']
    accounted=sum(seconds[label] for label in top)
    records=np.load(args.output,allow_pickle=True)
    old=np.load(OLD,allow_pickle=True)
    new_lookup={(r['frame_id_i'],r['frame_id_j']):r for r in records}
    old_lookup={(r['frame_id_i'],r['frame_id_j']):r for r in old}
    same_keys=set(new_lookup)==set(old_lookup)
    exact_coordinates=same_keys and all(np.array_equal(new_lookup[k]['pts_cur'],old_lookup[k]['pts_cur']) and
                         np.array_equal(new_lookup[k]['pts_nb'],old_lookup[k]['pts_nb']) for k in new_lookup)
    qa=json.loads((args.output.parent/'spatial_match_qa.json').read_text())
    summary=dict(scope='One instrumented replay, same 52 cached inputs, no feature extraction or calibration. Not substituted into published output.',
        total_wall_seconds=total,top_level_seconds={label:seconds[label] for label in top},
        top_level_calls={label:calls[label] for label in top},other_seconds=total-accounted,
        nested_seconds={label:value for label,value in seconds.items() if label not in top},
        nested_calls={label:value for label,value in calls.items() if label not in top},
        disjoint_accounting_note='Top-level categories are disjoint. quality_image_read_nested belongs inside matching_quality_report and is not added again. GPU forward synchronized before and after.',
        production_matching_without_quality_report_seconds=total-seconds['matching_quality_report'],
        repeated_matching_sha256=digest(args.output),original_cached_matching_sha256=digest(OLD),
        matching_hash_identical=digest(args.output)==digest(OLD),edges_identical=same_keys,coordinates_identical=exact_coordinates,
        edges=len(records),matches=sum(r['num_matches'] for r in records),candidate_pairs=qa['evaluated_candidate_pairs'],
        cached_features=qa['feature_pool']['cached'],fresh_features=qa['feature_pool']['supplementary'],
        numpy_version=np.__version__,opencv_threads=cv2.getNumThreads(),torch_threads=torch.get_num_threads(),
        cuda=torch.cuda.is_available(),torch_version=torch.__version__,gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    assert summary['fresh_features']==0
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    with (OUT/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=('module','seconds','calls','fraction_of_total'));writer.writeheader()
        for label in top:
            writer.writerow(dict(module=label,seconds=seconds[label],calls=calls[label],fraction_of_total=seconds[label]/total))
        writer.writerow(dict(module='other',seconds=total-accounted,calls='',fraction_of_total=(total-accounted)/total))
    with (OUT/'call_timings.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=('module','index','seconds','frame_id'));writer.writeheader();writer.writerows(details)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
