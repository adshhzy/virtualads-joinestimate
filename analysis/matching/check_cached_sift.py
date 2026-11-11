"""Independent provenance and output checks for the cache-only SIFT experiment."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import sys
from pathlib import Path
import argparse
import csv
import hashlib
import json

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from joinestimate.solver.calibration_cache import CACHE_PATH
from joinestimate.solver.problem import OfflineProblem
from joint_refine_estimate import load_warmup_data
from joinestimate.geometry.pitch_result import ResultPitch
from joinestimate.solver.shared_pitch_width import WidthGeometry,local_row_scales,frozen_near_rows
from joinestimate.matching.sift_occlusions import frame_occlusions,resolve_mask_dir,valid_matches
from soccer_lsd import SoccerLSD
from utils import parse_params

DATA=Path('D:/work_data/virtualAds_data')
OUT=DATA/'joint_refine_result_cached_sift'
BASE=DATA/'joint_refine_result_two_stage'
LEGACY=DATA/'joint_refine_result_spatial_width/bbox_checked/legacy/match_result.npy'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def equal(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:equal(a[key],b[key])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for left,right in zip(a,b,strict=True):equal(left,right)
    else:np.testing.assert_equal(a,b)


def array(value):
    return value.detach().cpu().numpy() if hasattr(value,'detach') else np.asarray(value)


def graph_records(path):
    output={}
    for original in np.load(path,allow_pickle=True):
        if original['num_matches']<10:
            continue
        r=dict(original)
        a,b=int(r['frame_id_i']),int(r['frame_id_j'])
        if a>b:
            a,b=b,a
            r['frame_id_i'],r['frame_id_j']=a,b
            r['pts_cur'],r['pts_nb']=r['pts_nb'],r['pts_cur']
            if 'native_i' in r:r['native_i'],r['native_j']=r['native_j'],r['native_i']
        assert (a,b) not in output
        output[a,b]=r
    return output


def audit_graphs(root,records):
    masks=frame_occlusions(list(records.values()),resolve_mask_dir(DATA/'warmup_frames_dir'))
    trees={fid:cKDTree(array(r.get('loc_feats',r.get('loc_feat'))['keypoints']).reshape(-1,2)) for fid,r in records.items()}
    original=graph_records(LEGACY)
    results={}
    for label,path in (('spatial',root/'matching/spatial/match_result.npy'),('hybrid',root/'matching/hybrid/h10.npy')):
        if not path.is_file():
            results[label]={'pending':str(path)};continue
        graph=graph_records(path)
        maximum=0.;hits=0;native=0;observations=0
        for (a,b),r in graph.items():
            p,q=np.asarray(r['pts_cur']),np.asarray(r['pts_nb'])
            assert len(p)==len(q)==r['num_matches']
            maximum=max(maximum,float(trees[a].query(p)[0].max()),float(trees[b].query(q)[0].max()))
            hits+=int((~valid_matches(p,q,masks[a],masks[b])).sum())
            native+=sum(int(np.asarray(r.get(key,[]),dtype=bool).sum()) for key in ('native_i','native_j'))
            observations+=len(p)
        assert maximum<1.e-4,(label,maximum)
        assert hits==0,(label,hits)
        assert native==0,(label,native)
        entry=dict(edges=len(graph),matches=observations,max_endpoint_distance_to_original_cache_px=maximum,
                   masked_matches=hits,native_endpoints=native,sha256=digest(path))
        if label=='hybrid':
            preserved=0
            counts={}
            for edge,base in original.items():
                assert edge in graph
                r=graph[edge];n=base['num_matches']
                for key in ('pts_cur','pts_nb'):np.testing.assert_array_equal(r[key][:n],base[key])
                np.testing.assert_array_equal(r['residual_weights'][:n],np.ones(n))
                preserved+=n
            for r in graph.values():
                factors=np.asarray(r['residual_weights'])
                for value in np.unique(factors):counts[str(float(value))]=counts.get(str(float(value)),0)+int((factors==value).sum())
            entry.update(legacy_matches_preserved=preserved,residual_multiplier_counts=counts)
        results[label]=entry
    return results


def audit_case(root,case):
    results={}
    old1=np.load(BASE/case/'stage1'/CACHE_PATH,allow_pickle=True).item()
    first_path=root/case/'stage1'
    second_path=root/case/'stage2'
    if not (first_path/'model.json').exists():return {'pending':True}
    first=np.load(first_path/CACHE_PATH,allow_pickle=True).item()
    equal(first['frame_ids'],old1['frame_ids'])
    for key in ('gb_matching_dict','camera_params_init','tripod_params_init','distort_params_init',
                'global_points_total_weights','local_points_total_weights','line_points_total_weights','circle_residual',
                'lower_residual','straight_residual','update_camera_params','update_tripod_params','update_distort_params','tripod_prior'):
        equal(first['estimate_kwargs'].get(key),old1['estimate_kwargs'].get(key))
    equal(first['pitch_width_options'],old1['pitch_width_options'])
    results['stage1_initialization_and_globals_equal_baseline']=True
    equal(first['estimate_kwargs']['paired_lines_lst'],[{} for _ in first['frame_ids']])
    results['stage1_has_no_line_observations']=True
    hybrid=graph_records(root/'matching/hybrid/h10.npy')
    positions={fid:i for i,fid in enumerate(first['frame_ids'])}
    wanted={(positions[a],positions[b]):r for (a,b),r in hybrid.items()}
    for edge,r in wanted.items():
        for target,key in zip(first['estimate_kwargs']['loc_matching_dict'][edge],('pts_cur','pts_nb'),strict=True):np.testing.assert_array_equal(target,r[key])
        np.testing.assert_array_equal(first['loc_residual_weights'][edge],r['residual_weights'])
    assert first['estimate_kwargs']['loc_matching_dict'].keys()==wanted.keys()
    results['new_hybrid_graph_installed_exactly']=True
    stages={}
    nominal=SoccerLSD()
    for stage in ('stage1','stage2'):
        folder=root/case/stage
        if not (folder/'model.json').exists():stages[stage]={'pending':True};continue
        model=json.loads((folder/'model.json').read_text(encoding='utf-8'))
        saved=np.load(folder/CACHE_PATH,allow_pickle=True).item()
        kw=saved['estimate_kwargs']
        assert model['parameter_count']==166
        assert model['match_sha256']==digest(root/'matching/hybrid/h10.npy')
        assert Path(model['match_result']).resolve()==(root/'matching/hybrid/h10.npy').resolve()
        assert model['solver_cache_sha256']==digest(folder/CACHE_PATH)
        equal(kw['gb_matching_dict'],first['estimate_kwargs']['gb_matching_dict'])
        equal(kw['loc_matching_dict'],first['estimate_kwargs']['loc_matching_dict'])
        equal(saved['loc_residual_weights'],first['loc_residual_weights'])
        with np.load(folder/'refined_result.npz') as fitted:
            camera=fitted['camera_params'].copy();tripod=fitted['tripod_params'].copy();poly=fitted['distort_params'].copy()
            pitch=ResultPitch.read(model,fitted)
            xyz=np.concatenate([pitch.anchors(p,ids) for p,ids in zip(kw['gb_matching_dict']['pts3d'],kw['gb_matching_dict']['kpidx'],strict=True)])
            np.testing.assert_allclose(xyz,fitted['gb_world_xyz'],rtol=0,atol=1.e-10)
        frames=np.load(folder/'refined_frames.npy',allow_pickle=True)
        assert len(frames)==52
        maximum=0.
        for i,row in enumerate(frames):
            assert row['frame_id']==saved['frame_ids'][i]
            for actual,key in zip(parse_params(kw['resolution'],camera[i],tripod,poly),('K','w2c','dist_coeffs'),strict=True):
                maximum=max(maximum,float(np.max(abs(actual-row[key]))))
                np.testing.assert_allclose(actual,row[key],rtol=1e-12,atol=1e-10)
        p=OfflineProblem(saved)
        geometry=WidthGeometry(p,model['length_m'],joint_length=True)
        geometry.set_dimensions(model['width_m'],model['length_m'])
        scale=np.ones(len(p.labels))
        scale[p.labels=='local']=local_row_scales(kw['loc_matching_dict'],saved['loc_residual_weights'])[0]
        with (folder/'near_weights.csv').open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):scale[int(row['residual_row'])]=float(row['residual_multiplier'])
        residual=p.residual(np.r_[camera.ravel(),tripod,poly.ravel()])*scale
        cost=float(.5*residual@residual)
        np.testing.assert_allclose(cost,model['cost'],rtol=1e-10,atol=1e-7)
        for marks in kw['paired_lines_lst']:
            for label,mark in marks.items():
                np.testing.assert_array_equal(mark['3d_line'],nominal.lines_dict_3d[label])
                if 'circle' in label:
                    equal(mark['3d_circle'],nominal.circle_dict_3d[label])
        if stage=='stage2':
            with np.load(first_path/'refined_result.npz') as fitted:
                for key,target in (('camera_params','camera_params_init'),('tripod_params','tripod_params_init'),('distort_params','distort_params_init')):
                    np.testing.assert_array_equal(fitted[key],kw[target])
                assert float(fitted['pitch_width_m'])==saved['pitch_width_options']['width_m']
                assert float(fitted['pitch_length_m'])==saved['pitch_width_options']['length_m']
            equal(saved['near_weight_reference'],frozen_near_rows(saved))
            sampling=json.loads((root/case/'sampling.json').read_text(encoding='utf-8'))
            assert len(sampling)==52
            for record,fid,marks in zip(sampling,saved['frame_ids'],kw['paired_lines_lst'],strict=True):
                assert record['frame_id']==fid
                assert record['counts']=={name:len(mark['2d_pts']) for name,mark in marks.items()}
            timing=json.loads((root/case/'timing.json').read_text(encoding='utf-8'))
            first_model=json.loads((first_path/'model.json').read_text(encoding='utf-8'))
            expected_total=first_model['solve_seconds']+sum(record['detect_seconds'] for record in sampling)+model['solve_seconds']
            np.testing.assert_allclose(timing['compute_total_seconds'],expected_total,rtol=0,atol=1e-8)
        stages[stage]=dict(frames=52,parameters=model['parameter_count'],recomputed_cost=cost,
                           saved_cost=model['cost'],max_camera_reconstruction_error=maximum,
                           input_graph_and_globals_verified=True,canonical_geometry_verified=True,
                           final_shared_geometry_verified=True)
        if stage=='stage2':
            stages[stage].update(stage2_initialized_exactly_from_stage1=True,
                                 near_reference_exact_recompute=True,sampling_records_match_saved_stage2=True,
                                 detected_line_points=sum(sum(record['counts'].values()) for record in sampling),
                                 compute_timing_sum_verified=True)
    results['stages']=stages
    results['scope']='Fresh stage2 line samples/near multipliers may differ after stage1; hyperparameters and measurement algorithms remain fixed.'
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    assert (args.out/'plan.json').exists(),'Run only after the root protocol is prepared.'
    plan=json.loads((args.out/'plan.json').read_text(encoding='utf-8'))
    protected=0
    for case,files in plan['baseline_sha256'].items():
        for filename,sha in files.items():
            assert digest(BASE/case/'stage2'/filename)==sha,(case,filename)
            protected+=1
    sources=0
    for filename,sha in plan['source_hashes'].items():
        assert digest(PROJECT/filename)==sha,filename
        assert digest(args.out/'run_record'/filename)==sha,filename
        sources+=1
    cv2.setNumThreads(1)
    records={int(r['index']):r for r in load_warmup_data(DATA/'warmup_frames_dir')}
    results=dict(protected_baseline_file_hashes_checked=protected,experiment_source_hashes_checked=sources,
                 graphs=audit_graphs(args.out,records),cases={case:audit_case(args.out,case) for case in ('raw_original','mount_plus')})
    target=args.out/'independent_checks'
    target.mkdir(parents=True,exist_ok=True)
    (target/'audit.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    import shutil
    shutil.copyfile(Path(__file__),target/Path(__file__).name)
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
