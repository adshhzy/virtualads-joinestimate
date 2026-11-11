"""Compare cache-only SIFT against the retained two-stage fit on common evidence."""
import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
import cv2
import networkx as nx
import numpy as np
import analysis.geometry.score_joint_dimensions as scoring
from joinestimate.solver.calibration_cache import CACHE_PATH
from analysis.geometry.score_axis_tilt import (auxiliary_global_groups,extra_paint_score,frozen_extra_sites,
    global_curve_normal_score,per_frame_markings,recursive_equal,reserve_clearances,
    sift_spatial_score,stat,world_orientation_changes)
from analysis.stages.score_initialization import line_metrics
from analysis.stages.score_two_stage import summarize
from analysis.stages.score_third_stage import parameter_changes
from analysis.geometry.spatial_width_validation import graph_errors
from joint_refine_estimate import load_warmup_data,build_loc_matching_dict
from joinestimate.matching.match_spatial_frames import footprints
from joinestimate.matching.sift_occlusions import frame_occlusions,resolve_mask_dir,valid_matches
from utils import project,unproject

DATA=Path('D:/work_data/virtualAds_data')
OUT=DATA/'joint_refine_result_cached_sift'
SECOND=DATA/'joint_refine_result_two_stage'
OLD_MATCH=DATA/'joint_refine_result_spatial_width/bbox_checked/hybrid/h10.npy'
CASES=('raw_original','mount_plus')


def verify_global_and_settings(baseline,candidate):
    assert baseline['frame_ids']==candidate['frame_ids']
    a,b=(x['estimate_kwargs'] for x in (baseline,candidate))
    recursive_equal(a['gb_matching_dict'],b['gb_matching_dict'])
    for key in ('global_points_total_weights','local_points_total_weights','line_points_total_weights',
                'circle_residual','lower_residual','straight_residual','tripod_prior','enable_circle_point_correction',
                'update_camera_params','update_tripod_params','update_distort_params'):
        recursive_equal(a.get(key),b.get(key))


def score_folder(folder,target,common,held,graphs,refs,hashes,reserve,extra):
    model=json.loads((folder/'model.json').read_text(encoding='utf-8'))
    assert model['parameter_count']==166 and model['length_mode']=='joint' and model['width_mode']=='joint'
    assert model['near_gain']==2.
    cache=np.load(folder/CACHE_PATH,allow_pickle=True).item()
    verify_global_and_settings(common,cache)
    # Projection validates against the actual graph used by this fit. Scoring
    # always retains the original 15,926-correspondence reference graph below.
    actual_match=Path(model['match_result'])
    with patch.object(scoring,'MATCHES',actual_match):
        mapper=scoring.Projection(folder,cache,common)
    target.mkdir(parents=True,exist_ok=True)
    path=target/'score.json'
    summary=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    valid=(summary.get('cached_sift_scoring_version')==1 and summary.get('references')==hashes
           and summary.get('model_sha256')==scoring.digest(folder/'model.json')
           and summary.get('camera_sha256')==scoring.digest(folder/'refined_frames.npy'))
    if not valid:
        summary=scoring.score_one(folder,target,common,held,refs,graphs,hashes,cache)
        summary['common_lines']=line_metrics(mapper,common)
        summary['own_lines']=line_metrics(mapper,cache)
        summary['sift_percentiles']=scoring.sift_percentiles(mapper,common,graphs)
        summary['sift_spatial']=sift_spatial_score(mapper,common)
        summary['global_source_groups']=auxiliary_global_groups(target)
        corner_path=DATA/'joint_refine_result_lower_v3/geometry/corner_readings.csv'
        with corner_path.open(encoding='utf-8-sig',newline='') as f:
            reviewed={(int(r['frame']),int(r['key_id'])) for r in csv.DictReader(f)}
        with (target/'globals.csv').open(encoding='utf-8-sig',newline='') as f:gb_rows=list(csv.DictReader(f))
        for label,keep in (('reviewed_37',True),('network_786',False)):
            values=[float(r['error_px']) for r in gb_rows if ((int(r['frame']),int(r['key_id'])) in reviewed)==keep]
            summary['global_source_groups'][label]=stat(values)
        summary['global_curve_normal'],curve_rows=global_curve_normal_score(mapper,cache)
        scoring.write_csv(target/'global_curve_normals.csv',curve_rows)
        reserve_rows=scoring.reserve_sites(mapper,reserve,cache)
        summary['reserve_clearance']=reserve_clearances(reserve_rows,cache)
        summary['reserve']={name:scoring.metrics(rows) for name,rows in {
            'all':reserve_rows,'near52':[r for r in reserve_rows if r['frame'] in (52006,52038,52055,52104)],
            'circle8442':[r for r in reserve_rows if r['frame']==8442]}.items()}
        scoring.write_csv(target/'reserve.csv',reserve_rows)
        summary['diagnostic_paint'],photo_rows=extra_paint_score(mapper,cache,extra)
        scoring.write_csv(target/'diagnostic_paint.csv',photo_rows)
        native=per_frame_markings(mapper,cache)
        scoring.write_csv(target/'native_frame_markings.csv',native)
        summary['native_marking_focus']=[r for r in native if r['frame'] in (8442,39934,52006,52038,52055,52104,151438,8773)]
        summary.update(cached_sift_scoring_version=1,global_observations_verified=True,
                       fixed_sift_reference='Original bbox_checked/hybrid/h10.npy: 245 edges, 15,926 correspondences')
        scoring.write_json(path,summary)
    return model,cache,mapper,summary


def match_key(edge,p,q):
    i,j=edge
    return (i,j,*p,*q) if i<j else (j,i,*q,*p)


def partition_graphs(old,new):
    keys=[{match_key(edge,p,q) for edge,pair in graph.items() for p,q in zip(*pair,strict=True)} for graph in (old,new)]
    graphs={}
    for name,graph,other,common in (('shared_matches',old,keys[1],True),('original_only',old,keys[1],False),
                                  ('cached_only',new,keys[0],False)):
        subset={}
        for edge,(p,q) in graph.items():
            keep=np.array([(match_key(edge,a,b) in other)==common for a,b in zip(p,q,strict=True)])
            if keep.any():subset[edge]=(p[keep],q[keep])
        graphs[name]=subset
    graphs.update(original_graph=old,candidate_graph=new)
    return graphs


def pooled_graph_score(mapper,graph):
    values=[]
    for (i,j),(p,q) in graph.items():
        cams=[]
        for k in (i,j):
            c=mapper.cams[mapper.pitch_frame_ids[k]] if hasattr(mapper,'pitch_frame_ids') else mapper.cams[mapper._frame_ids[k]]
            pose=c['w2c'].copy();pose[:3,3]=0.
            cams.append((c['K'],pose,c['dist_coeffs']))
        ray1,_=unproject(p,*cams[0],grounding=False)
        ray2,_=unproject(q,*cams[1],grounding=False)
        values.extend(.5*(np.linalg.norm(project(ray1,*cams[1])-q,axis=1)+np.linalg.norm(project(ray2,*cams[0])-p,axis=1)))
    result=stat(values);result['edges']=len(graph)
    return result


def graph_audit(path,frames,masks):
    records=list(np.load(path,allow_pickle=True))
    by_id={int(f['index']):f for f in frames}
    positions={int(f['index']):i for i,f in enumerate(frames)}
    visible=footprints(frames)
    def cpu(v):return v.detach().cpu().numpy() if hasattr(v,'detach') else np.asarray(v)
    cached={fid:{tuple(p.astype(np.float32)) for p in cpu(f.get('loc_feats',f.get('loc_feat'))['keypoints']).reshape(-1,2)} for fid,f in by_id.items()}
    graph=nx.Graph();graph.add_nodes_from(by_id)
    endpoints=defaultdict(list)
    inside=noncached=total=partial=partial_matches=0
    angles=[]
    scales=defaultdict(int)
    native_flags=0
    for r in records:
        a,b=int(r['frame_id_i']),int(r['frame_id_j'])
        p,q=np.asarray(r['pts_cur']),np.asarray(r['pts_nb'])
        inside+=int(np.count_nonzero(~valid_matches(p,q,masks[a],masks[b])))
        total+=len(p);graph.add_edge(a,b)
        i,j=positions[a],positions[b]
        common=int((visible[i]&visible[j]).sum())
        ratios=[common/max(1,int(visible[k].sum())) for k in (i,j)]
        axes=[np.asarray(frames[k]['w2c'])[2,:3] for k in (i,j)]
        angle=float(np.degrees(np.arctan2(np.linalg.norm(np.cross(*axes)),np.dot(*axes))))
        angles.append(angle)
        is_partial=min(ratios)>=.10 and max(ratios)<=.90 and angle>=3.
        partial+=is_partial
        partial_matches+=len(p)*is_partial
        for value in np.asarray(r.get('residual_weights',np.ones(len(p)))):scales[str(float(value))]+=1
        for fid,pts in ((a,p),(b,q)):
            noncached+=sum(tuple(x.astype(np.float32)) not in cached[fid] for x in pts)
            endpoints[fid].append(pts)
        for key in ('native_i','native_j'):
            if key in r:native_flags+=int(np.count_nonzero(r[key]))
    per_frame=[]
    all_endpoints=[]
    for fid in sorted(by_id):
        points=np.unique(np.vstack(endpoints[fid]),axis=0) if endpoints[fid] else np.empty((0,2))
        size=cpu(by_id[fid].get('loc_feats',by_id[fid].get('loc_feat'))['image_size']).reshape(2)
        normalized=points/size
        outer=((normalized<.2)|(normalized>.8)).any(axis=1)
        cells=np.clip((normalized*[8,6]).astype(int),0,[7,5])
        per_frame.append(dict(frame_id=fid,degree=int(graph.degree(fid)),unique_endpoints=len(points),
                              outer_count=int(outer.sum()),outer_fraction=float(outer.mean()) if len(points) else 0.,
                              cells_8x6=len(np.unique(cells,axis=0))))
        all_endpoints.append(normalized)
    return dict(path=str(path),sha256=scoring.digest(path),edges=len(records),matches=total,
                component_sizes=sorted(map(len,nx.connected_components(graph)),reverse=True),
                known_mask_hits=inside,noncached_endpoints=noncached,native_flagged_endpoints=native_flags,
                partial_edges=int(partial),partial_matches=int(partial_matches),
                partial_definition='Initial-camera visible pitch overlap10%-90% in both views and optical-axis angle>=3deg.',
                above5deg_edges=sum(a>5. for a in angles),max_angle_deg=max(angles),
                residual_multiplier_counts=dict(scales),squared_multiplier_mass=sum(float(k)**2*v for k,v in scales.items()),
                frames_with_outer_endpoints=sum(r['outer_count']>0 for r in per_frame),
                median_cells_8x6=float(np.median([r['cells_8x6'] for r in per_frame])),
                outer_unique_fraction=sum(r['outer_count'] for r in per_frame)/sum(r['unique_endpoints'] for r in per_frame),
                frames=per_frame)


def weight_preservation(old_file,new_file):
    def entries(path):
        result={}
        for row in np.load(path,allow_pickle=True):
            a,b=int(row['frame_id_i']),int(row['frame_id_j'])
            p,q=np.asarray(row['pts_cur']),np.asarray(row['pts_nb'])
            weights=np.asarray(row.get('residual_weights',np.ones(len(p))))
            for first,second,weight in zip(p,q,weights,strict=True):
                key=match_key((a,b),first,second)
                assert key not in result
                result[key]=float(weight)
        return result
    old,new=entries(old_file),entries(new_file)
    old_unit={key for key,w in old.items() if w==1.}
    new_unit={key for key,w in new.items() if w==1.}
    shared=old.keys()&new.keys()
    assert old_unit==new_unit and len(old_unit)==7431
    assert all(old[key]==new[key] for key in shared)
    return dict(unit_multiplier_match_sets_exactly_equal=True,unit_matches=len(old_unit),
                shared_correspondence_weights_exactly_equal=True,shared_matches=len(shared),
                old_only=len(old.keys()-new.keys()),cached_only=len(new.keys()-old.keys()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    caches,graphs=scoring.observations();common=caches['full']
    refs,reserve,hashes=scoring.frozen_inputs()
    extra,extra_hashes=frozen_extra_sites(out)
    hashes=dict(hashes,**extra_hashes)
    new_match=out/'matching/hybrid/h10.npy'
    graph_sets={}
    if new_match.exists():
        records=np.load(new_match,allow_pickle=True)
        new_graph=build_loc_matching_dict(records,{fid:i for i,fid in enumerate(common['frame_ids'])})
        graph_sets=partition_graphs(common['estimate_kwargs']['loc_matching_dict'],new_graph)
        frames=load_warmup_data(DATA/'warmup_frames_dir')
        masks=frame_occlusions(frames,resolve_mask_dir(DATA/'warmup_frames_dir'))
        audits={name:graph_audit(path,frames,masks) for name,path in
                [('original_hybrid',OLD_MATCH),('cached_hybrid',new_match)]}
        spatial=out/'matching/spatial/match_result.npy'
        if spatial.exists():audits['cached_spatial']=graph_audit(spatial,frames,masks)
        assert audits['cached_hybrid']['known_mask_hits']==0 and audits['cached_hybrid']['noncached_endpoints']==0
        if 'cached_spatial' in audits:assert audits['cached_spatial']['native_flagged_endpoints']==0
        audits['weight_preservation']=weight_preservation(OLD_MATCH,new_match)
        scoring.write_json(out/'matching_audit.json',audits)
    rows=[];comparisons=[];parameters={};summaries={};states={};qa=[]
    for case in CASES:
        values={};models={};saved={}
        for stage,folder in (('baseline',SECOND/case/'stage2'),('cached_sift',out/case/'stage2')):
            if not (folder/'model.json').is_file():states[case+'/'+stage]='pending';continue
            target=out/'evaluation'/case/stage
            model,cache,mapper,summary=score_folder(folder,target,common,caches['held'],graphs,refs,hashes,reserve,extra)
            mapper._frame_ids=common['frame_ids']
            if graph_sets:
                summary['matched_set_metrics']={name:pooled_graph_score(mapper,graph) for name,graph in graph_sets.items()}
                scoring.write_json(target/'score.json',summary)
            row=summarize(case,stage,model,cache,mapper,summary)
            row.update(cost=model['cost'],parameter_count=model['parameter_count'],sift_training_matches=sum(len(p) for p,q in cache['estimate_kwargs']['loc_matching_dict'].values()),
                       right_goal_strict_photo=summary['diagnostic_paint']['right_goal_strict_photo']['mean_px'],
                       global_network_px=summary['global_source_groups']['network_786']['mean_px'],
                       global_reviewed_px=summary['global_source_groups']['reviewed_37']['mean_px'])
            for fid,group in summary['diagnostic_paint']['near52_strict_photo']['by_frame'].items():row['near_photo_'+str(fid)]=group['mean_px']
            if graph_sets:
                for group,stats in summary['matched_set_metrics'].items():row['sift_'+group+'_px']=stats['mean_px'] if stats['n'] else None
            rows.append(row);values[stage]=row;models[stage]=model;saved[stage]=cache;summaries[case+'/'+stage]=summary
            states[case+'/'+stage]='scored'
            print(json.dumps({k:row[k] for k in ('case','stage','near39934','near52','circle_8442','near_52104','global_px','sift_px','cost')}),flush=True)
        if {'baseline','cached_sift'}.issubset(values):
            verify_global_and_settings(saved['baseline'],saved['cached_sift'])
            diff=dict(case=case)
            for key,value in values['baseline'].items():
                if key in ('case','stage'):continue
                after=values['cached_sift'][key]
                diff['baseline_'+key]=value;diff['cached_sift_'+key]=after
                if isinstance(value,(int,float)) and isinstance(after,(int,float)):diff['delta_'+key]=after-value
            timing=out/case/'timing.json'
            if timing.exists():diff['cached_timing']=json.loads(timing.read_text(encoding='utf-8'))
            comparisons.append(diff)
            p=parameter_changes(SECOND/case/'stage2',out/case/'stage2')
            parameters[case]={key.replace('stage3','cached_sift'):value for key,value in p.items()}
            qa.append(dict(case=case,global_observations_exact=True,energy_hyperparameters_exact=True,
                           baseline_frame_ids=saved['baseline']['frame_ids'],candidate_frame_ids=saved['cached_sift']['frame_ids'],
                           marking_samples_may_change=True,sift_reference_matches=15926))
    scoring.write_json(out/'evaluation_summary.json',dict(rows=rows,status=states))
    scoring.write_json(out/'comparison.json',comparisons)
    scoring.write_json(out/'parameter_changes.json',parameters)
    scoring.write_json(out/'score_details.json',summaries)
    if rows:scoring.write_csv(out/'stage_summary.csv',rows)
    if comparisons:
        csv_rows=[{k:v for k,v in r.items() if k!='cached_timing'} for r in comparisons]
        scoring.write_csv(out/'comparison.csv',csv_rows)
    scoring.write_json(out/'evaluation_qa.json',dict(states=states,checks=qa,references=hashes,
        note='All native paint, common marking and original SIFT evaluation positions are frozen. Redetected training marking samples and candidate SIFT membership can change.'))
    snapshot=out/'run_record/analysis';snapshot.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(Path(__file__),snapshot/Path(__file__).name)


if __name__=='__main__':main()
