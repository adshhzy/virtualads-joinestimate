"""Compare shared pan-axis tilt against retained stage two on fixed image evidence."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

import cv2
import numpy as np
from scipy.spatial import cKDTree
import analysis.geometry.score_joint_dimensions as scoring
from joinestimate.solver.calibration_cache import CACHE_PATH
from analysis.circle.center_circle_metrics import PhysicalCircle
from analysis.stages.score_initialization import line_metrics
from analysis.stages.score_two_stage import summarize, verify_absolute_observations
from analysis.stages.score_third_stage import parameter_changes
from utils import (middle_circle_points_index_list, left_circle_points_index_list,
                   right_circle_points_index_list, project, unproject)

DATA = Path('D:/work_data/virtualAds_data')
OUT = DATA/'joint_refine_result_axis_tilt'
SECOND = DATA/'joint_refine_result_two_stage'
DIAGNOSIS = DATA/'two_stage_residual_diagnosis'
CASES = ('raw_original', 'mount_plus')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def recursive_equal(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left: recursive_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a,b in zip(left,right,strict=True): recursive_equal(a,b)
    else:
        np.testing.assert_equal(left,right)


def verify_frozen_observations(baseline, candidate):
    verify_absolute_observations(candidate, baseline)
    recursive_equal(baseline['estimate_kwargs']['paired_lines_lst'], candidate['estimate_kwargs']['paired_lines_lst'])
    recursive_equal(baseline['near_weight_reference'], candidate['near_weight_reference'])
    for key in ('global_points_total_weights', 'local_points_total_weights', 'line_points_total_weights',
                'circle_residual', 'lower_residual', 'straight_residual', 'tripod_prior'):
        recursive_equal(baseline['estimate_kwargs'].get(key), candidate['estimate_kwargs'].get(key))


def frozen_extra_sites(out):
    """Freeze pre-existing image readings, never reread them from the new projection."""
    paths = (DIAGNOSIS/'right_goal/right_goal_points.csv', DIAGNOSIS/'near52104/point_audit.csv')
    rows=[]
    for r in read_csv(paths[0]):
        if r['case']=='raw_original' and r['strict_paint']=='True':
            rows.append(dict(frame=int(r['frame']), label='Side line right', group='right_goal_strict_photo',
                             x=float(r['paint_x']),y=float(r['paint_y']),original_sample_index=int(r['index'])))
    for r in read_csv(paths[1]):
        if r['case']=='raw_original' and r['group']=='fit' and r['edge_status']=='supported' and r['paint_x']:
            rows.append(dict(frame=int(r['frame_id']),label='Side line bottom',group='near52_strict_photo',
                             x=float(r['paint_x']),y=float(r['paint_y']),original_sample_index=int(r['index'])))
    assert sum(r['group']=='right_goal_strict_photo' for r in rows)==17
    record=dict(source_sha256={str(p):digest(p) for p in paths},points=rows,
                note='Previously read raw-image paint centers, frozen before this model experiment. Many are adjacent to training locations, not a new spatially independent holdout.')
    path=out/'frozen_diagnostic_sites.json'
    if path.exists(): assert json.loads(path.read_text(encoding='utf-8'))==record
    else: scoring.write_json(path,record)
    return rows, record['source_sha256']


def stat(values):
    a=np.asarray(values,dtype=float)
    return dict(n=len(a),mean_px=float(a.mean()),p90_px=float(np.percentile(a,90)),max_px=float(a.max())) if len(a) else dict(n=0)


def extra_paint_score(mapper, saved, sites):
    rows=[]
    for r in sites:
        hit=mapper.curve(r['frame'],r['label']).nearest([r['x'],r['y']])
        rows.append(dict(r,error_px=hit['dist_px'],signed_px=hit['normal_px'],proj_x=hit['x'],proj_y=hit['y'],
                         endpoint=hit['endpoint'],in_image=hit['in_image']))
    group={}
    for label in ('right_goal_strict_photo','near52_strict_photo'):
        subset=[r for r in rows if r['group']==label]
        group[label]=stat([r['error_px'] for r in subset])
        group[label]['by_frame']={fid:stat([r['error_px'] for r in subset if r['frame']==fid]) for fid in sorted({r['frame'] for r in subset})}
    kw=saved['estimate_kwargs']
    for fid in saved['frame_ids']:
        selected=[r for r in rows if r['frame']==fid]
        if not selected: continue
        i=saved['frame_ids'].index(fid)
        observations=np.vstack([mark['2d_pts'] for mark in kw['paired_lines_lst'][i].values()])
        gb=kw['gb_matching_dict']['pts2d'][i]
        endpoints=[pair[edge.index(i)] for edge,pair in kw['loc_matching_dict'].items() if i in edge]
        trees={'paint':cKDTree(observations),'global':cKDTree(gb),'sift':cKDTree(np.vstack(endpoints))}
        for row in selected:
            for name,tree in trees.items(): row['nearest_training_'+name+'_px']=float(tree.query([row['x'],row['y']])[0])
    return group,rows


def reserve_clearances(rows, saved):
    """Expose finite-observation distances; this is not a fresh holdout refit."""
    kw=saved['estimate_kwargs']
    for row in rows:
        i=saved['frame_ids'].index(row['frame'])
        marks=kw['paired_lines_lst'][i]
        arrays={
            'paint':[m['2d_pts'] for m in marks.values()],
            'global':[kw['gb_matching_dict']['pts2d'][i]],
            'lsd_support':[m['selected_points'] for m in marks.values() if m.get('selected_points') is not None and np.size(m['selected_points'])]}
        for name,parts in arrays.items():
            cloud=np.vstack(parts) if parts else np.empty((0,2))
            row['nearest_training_'+name+'_px']=float(cKDTree(cloud).query([row['x'],row['y']])[0]) if len(cloud) else None
        row['separation_screen_passed']=bool(
            row['nearest_training_paint_px']>=62. and row['nearest_training_global_px']>=32.
            and row['nearest_actual_training_sift_px']>=32.
            and (row['nearest_training_lsd_support_px'] is None or row['nearest_training_lsd_support_px']>=18.))
    return dict(note='Screen only: distance >=62px from emitted marking observations, >=32px from global/SIFT endpoints, >=18px from selected LSD support. Full observations were fitted; no claim of new held-out training or physical ground truth.',
                passed=sum(r['separation_screen_passed'] for r in rows),total=len(rows),
                separated_sites=scoring.metrics([r for r in rows if r['separation_screen_passed']]))


def per_frame_markings(mapper, saved):
    rows=[]
    for fid,marks in zip(saved['frame_ids'],saved['estimate_kwargs']['paired_lines_lst'],strict=True):
        for label,item in marks.items():
            curve=mapper.curve(fid,label)
            if 'circle' in label:
                values=np.array([curve.nearest(np.asarray(p))[0] for p in item['2d_pts']])
            else:
                values=np.array([curve.nearest(p)['normal_px'] for p in item['2d_pts']])
            rows.append(dict(frame=fid,label=label,n=len(values),mae_px=float(abs(values).mean()),
                             mean_signed_px=float(values.mean()),max_abs_px=float(abs(values).max())))
    return rows


def auxiliary_global_groups(target):
    rows=read_csv(target/'globals.csv')
    middle=set(middle_circle_points_index_list)
    left=set(left_circle_points_index_list)
    right=set(right_circle_points_index_list)
    ids=middle|left|right
    groups={'all':rows,'middle_circle_source_list':[r for r in rows if int(r['key_id']) in middle],
            'left_arc_source_list':[r for r in rows if int(r['key_id']) in left],
            'right_arc_source_list':[r for r in rows if int(r['key_id']) in right],
            'outside_curve_source_lists':[r for r in rows if int(r['key_id']) not in ids],
            'circle_line_intersections_31_34':[r for r in rows if int(r['key_id']) in (31,34)],
            'auxiliary_52_53':[r for r in rows if int(r['key_id']) in (52,53)]}
    return {name:stat([float(r['error_px']) for r in subset]) for name,subset in groups.items()}


def global_curve_normal_score(mapper, saved):
    """Check circle geometry separately from fixed angular point correspondences."""
    specs=(('middle',set(middle_circle_points_index_list),(np.zeros(3),9.15)),
           ('left',set(left_circle_points_index_list),(np.array([-41.5,0.,0.]),9.15)),
           ('right',set(right_circle_points_index_list),(np.array([41.5,0.,0.]),9.15)))
    rows=[]
    gb=saved['estimate_kwargs']['gb_matching_dict']
    for i,fid in enumerate(saved['frame_ids']):
        ids=np.asarray(gb['kpidx'][i]).ravel()
        observed=np.asarray(gb['pts2d'][i])
        for name,member,nominal in specs:
            use=np.isin(ids,list(member))
            if not use.any(): continue
            center,radius=mapper.pitch.circle(nominal)
            curve=PhysicalCircle(mapper.cams[fid],center,radius)
            for key,point in zip(ids[use],observed[use],strict=True):
                signed,_,_,_=curve.nearest(point)
                rows.append(dict(frame=fid,key_id=int(key),curve=name,error_px=float(abs(signed)),signed_px=float(signed)))
    return {name:stat([r['error_px'] for r in rows if r['curve']==name]) for name in ('middle','left','right')},rows


def sift_spatial_score(mapper, full):
    """Score fixed endpoint pairs by image region and by actual residual multiplier."""
    cameras=[]
    for fid in full['frame_ids']:
        cam=mapper.cams[fid]
        pose=cam['w2c'].copy(); pose[:3,3]=0.
        cameras.append((cam['K'],pose,cam['dist_coeffs']))
    groups=defaultdict(list)
    for edge,(p,q) in full['estimate_kwargs']['loc_matching_dict'].items():
        a,b=edge
        ray1,_=unproject(p,*cameras[a],grounding=False)
        ray2,_=unproject(q,*cameras[b],grounding=False)
        errors=.5*(np.linalg.norm(project(ray1,*cameras[b])-q,axis=1)+np.linalg.norm(project(ray2,*cameras[a])-p,axis=1))
        factors=full['loc_residual_weights'][edge]
        def outer(xy): return (xy[:,0]<384)|(xy[:,0]>1536)|(xy[:,1]<216)|(xy[:,1]>864)
        def center(xy): return (xy[:,0]>=480)&(xy[:,0]<=1440)&(xy[:,1]>=270)&(xy[:,1]<=810)
        areas={'all':np.ones(len(p),bool),'either_endpoint_outer20':outer(p)|outer(q),'both_endpoints_center50':center(p)&center(q)}
        for name,mask in areas.items():
            groups[name].append(errors[mask])
            for scale in (1.,.1): groups[name+f'_scale_{scale:g}'].append(errors[mask&(factors==scale)])
        for idx in edge:
            fid=full['frame_ids'][idx]
            if fid in (8442,52104,8773,151438): groups['incident_'+str(fid)].append(errors)
    return {name:stat(np.concatenate(chunks)) for name,chunks in groups.items()}


def world_orientation_changes(before, after):
    """Use saved physical poses, not angles expressed in different pan-axis bases."""
    cameras=[{int(c['frame_id']):c for c in np.load(folder/'refined_frames.npy',allow_pickle=True)} for folder in (before,after)]
    def values(cam):
        rotation=np.asarray(cam['w2c'])[:3,:3].T
        look=rotation[:,2]
        scene_up=-rotation[:,1]
        # This repository places the camera at negative z, so physical up is -z.
        world_up=np.array([0.,0.,-1.])
        reference_up=world_up-np.dot(world_up,look)*look
        reference_up/=np.linalg.norm(reference_up)
        roll=np.rad2deg(np.arctan2(np.dot(look,np.cross(scene_up,reference_up)),np.dot(scene_up,reference_up)))
        pan=np.rad2deg(np.arctan2(look[0],look[1]))-180.
        pan=(pan+180.)%360.-180.
        tilt=np.rad2deg(np.arccos(np.clip(look[2],-1.,1.)))
        return dict(world_pan_deg=float(pan),world_tilt_deg=float(tilt),effective_roll_deg=float(roll))
    rows=[]
    for fid in cameras[0]:
        a,b=[values(c[fid]) for c in cameras]
        row=dict(frame_id=fid,stage2=a,axis_tilt=b)
        row['effective_roll_delta_deg']=b['effective_roll_deg']-a['effective_roll_deg']
        row['world_pan_delta_deg']=(b['world_pan_deg']-a['world_pan_deg']+180.)%360.-180.
        row['world_tilt_delta_deg']=b['world_tilt_deg']-a['world_tilt_deg']
        rows.append(row)
    return dict(note='Angles derived from true saved camera-to-world rotation and world vertical. Mechanical pan/tilt belong to different bases after adding axis tilt.',
                effective_roll_range_deg=[min(r['axis_tilt']['effective_roll_deg'] for r in rows),max(r['axis_tilt']['effective_roll_deg'] for r in rows)],
                effective_roll_delta_range_deg=[min(r['effective_roll_delta_deg'] for r in rows),max(r['effective_roll_delta_deg'] for r in rows)],
                max_abs_world_pan_delta_deg=max(abs(r['world_pan_delta_deg']) for r in rows),
                max_abs_world_tilt_delta_deg=max(abs(r['world_tilt_delta_deg']) for r in rows),per_frame=rows)


def score_folder(folder,target,common,held,graphs,refs,hashes,reserve,extra,expected_parameters):
    model=json.loads((folder/'model.json').read_text(encoding='utf-8'))
    if model['parameter_count']!=expected_parameters or model['width_mode']!='joint' or model['length_mode']!='joint':
        raise ValueError('Unexpected model family or freedom count.')
    if model['near_gain']!=2.: raise ValueError('Expected unchanged strong near gain.')
    cache=np.load(folder/CACHE_PATH,allow_pickle=True).item()
    verify_absolute_observations(cache,common)
    mapper=scoring.Projection(folder,cache,common)
    target.mkdir(parents=True,exist_ok=True)
    score_path=target/'score.json'
    summary=json.loads(score_path.read_text(encoding='utf-8')) if score_path.exists() else {}
    expected=dict(model_sha256=scoring.digest(folder/'model.json'),camera_sha256=scoring.digest(folder/'refined_frames.npy'))
    valid=(all(summary.get(k)==v for k,v in expected.items()) and summary.get('axis_tilt_scoring_version')==1
           and summary.get('references')==hashes and (target/'native_frame_markings.csv').exists()
           and 'global_curve_normal' in summary and 'reserve_clearance' in summary)
    if not valid:
        summary=scoring.score_one(folder,target,common,held,refs,graphs,hashes,cache)
        summary['common_lines']=line_metrics(mapper,common)
        summary['own_lines']=line_metrics(mapper,cache)
        summary['sift_percentiles']=scoring.sift_percentiles(mapper,common,graphs)
        summary['sift_spatial']=sift_spatial_score(mapper,common)
        summary['global_source_groups']=auxiliary_global_groups(target)
        summary['global_curve_normal'],curve_globals=global_curve_normal_score(mapper,cache)
        scoring.write_csv(target/'global_curve_normals.csv',curve_globals)
        reserve_rows=scoring.reserve_sites(mapper,reserve,cache)
        summary['reserve_clearance']=reserve_clearances(reserve_rows,cache)
        summary['reserve']={name:scoring.metrics(rows) for name,rows in {
            'all':reserve_rows,'near52':[r for r in reserve_rows if r['frame'] in (52006,52038,52055,52104)],
            'circle8442':[r for r in reserve_rows if r['frame']==8442],
            **{str(fid):[r for r in reserve_rows if r['frame']==fid] for fid in (39934,52006,52038,52055,52104)}}.items()}
        scoring.write_csv(target/'reserve.csv',reserve_rows)
        summary['diagnostic_paint'],photo_rows=extra_paint_score(mapper,cache,extra)
        scoring.write_csv(target/'diagnostic_paint.csv',photo_rows)
        native=per_frame_markings(mapper,cache)
        scoring.write_csv(target/'native_frame_markings.csv',native)
        summary['native_marking_focus']=[row for row in native if row['frame'] in (8442,39934,52006,52038,52055,52104,151438,8773)]
        summary.update(axis_tilt_scoring_version=1,absolute_observations_verified=True)
        scoring.write_json(score_path,summary)
    return model,cache,mapper,summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    out=args.out; out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    caches,graphs=scoring.observations(); common=caches['full']
    refs,reserve,hashes=scoring.frozen_inputs()
    extra,extra_hashes=frozen_extra_sites(out)
    hashes=dict(hashes,**extra_hashes)
    rows, comparisons, parameters, summaries=[],[],{},{}
    states={}
    for case in CASES:
        results={}; models={}; saved={}
        for stage,folder,nparam in (('stage2',SECOND/case/'stage2',166),
                                   ('baseline_refit',out/case/'baseline_refit',166),
                                   ('axis_tilt',out/case/'axis_tilt',168)):
            if not (folder/'model.json').is_file():
                states[case+'/'+stage]='pending'; continue
            target=out/'evaluation'/case/stage
            model,cache,mapper,summary=score_folder(folder,target,common,caches['held'],graphs,refs,hashes,reserve,extra,nparam)
            row=summarize(case,stage,model,cache,mapper,summary)
            row.update(cost=model['cost'],parameter_count=nparam,axis_x_deg=float(model.get('pan_axis_tilt_deg',[0.,0.])[0]),
                       axis_y_deg=float(model.get('pan_axis_tilt_deg',[0.,0.])[1]),
                       right_goal_strict_photo=summary['diagnostic_paint']['right_goal_strict_photo']['mean_px'])
            for fid,group in summary['diagnostic_paint']['near52_strict_photo']['by_frame'].items(): row['near_photo_'+str(fid)]=group['mean_px']
            for label,values in summary['reserve'].items(): row['reserve_'+label]=values['mae_px']
            rows.append(row); results[stage]=row; models[stage]=model; saved[stage]=cache
            summaries[case+'/'+stage]=summary; states[case+'/'+stage]='scored'
            print(json.dumps({key:row[key] for key in ('case','stage','near39934','near52','circle_8442','near_52104','global_px','sift_px','cost')}),flush=True)
        if not {'stage2','axis_tilt'}.issubset(results): continue
        verify_frozen_observations(saved['stage2'],saved['axis_tilt'])
        if 'baseline_refit' in saved: verify_frozen_observations(saved['stage2'],saved['baseline_refit'])
        comparison=dict(case=case)
        for key,value in results['stage2'].items():
            if key in ('case','stage'): continue
            after=results['axis_tilt'][key]
            comparison['stage2_'+key]=value; comparison['axis_tilt_'+key]=after
            if isinstance(value,(int,float)) and isinstance(after,(int,float)): comparison['delta_'+key]=after-value
        comparison['observations_and_energy_weights_exactly_equal']=True
        if 'baseline_refit' in results:
            for key,value in results['baseline_refit'].items():
                if key not in ('case','stage'): comparison['baseline_refit_'+key]=value
        comparisons.append(comparison)
        p=parameter_changes(SECOND/case/'stage2',out/case/'axis_tilt')
        p={key.replace('stage3','axis_tilt'):value for key,value in p.items()}
        p['pan_axis_tilt_deg']=models['axis_tilt'].get('pan_axis_tilt_deg')
        p['axis_model']=models['axis_tilt'].get('pan_axis_model',models['axis_tilt'].get('axis_model'))
        p['world_orientation_changes']=world_orientation_changes(SECOND/case/'stage2',out/case/'axis_tilt')
        parameters[case]=p
    scoring.write_json(out/'evaluation_summary.json',dict(rows=rows,status=states))
    scoring.write_json(out/'comparison.json',comparisons)
    scoring.write_json(out/'parameter_changes.json',parameters)
    if rows:scoring.write_csv(out/'stage_summary.csv',rows)
    if comparisons:scoring.write_csv(out/'comparison.csv',comparisons)
    scoring.write_json(out/'score_details.json',summaries)


if __name__=='__main__': main()
