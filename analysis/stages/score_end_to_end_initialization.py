"""Common-point final errors and image-supported sampling audits for redetection trials."""
import json
from collections import Counter
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT))

import cv2
import numpy as np
from scipy.spatial import cKDTree
import analysis.geometry.score_joint_dimensions as scoring
from analysis.stages.end_to_end_initialization import OUT, SOURCE, ALL_CASES, DATA
from joinestimate.solver.calibration_cache import CACHE_PATH
from analysis.circle.center_circle_metrics import edge_measure
from analysis.circle.center_circle_sample_audit import screen_zone
from analysis.stages.score_initialization import line_metrics
from joint_refine_estimate import load_warmup_data

CRITICAL = ('Side line bottom','Side line left','Side line right','Big rect. left main','Big rect. right main')
FOCUS = (39934,52006,52038,52055,52104)


def point_audit(case, trial, reference, records):
    changes, samples = [], []
    for fid, marks, old in zip(trial['frame_ids'],trial['estimate_kwargs']['paired_lines_lst'],
                               reference['estimate_kwargs']['paired_lines_lst'],strict=True):
        rgb = None
        for label in sorted(marks.keys() | old.keys()):
            points = np.asarray(marks.get(label,{}).get('2d_pts',[])).reshape(-1,2)
            previous = np.asarray(old.get(label,{}).get('2d_pts',[])).reshape(-1,2)
            distances = cKDTree(previous).query(points)[0] if len(points) and len(previous) else np.empty(0)
            changes.append(dict(case=case,frame_id=fid,label=label,points=len(points),previous_points=len(previous),
                                nearest_reference_median_px=float(np.median(distances)) if len(distances) else None,
                                within_1px=int((distances<=1).sum()) if len(distances) else 0,
                                exact_array_equal=bool(np.array_equal(points,previous))))
            if label not in CRITICAL or not len(points):
                continue
            if rgb is None:
                rgb=cv2.cvtColor(cv2.imread(str(DATA/'warmup_frames'/f'{fid:05d}.png')),cv2.COLOR_BGR2RGB)
            box=records[fid].get('bboxes')
            boxes=np.empty((0,4)) if box is None else np.asarray(box,dtype=float).reshape(-1,4)
            cloud=np.asarray(marks[label].get('selected_points',points),dtype=float).reshape(-1,2)
            for index,p in enumerate(points):
                local=cloud[np.linalg.norm(cloud-p,axis=1)<=35.]
                if len(local)<3:
                    local=cloud
                if len(local)<2:
                    continue
                _,_,axes=np.linalg.svd(local-local.mean(axis=0),full_matrices=False)
                normal=np.array([-axes[0,1],axes[0,0]])
                health=edge_measure(rgb,p,normal,boxes,screen_zone(*p))
                samples.append(dict(case=case,frame_id=fid,label=label,index=index,x=float(p[0]),y=float(p[1]),
                                    **health))
    return changes,samples


def main():
    cv2.setNumThreads(1)
    full,graphs=scoring.observations()
    common=full['full']
    refs,reserve,hashes=scoring.frozen_inputs()
    raw_records={int(r['index']):r for r in load_warmup_data(DATA/'warmup_frames_dir')}
    destination=OUT/'evaluation'
    destination.mkdir(exist_ok=True)
    rows,results,changes,samples=[],{},{},{}
    failures=[]
    controls=('control_mount_plus_good_start','control_mount_plus_good_metric')
    for case in ('published',*ALL_CASES,*controls):
        folder=SOURCE if case=='published' else OUT/case
        if (folder/'failure.json').exists():
            failures.append(json.loads((folder/'failure.json').read_text(encoding='utf-8')))
            continue
        if not (folder/'model.json').exists():
            print('Pending',case,flush=True)
            continue
        training=np.load(folder/CACHE_PATH,allow_pickle=True).item()
        target=destination/case
        target.mkdir(exist_ok=True)
        mapper=scoring.Projection(folder,training,common)
        path=target/'score.json'
        if path.exists():
            summary=json.loads(path.read_text(encoding='utf-8'))
        else:
            summary=scoring.score_one(folder,target,common,full['held'],refs,graphs,hashes,training)
            summary['common_lines']=line_metrics(mapper,common)
            summary['own_lines']=line_metrics(mapper,training)
            summary['sift_percentiles']=scoring.sift_percentiles(mapper,common,graphs)
            scoring.write_json(path,summary)
        audit_path=target/'sampling_audit.json'
        if audit_path.exists():
            audited=json.loads(audit_path.read_text(encoding='utf-8'))
            delta,photo=audited['changes'],audited['samples']
        else:
            delta,photo=point_audit(case,training,common,raw_records)
            scoring.write_json(audit_path,dict(changes=delta,samples=photo))
        changes[case]=delta;samples[case]=photo
        focus=summary['focus']
        row=dict(case=case,length_m=mapper.pitch.length_m,width_m=mapper.pitch.width_m,
                 sampling_points=mapper.model['observations']['line_points'],
                 detect_seconds=mapper.model.get('detection_seconds'),solve_seconds=mapper.model['solve_seconds'],
                 near39934=focus['target3']['mae_px'],near52=focus['near_block52']['mae_px'],
                 circle=focus['arc_three']['mae_px'],left_box=focus['box_left_primary']['mae_px'],
                 right_box=focus['box_right_primary']['mae_px'],global_px=summary['global_anchors']['all']['mae_px'],
                 sift_px=summary['sift']['bbox_all']['mean_px'])
        for fid in FOCUS[1:]:
            row[f'near_{fid}']=focus['near_by_frame'][fid]['mae_px'] if fid in focus['near_by_frame'] else focus['near_by_frame'][str(fid)]['mae_px']
        for label in CRITICAL:
            row[label]=summary['common_lines'][label]['mean_px']
            row[label+'_points']=sum(len(m[label]['2d_pts']) for m in training['estimate_kwargs']['paired_lines_lst'] if label in m)
        for fid in FOCUS:
            marks=training['estimate_kwargs']['paired_lines_lst'][training['frame_ids'].index(fid)]
            row[f'near_points_{fid}']=len(marks.get('Side line bottom',{}).get('2d_pts',[]))
        supported=[r for r in photo if r['edge_status']=='supported']
        row['profile_samples']=len(photo);row['supported_profiles']=len(supported)
        row['supported_profile_abs_offset_px']=float(np.mean([abs(r['edge_offset_px']) for r in supported])) if supported else None
        rows.append(row);results[case]=row
        print(json.dumps(row),flush=True)
    scoring.write_json(OUT/'summary.json',dict(results=results,failures=failures))
    scoring.write_csv(OUT/'summary.csv',rows)
    all_changes=[r for group in changes.values() for r in group]
    all_samples=[r for group in samples.values() for r in group]
    scoring.write_csv(OUT/'sampling_changes.csv',all_changes)
    scoring.write_csv(OUT/'sampling_profiles.csv',all_samples)


if __name__=='__main__':
    main()
