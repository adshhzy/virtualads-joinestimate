"""Read-only residual energy audit of the retained two-stage outputs."""
import csv
import json
import os
import sys
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
import numpy as np
from joinestimate.geometry.pitch_result import NOMINAL_CIRCLES, ResultPitch
from joinestimate.solver.problem import OfflineProblem, marking_layout
from joinestimate.solver.shared_pitch_width import WidthGeometry, local_row_scales
from joinestimate.solver.straight_line_residual import signed_pixel_normal
from joinestimate.solver.projected_circle import normal_pixel_distance, penalty_arc_pixel_residual
from utils import (parse_params, project, middle_circle_points_index_list,
                   left_circle_points_index_list, right_circle_points_index_list)

ROOT = Path('D:/work_data/virtualAds_data')
OUT = ROOT / 'two_stage_residual_diagnosis/model_audit'
RECORDS = {}


def run(case):
    folder = ROOT/'joint_refine_result_two_stage'/case/'stage2'
    saved = np.load(folder/'analysis/solver_benchmark/problem.npy', allow_pickle=True).item()
    model = json.loads((folder/'model.json').read_text())
    problem = OfflineProblem(saved)
    with np.load(folder/'refined_result.npz') as fitted:
        pitch = ResultPitch.read(model, fitted)
        cameras = fitted['camera_params'].copy()
        tripod = fitted['tripod_params'].copy()
        polynomial = fitted['distort_params'].copy()
    geom = WidthGeometry(problem, pitch.length_m, joint_length=True)
    geom.set_dimensions(pitch.width_m, pitch.length_m, pitch.penalty_arc_center_offsets_m)
    kw = problem.kwargs
    centers = {label:pitch.circle(circle)[0] for label, circle in NOMINAL_CIRCLES.items()}
    x = np.r_[cameras.ravel(), tripod.ravel(), polynomial.ravel()][problem.active]
    scale = np.ones(len(problem.labels))
    if 'loc_residual_weights' in saved:
        factors, _ = local_row_scales(kw['loc_matching_dict'] or {}, saved['loc_residual_weights'])
        scale[problem.labels == 'local'] = factors
    with (folder/'near_weights.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            scale[int(row['residual_row'])] = float(row['residual_multiplier'])
    def evaluate(z):
        return problem.residual(z) * scale
    r = evaluate(x)
    np.testing.assert_allclose(.5 * r@r, model['cost'], rtol=1.e-10)
    groups=[]
    row_start=0
    global_groups={}
    global_ids={}
    global_records=[]
    for index,(fid,points,ids) in enumerate(zip(saved['frame_ids'],kw['gb_matching_dict']['pts3d'],kw['gb_matching_dict']['kpidx'], strict=True)):
        n=2*len(points)
        groups.append(dict(kind='global',frame_id=fid,start=row_start,stop=row_start+n,points=len(points)))
        rr=r[row_start:row_start+n].reshape(-1,2)
        cam=parse_params(kw['resolution'],cameras[index],tripod,polynomial)
        for point,pid,res in zip(points,np.asarray(ids).ravel(),rr,strict=True):
            pid=int(pid)
            cat=('middle_curve_source_list' if pid in middle_circle_points_index_list else
                 'left_curve_source_list' if pid in left_circle_points_index_list else
                 'right_curve_source_list' if pid in right_circle_points_index_list else 'other_ids')
            en=float(.5*res@res)
            entry=dict(frame_id=fid,kpidx=pid,category=cat,energy=en,weighted_residual_xy=res.tolist(),world_xyz=np.asarray(point).tolist())
            if cat!='other_ids':
                label = ('Circle left' if cat=='left_curve_source_list' else
                         'Circle right' if cat=='right_curve_source_list' else 'Middle circle')
                center = centers[label]
                vec=np.asarray(point)-center
                direction=np.array([-vec[1],vec[0],0.])
                direction/=np.linalg.norm(direction)
                screen=project(np.array([point+1e-4*direction,point-1e-4*direction]),*cam)
                tangent=screen[0]-screen[1];tangent/=np.linalg.norm(tangent)
                normal=np.array([-tangent[1],tangent[0]])
                entry.update(tangential_energy=float(.5*(res@tangent)**2),normal_energy=float(.5*(res@normal)**2),
                             radius_m=float(np.linalg.norm(vec)),world_angle_deg=float(np.rad2deg(np.arctan2(vec[1],vec[0]))))
            for target in (global_groups.setdefault(cat,dict(points=0,energy=0.,tangential_energy=0.,normal_energy=0.)),
                           global_ids.setdefault(str(pid),dict(points=0,energy=0.,tangential_energy=0.,normal_energy=0.))):
                target['points']+=1;target['energy']+=en
                for part in ('tangential_energy','normal_energy'):target[part]+=entry.get(part,0.)
            global_records.append(entry)
        row_start+=n
    for (a,b),(points,_) in (kw['loc_matching_dict'] or {}).items():
        n=4*len(points)
        groups.append(dict(kind='local',frame_id=saved['frame_ids'][a],other_frame_id=saved['frame_ids'][b],start=row_start,stop=row_start+n,points=len(points)))
        row_start+=n
    lines=[]
    for i,(fid,marks) in enumerate(zip(saved['frame_ids'],kw['paired_lines_lst'],strict=True)):
        cam=parse_params(kw['resolution'],cameras[i],tripod,polynomial)
        for label,item in marks.items():
            pts=item.get('2d_pts')
            kind,geomkey,components=marking_layout(label)
            if pts is None or item.get(geomkey) is None:
                continue
            n=len(pts)
            if not n:
                continue
            if components == 2:
                delta=penalty_arc_pixel_residual(pts,item[geomkey],*cam,interval=item['arc_angle_interval'])
                native=np.linalg.norm(delta,axis=1)
            elif kind == 'arc':
                native=normal_pixel_distance(pts,item[geomkey],*cam)
            else:
                native=signed_pixel_normal(pts,item[geomkey],*cam)
            stop=row_start+n*components
            block=r[row_start:stop]
            boxes=np.asarray(RECORDS[fid].get('bboxes',[])).reshape(-1,4)
            xy=np.asarray(pts)[:,None,:]
            inside=((xy>boxes[:,:2]) & (xy<boxes[:,2:])).all(axis=2).any(axis=1)
            covered_block=block.reshape(n,components)[inside].ravel()
            entry=dict(kind=kind,frame_id=fid,label=label,
                       start=row_start,stop=stop,points=n,
                       energy=float(.5*block@block),
                       native_approx_mae_px=float(np.mean(abs(native))),
                       native_approx_signed_mean_px=float(np.mean(native)) if components == 1 else None,
                       effective_residual_rms=float(np.sqrt(np.mean(block**2))),
                       inside_raw_bbox_count=int(inside.sum()),
                       inside_raw_bbox_indices=np.flatnonzero(inside).tolist(),
                       inside_raw_bbox_energy=float(.5*covered_block@covered_block),
                       x_min=float(np.min(np.asarray(pts)[:,0])),x_max=float(np.max(np.asarray(pts)[:,0])),
                       y_min=float(np.min(np.asarray(pts)[:,1])),y_max=float(np.max(np.asarray(pts)[:,1])))
            lines.append(entry)
            groups.append(entry)
            row_start=stop
    assert np.all(np.isin(problem.labels[row_start:], ['roll','tripod_prior']))
    focus=[]
    for fid in (8442,52104):
        involved=[g for g in groups if g['frame_id']==fid or g.get('other_frame_id')==fid]
        totals={kind:sum(.5*float(r[g['start']:g['stop']]@r[g['start']:g['stop']]) for g in involved if g['kind']==kind)
                for kind in ('global','local','straight','arc')}
        focus.append(dict(frame_id=fid,incident_block_energy=totals,
                          global_count=sum(g['points'] for g in involved if g['kind']=='global'),
                          incident_sift_matches=sum(g['points'] for g in involved if g['kind']=='local'),
                          lines=[g for g in involved if g['kind'] in ('straight','arc')]))
    sums={}
    for row in lines:
        target=sums.setdefault(row['label'],dict(instances=0,points=0,energy=0.,inside_raw_bbox_count=0,inside_raw_bbox_energy=0.))
        target['instances']+=1;target['points']+=row['points'];target['energy']+=row['energy']
        target['inside_raw_bbox_count']+=row['inside_raw_bbox_count']
        target['inside_raw_bbox_energy']+=row['inside_raw_bbox_energy']
    return dict(case=case,total_energy=float(.5*r@r),block_energy=model['block_costs'],
                global_source_groups=global_groups,global_by_id=global_ids,global_records=global_records,
                line_energy=sums,focus=focus,lines=lines,
                settings=dict(camera_shape=list(cameras.shape),tripod_shape=list(tripod.shape),polynomial_shape=list(polynomial.shape),
                              penalty_arc_center_offsets_m=list(pitch.penalty_arc_center_offsets_m),
                              **{k:kw.get(k) for k in ('circle_residual','lower_residual','straight_residual','line_points_total_weights','local_points_total_weights','global_points_total_weights','tripod_prior','enable_circle_point_correction')}),
                caveat='Native straight distances use the signed first-order normal approximation; energies reproduce the actual ground objective. Incident SIFT energy is counted fully at both frames, not partitioned.')


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    for path in (ROOT/'warmup_frames_dir').glob('*.npy'):
        rec=np.load(path,allow_pickle=True).item()
        RECORDS[int(rec['index'])]=rec
    results={case:run(case) for case in ('raw_original','mount_plus')}
    (OUT/'energy_audit.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    for case,data in results.items():
        print(case,json.dumps({k:data[k] for k in ('total_energy','block_energy','line_energy','focus','settings')}))
