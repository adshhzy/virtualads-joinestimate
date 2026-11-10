"""Read-only audit of network global anchors and reviewed native-image intersections."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import csv
import json
from pathlib import Path
import sys
PROJECT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PROJECT),str(PROJECT/'analysis')]
import numpy as np
from utils import middle_circle_points_index_list,left_circle_points_index_list,right_circle_points_index_list,loss_weights

DATA=Path('D:/work_data/virtualAds_data')
OUT=DATA/'global_anchor_noise_diagnosis'


def stats(x):
    x=np.asarray(x,dtype=float)
    return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),
                p90=float(np.percentile(x,90)),maximum=float(x.max())) if len(x) else dict(n=0)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    source=DATA/'joint_refine_result_two_stage/raw_original/stage2'
    cache=np.load(source/'analysis/solver_benchmark/problem.npy',allow_pickle=True).item()
    gb=cache['estimate_kwargs']['gb_matching_dict']
    raw={}
    fields={}
    for path in (DATA/'warmup_frames_dir').glob('*.npy'):
        entry=np.load(path,allow_pickle=True).item()
        raw[int(entry['index'])]=entry
        for key,value in entry.items():
            if key not in fields:
                fields[key]=dict(type=type(value).__name__,shape=list(value.shape) if hasattr(value,'shape') else None,
                                 nested_keys=list(value) if isinstance(value,dict) else None)
    corners=list(csv.DictReader((DATA/'joint_refine_result_lower_v3/geometry/corner_readings.csv').open(encoding='utf-8-sig')))
    reviewed={(int(row['frame']),int(row['key_id'])):row for row in corners}
    changed=[]
    for fid,points,ids,weights in zip(cache['frame_ids'],gb['pts2d'],gb['kpidx'],gb['observation_weights'],strict=True):
        record=raw[fid]
        for point,kid,weight in zip(points,np.asarray(ids).ravel(),weights,strict=True):
            original=record['pts2d'][np.asarray(record['kpidx']).ravel()==kid]
            assert len(original)==1
            delta=point-original[0]
            if np.linalg.norm(delta)>1e-7:
                assert (fid,int(kid)) in reviewed
                expected=reviewed[fid,int(kid)]
                np.testing.assert_array_equal(point,[float(expected['paint_x']),float(expected['paint_y'])])
                changed.append(dict(frame=fid,key_id=int(kid),dx=float(delta[0]),dy=float(delta[1]),
                                    displacement_px=float(np.linalg.norm(delta)),residual_multiplier=float(weight),
                                    split_disagreement_px=float(expected['split_disagreement_px'])))
            else:assert weight==1.
    assert len(changed)==37
    coords=np.concatenate([record['pts2d'] for record in raw.values()])
    fraction=np.abs(coords/4-np.rint(coords/4))
    delta=np.array([[row['dx'],row['dy']] for row in changed])
    original_network_difference=dict(euclidean=stats(np.linalg.norm(delta,axis=1)),
        mean_xy=delta.mean(0).tolist(),median_xy=np.median(delta,axis=0).tolist(),
        std_xy=delta.std(0).tolist(),mad_sigma_xy=(1.4826*np.median(abs(delta-np.median(delta,axis=0)),axis=0)).tolist(),
        positive_dy_count=int((delta[:,1]>0).sum()),
        caveat='Image-derived reviewed intersections, 37 observations on 31 frames; this subset is not an unbiased calibration of all network errors.')
    with (DATA/'joint_refine_result_two_stage/evaluation/raw_original/stage2/globals.csv').open(encoding='utf-8-sig') as f:
        globals=list(csv.DictReader(f))
    curve_ids=set(middle_circle_points_index_list+left_circle_points_index_list+right_circle_points_index_list)
    groups={}
    selectors={'reviewed':lambda f,k:(f,k) in reviewed,
               'unreviewed_network':lambda f,k:(f,k) not in reviewed,
               'circle_line_intersections_31_34':lambda f,k:k in (31,34),
               'middle_curve_source_list':lambda f,k:k in middle_circle_points_index_list,
               'outside_curve_source_lists':lambda f,k:k not in curve_ids}
    for name,selected in selectors.items():
        groups[name]=stats([float(row['error_px']) for row in globals if selected(int(row['frame']),int(row['key_id']))])
    errors=np.array([float(row['error_px']) for row in globals])
    information=np.array([2. if (int(row['frame']),int(row['key_id'])) in reviewed else 1. for row in globals])
    energy=.5*information*errors**2
    model=json.loads((source/'model.json').read_text())
    np.testing.assert_allclose(energy.sum(),model['block_costs']['global'],rtol=1e-12)
    tail={str(t):dict(count=int((errors>t).sum()),energy=float(energy[errors>t].sum()),
                     energy_fraction=float(energy[errors>t].sum()/energy.sum())) for t in (10,15,20,30,50)}
    report=dict(raw_frames=len(raw),raw_points=len(coords),raw_fields=fields,
                saved_global_confidence_or_covariance=False,
                quantization=dict(all_xy_on_four_pixel_grid=bool(np.max(fraction)<1e-10),max_fractional_error=float(fraction.max()),
                                  caveat='This establishes stored coordinate quantization, not a network architecture or true detector sigma.'),
                reviewed_replacements=dict(count=len(changed),frames=len({row['frame'] for row in changed}),
                                           ids=sorted({row['key_id'] for row in changed}),
                                           residual_multiplier=float(np.sqrt(2.)),information_multiplier=2.),
                original_network_to_reviewed_difference=original_network_difference,
                final_reprojection_groups=groups,global_energy=float(energy.sum()),tail=tail,
                reviewed_energy=float(energy[information==2].sum()),network_energy=float(energy[information==1].sum()),
                loss_weights_unique=np.unique(loss_weights).tolist(),
                code_facts=dict(offline_global_points_total_weights_used=False,
                                current_per_observation_weights='sqrt(2) for 37 reviewed pixels, 1 for the other 786 points',
                                current_global_loss='ordinary squared 2D reprojection; no network covariance or point-level robust loss'),
                interpretation='Reprojection errors include camera/field/model and correspondence errors. They are not measured network noise standard deviations.')
    (OUT/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    with (OUT/'reviewed_network_differences.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(changed[0]));writer.writeheader();writer.writerows(changed)
    print(json.dumps({k:report[k] for k in ('quantization','reviewed_replacements','original_network_to_reviewed_difference','global_energy','tail')},ensure_ascii=False))


if __name__=='__main__':main()
