"""Compare optimized rotated crops with the original implementation on real ROIs.

Writes a separate audit; reads cached stage1 cameras and verifies all stage2
constraint observations. Runs detection only, with original masks and seeds.
"""
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT))

import cv2
import numpy as np
from soccer_lsd import SoccerLSD
from joinestimate.geometry.pitch_geometry import segment_world,circle_world
from joint_refine_estimate import load_warmup_data
from utils import parse_params


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk:=stream.read(1048576):
            value.update(chunk)
    return value.hexdigest()


def csv_write(path,rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def legacy_crop(image,rect):
    center,size,angle=rect
    matrix=cv2.getRotationMatrix2D(center,angle,1)
    rotated=cv2.warpAffine(image,matrix,image.shape[1::-1],borderMode=cv2.BORDER_REFLECT)
    return cv2.getRectSubPix(rotated,tuple(map(int,size)),center),matrix,center,size


def compare_arrays(left,right):
    assert left.keys()==right.keys(),(left.keys(),right.keys())
    for label,item in left.items():
        for key in ('2d_pts','selected_points','independent_span_px','paint_sigma_px','paint_contrast'):
            if key in item:
                np.testing.assert_array_equal(item[key],right[label][key],err_msg=f'{label}/{key}')


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1)
    data,source=args.data,args.source
    stage1=source/'raw_original/stage1'
    stage2=source/'raw_original/stage2'
    cache_path=stage2/'analysis/solver_benchmark/problem.npy'
    cache=np.load(cache_path,allow_pickle=True).item()
    fitted=np.load(stage1/'refined_result.npz',allow_pickle=True)
    model=json.loads((stage1/'model.json').read_text(encoding='utf-8'))
    plan=json.loads((source/'plan.json').read_text(encoding='utf-8'))
    records={int(r['index']):r for r in load_warmup_data(data/'warmup_frames_dir')}
    protected=[cache_path,stage1/'refined_result.npz',stage1/'refined_frames.npy',stage1/'model.json',
               *sorted((data/'warmup_frames_dir').glob('*.npy')),
               *(data/'warmup_frames'/f'{fid:05d}.png' for fid in cache['frame_ids'])]
    hashes={str(p):digest(p) for p in protected}
    bbox_hash=hashlib.sha256(json.dumps({k:np.asarray(r.get('bboxes')).tolist() for k,r in records.items()},sort_keys=True).encode()).hexdigest()
    detector=SoccerLSD(**plan['detector'])
    detector.lines_dict_3d={n:segment_world(v,model['width_m'],model['length_m']) for n,v in detector.lines_dict_3d.items()}
    detector.circle_dict_3d={n:circle_world(v,model['width_m'],model['length_m']) for n,v in detector.circle_dict_3d.items()}
    optimized_crop=detector.crop_rotated_rect
    context={}
    rows=[]
    captured={}
    original_backend=detector._lsd_ocv_backend
    def backend(*a,**kw):
        context['roi_name']=kw.get('line_name',a[5] if len(a)>5 else '')
        context['roi_width']=float(kw.get('roi_width') or detector.line_extend)
        return original_backend(*a,**kw)
    detector._lsd_ocv_backend=backend
    def audited_crop(image,rect):
        start=perf_counter()
        old=legacy_crop(image,rect)
        old_seconds=perf_counter()-start
        start=perf_counter()
        new=optimized_crop(image,rect)
        new_seconds=perf_counter()-start
        for a,b in zip(old,new,strict=True):
            np.testing.assert_array_equal(a,b,err_msg=f'{context}/{rect}')
        entry=dict(frame_id=context['frame_id'],roi_name=context['roi_name'],roi_width=context['roi_width'],
                   center_x=rect[0][0],center_y=rect[0][1],width=rect[1][0],height=rect[1][1],angle=rect[2],
                   legacy_seconds=old_seconds,optimized_seconds=new_seconds,
                   pixels=int(old[0].shape[0]*old[0].shape[1]),scalar_samples=int(old[0].size),
                   pixel_sha256=hashlib.sha256(old[0].tobytes()).hexdigest(),exact_equal=True)
        rows.append(entry)
        if len(captured)<24 and ('circle' in entry['roi_name'] or len(captured)<8):
            captured[f'old_{len(captured)//2:02d}']=old[0]
            captured[f'new_{len(captured)//2:02d}']=new[0]
        return new
    detector.crop_rotated_rect=audited_crop
    validation_frames=[]
    for i,fid in enumerate(cache['frame_ids']):
        context['frame_id']=int(fid)
        image=cv2.cvtColor(cv2.imread(str(data/'warmup_frames'/f'{fid:05d}.png')),cv2.COLOR_BGR2RGB)
        parsed=parse_params(cache['estimate_kwargs']['resolution'],fitted['camera_params'][i],fitted['tripod_params'],fitted['distort_params'])
        cv2.setRNGSeed(int(fid));np.random.seed(int(fid))
        start=perf_counter()
        current=detector(image,*parsed,records[fid].get('bboxes'))
        seconds=perf_counter()-start
        compare_arrays(current,cache['estimate_kwargs']['paired_lines_lst'][i])
        validation_frames.append(dict(frame_id=int(fid),comparison_detector_seconds=seconds,points=sum(len(v['2d_pts']) for v in current.values())))
        if (i+1)%10==0 or i==len(cache['frame_ids'])-1:
            print(json.dumps(dict(phase='pixel_validation',frames=i+1,ROIs=len(rows))),flush=True)
    csv_write(args.out/'real_roi_pixels.csv',rows)
    np.savez_compressed(args.out/'representative_roi_pixels.npz',**captured)
    detector.crop_rotated_rect=optimized_crop
    optimized_frames=[]
    total_start=perf_counter()
    for i,fid in enumerate(cache['frame_ids']):
        image_start=perf_counter()
        image=cv2.imread(str(data/'warmup_frames'/f'{fid:05d}.png'))
        read_seconds=perf_counter()-image_start
        parsed=parse_params(cache['estimate_kwargs']['resolution'],fitted['camera_params'][i],fitted['tripod_params'],fitted['distort_params'])
        cv2.setRNGSeed(int(fid));np.random.seed(int(fid))
        start=perf_counter()
        current=detector(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),*parsed,records[fid].get('bboxes'))
        seconds=perf_counter()-start
        compare_arrays(current,cache['estimate_kwargs']['paired_lines_lst'][i])
        optimized_frames.append(dict(frame_id=int(fid),detector_seconds=seconds,image_read_seconds=read_seconds,
                                      points=sum(len(v['2d_pts']) for v in current.values())))
        if (i+1)%10==0 or i==len(cache['frame_ids'])-1:
            print(json.dumps(dict(phase='optimized_timing',frames=i+1,seconds=sum(f['detector_seconds'] for f in optimized_frames))),flush=True)
    wall=perf_counter()-total_start
    after={str(p):digest(p) for p in protected}
    assert hashes==after
    old_sampling=json.loads((source/'raw_original/sampling.json').read_text(encoding='utf-8'))
    csv_write(args.out/'frames.csv',optimized_frames)
    csv_write(args.out/'validation_frames.csv',validation_frames)
    summary=dict(frames=len(optimized_frames),constraint_points=sum(f['points'] for f in optimized_frames),
                 real_rois=len(rows),real_roi_pixels=sum(r['pixels'] for r in rows),
                 real_roi_scalar_samples=sum(r['scalar_samples'] for r in rows),
                 all_roi_pixels_exact=True,all_observations_exact=True,max_pixel_difference=0,max_constraint_difference=0,
                 legacy_crop_seconds=sum(r['legacy_seconds'] for r in rows),
                 optimized_crop_seconds=sum(r['optimized_seconds'] for r in rows),
                 optimized_detector_seconds=sum(f['detector_seconds'] for f in optimized_frames),
                 original_detector_seconds=sum(r['detect_seconds'] for r in old_sampling),
                 optimized_detection_wall_seconds=wall,optimized_image_read_seconds=sum(f['image_read_seconds'] for f in optimized_frames),
                 protected_files_unchanged=True,protected_file_count=len(hashes),protected_sha256=hashes,bboxes_sha256=bbox_hash,
                 detector_settings=plan['detector'],numpy=np.__version__,opencv=cv2.__version__,cv2_threads=cv2.getNumThreads(),
                 implementation_sha256=digest(PROJECT/'joinestimate/soccer_lsd.py'),
                 note='Per-ROI old/new timings are interleaved on the same image; detector timing is a second optimized-only pass. Original detector runtime is the existing authoritative run. No solver ran.')
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    for name in ('joinestimate/soccer_lsd.py','analysis/performance/validate_roi_crop.py','tests/detection/test_rotated_crop.py'):
        target=args.out/'source'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(PROJECT/name,target)
    print(json.dumps({k:v for k,v in summary.items() if k!='protected_sha256'},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('D:/work_data/virtualAds_data'))
    p.add_argument('--source',type=Path,default=Path('D:/work_data/virtualAds_data/joint_refine_result_cached_sift'))
    p.add_argument('--out',type=Path,default=Path('D:/work_data/virtualAds_data/runtime_optimization/roi_validation'))
    main(p.parse_args())
