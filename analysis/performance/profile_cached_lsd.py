"""Read-only hierarchical timing of the cached-SIFT 52-frame paint detector.

Replays stage1 cameras and pitch geometry, verifies observations against the
existing stage2 cache, and writes only to a separate profiling directory.
Inclusive times contain children; exclusive times are safe to add.
"""
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

import cv2
import numpy as np
import soccer_lsd as sl
import joinestimate.detection.lower_line_sampling as ll
from joint_refine_estimate import load_warmup_data
from joinestimate.geometry.pitch_geometry import segment_world, circle_world
from utils import parse_params


class Timer:
    def __init__(self):
        self.stack = []
        self.events = []
        self.frame_id = None
        self.roi = None

    def wrap(self, name, function, metadata=None):
        def wrapped(*args, **kwargs):
            previous_roi = self.roi
            meta = metadata(args, kwargs) if metadata else {}
            if name == 'roi.backend':
                self.roi = dict(meta)
            item = dict(name=name, frame_id=self.frame_id,
                        roi_name=(self.roi or {}).get('roi_name'),
                        roi_width=(self.roi or {}).get('roi_width'), **{
                            k: v for k, v in meta.items() if k not in ('roi_name', 'roi_width')})
            item['child_seconds'] = 0.
            self.stack.append(item)
            start = perf_counter()
            try:
                result = function(*args, **kwargs)
                if name == 'roi.backend':
                    item['segments_kept'] = 0 if result[0] is None else len(result[0])
                    item['segments_raw'] = 0 if result[1] is None else len(result[1])
                return result
            finally:
                elapsed = perf_counter() - start
                self.stack.pop()
                item['inclusive_seconds'] = elapsed
                item['exclusive_seconds'] = elapsed - item.pop('child_seconds')
                if self.stack:
                    self.stack[-1]['child_seconds'] += elapsed
                self.events.append(item)
                self.roi = previous_roi
        return wrapped


def csv_write(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(args):
    out = args.out
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    stage1 = args.source / 'raw_original/stage1'
    stage2 = args.source / 'raw_original/stage2'
    cache_path = stage2 / 'analysis/solver_benchmark/problem.npy'
    protected = [cache_path, stage1/'refined_frames.npy', stage1/'refined_result.npz', stage1/'model.json']
    before = {str(p): digest(p) for p in protected}
    cache = np.load(cache_path, allow_pickle=True).item()
    model = json.loads((stage1/'model.json').read_text(encoding='utf-8'))
    plan = json.loads((args.source/'plan.json').read_text(encoding='utf-8'))
    parameters = np.load(stage1/'refined_result.npz', allow_pickle=True)
    frames = np.load(stage1/'refined_frames.npy', allow_pickle=True)
    expected = cache['estimate_kwargs']['paired_lines_lst']
    records = {int(r['index']): r for r in load_warmup_data(args.data/'warmup_frames_dir')}
    previous_sampling = json.loads((args.source/'raw_original/sampling.json').read_text(encoding='utf-8'))
    detector = sl.SoccerLSD(**plan['detector'])
    nominal_lines = copy.deepcopy(detector.lines_dict_3d)
    nominal_circles = copy.deepcopy(detector.circle_dict_3d)
    detector.lines_dict_3d = {n: segment_world(v, model['width_m'], model['length_m']) for n,v in nominal_lines.items()}
    detector.circle_dict_3d = {n: circle_world(v, model['width_m'], model['length_m']) for n,v in nominal_circles.items()}
    timer = Timer()
    method_names = {
        '_lsd_ocv_backend':'roi.backend', 'crop_rotated_rect':'roi.crop',
        '_soccer_field_segmentation':'roi.field_segmentation',
        'fusion_and_fit':'fusion.total', 'line_fitting':'line.fit',
        '_robust_poly_fit':'line.robust_poly_fit',
        '_sample_center_points_single_line':'line.sample_center',
        '_circle_measurements':'circle.measurements', '_lower_measurements':'lower.measurements',
        '_line_sampling':'segments.sample', '_line_reliable':'final.reliability',
    }
    def roi_metadata(a, kw):
        return dict(roi_name=kw.get('line_name', a[5] if len(a)>5 else ''),
                    roi_width=float(kw.get('roi_width') or detector.line_extend))
    for method, name in method_names.items():
        setattr(detector, method, timer.wrap(name, getattr(detector, method), roi_metadata if method=='_lsd_ocv_backend' else None))
    class LSDProxy:
        def __init__(self, original):
            self.original = original
            self.detect = timer.wrap('roi.LSD.detect', original.detect,
                                     lambda a,k:dict(roi_pixels=int(a[0].shape[0]*a[0].shape[1])))
    detector.line_segment_detector = LSDProxy(detector.line_segment_detector)
    sl.visible_circle_samples = timer.wrap('stripe.visible_circle_samples', sl.visible_circle_samples)
    ll.visible_circle_samples = timer.wrap('stripe.visible_circle_samples', ll.visible_circle_samples)
    sl.measured_lower_line = timer.wrap('lower.measured_lower_line', sl.measured_lower_line)
    # These two native calls expose whether each rotated ROI transforms the entire frame.
    cv2.warpAffine = timer.wrap('crop.warpAffine', cv2.warpAffine,
                              lambda a,k:dict(source_pixels=int(a[0].shape[0]*a[0].shape[1]),
                                              output_pixels=int(a[2][0]*a[2][1])))
    cv2.getRectSubPix = timer.wrap('crop.getRectSubPix', cv2.getRectSubPix,
                                 lambda a,k:dict(output_pixels=int(a[1][0]*a[1][1])))
    detect = timer.wrap('detector.total', detector)
    per_frame = []
    max_difference = 0.
    exact_equal = True
    run_start = perf_counter()
    for i, fid in enumerate(cache['frame_ids']):
        timer.frame_id = int(fid)
        image_start = perf_counter()
        image = cv2.imread(str(args.data/'warmup_frames'/f'{fid:05d}.png'))
        if image is None:
            raise FileNotFoundError(fid)
        io_seconds = perf_counter()-image_start
        parsed = parse_params(cache['estimate_kwargs']['resolution'], parameters['camera_params'][i],
                              parameters['tripod_params'], parameters['distort_params'])
        for a,b in zip(parsed, (frames[i]['K'],frames[i]['w2c'],frames[i]['dist_coeffs']), strict=True):
            np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-10)
        cv2.setRNGSeed(int(fid))
        np.random.seed(int(fid))
        current = detect(cv2.cvtColor(image,cv2.COLOR_BGR2RGB), *parsed, records[fid].get('bboxes'))
        assert current.keys() == expected[i].keys(), (fid,current.keys(),expected[i].keys())
        count = 0
        for label, mark in current.items():
            mark['3d_line'] = copy.deepcopy(nominal_lines[label])
            if 'circle' in label:
                mark['3d_circle'] = copy.deepcopy(nominal_circles[label])
            for key in ('2d_pts', 'selected_points', '3d_line', '3d_circle'):
                if key in mark:
                    left, right = mark[key], expected[i][label][key]
                    pairs = zip(left,right,strict=True) if key=='3d_circle' else [(left,right)]
                    for av,bv in pairs:
                        a,b=np.asarray(av),np.asarray(bv)
                        assert a.shape == b.shape, (fid,label,key,a.shape,b.shape)
                        exact_equal &= np.array_equal(a,b)
                        if a.size:
                            max_difference = max(max_difference,float(np.max(np.abs(a-b))))
                        np.testing.assert_allclose(a,b,atol=1e-8,rtol=0)
            count += len(mark['2d_pts'])
        event = next(e for e in reversed(timer.events) if e['name']=='detector.total')
        per_frame.append(dict(frame_id=int(fid), image_io_seconds=io_seconds,
                              detector_seconds=event['inclusive_seconds'],
                              previous_detector_seconds=previous_sampling[i]['detect_seconds'],
                              points=count,lines=len(current),
                              roi_calls=sum(e['frame_id']==fid and e['name']=='roi.backend' for e in timer.events),
                              full_frame_warps=sum(e['frame_id']==fid and e['name']=='crop.warpAffine' for e in timer.events)))
        if (i+1)%10==0 or i+1==len(frames):
            print(json.dumps(dict(frames=i+1,seconds=sum(f['detector_seconds'] for f in per_frame),points=sum(f['points'] for f in per_frame))),flush=True)
    wall = perf_counter()-run_start
    aggregate = []
    total = sum(f['detector_seconds'] for f in per_frame)
    for name in dict.fromkeys(e['name'] for e in timer.events):
        events = [e for e in timer.events if e['name']==name]
        inc=sum(e['inclusive_seconds'] for e in events)
        exc=sum(e['exclusive_seconds'] for e in events)
        aggregate.append(dict(module=name,calls=len(events),inclusive_seconds=inc,exclusive_seconds=exc,
                              inclusive_percent=inc/total*100,exclusive_percent=exc/total*100))
    aggregate.sort(key=lambda r:r['exclusive_seconds'],reverse=True)
    csv_write(out/'modules.csv',aggregate)
    csv_write(out/'frames.csv',per_frame)
    csv_write(out/'roi_calls.csv',[e for e in timer.events if e['name']=='roi.backend'])
    csv_write(out/'events.csv',timer.events)
    roi_events=[e for e in timer.events if e['name']=='roi.backend']
    crop_events=[e for e in timer.events if e['name']=='crop.warpAffine']
    native_events=[e for e in timer.events if e['name']=='roi.LSD.detect']
    roi_summary=[]
    for name in dict.fromkeys(e['roi_name'] for e in roi_events):
        calls=[e for e in roi_events if e['roi_name']==name]
        roi_summary.append(dict(roi_name=name,calls=len(calls),wide_calls=sum(e['roi_width']>detector.line_extend for e in calls),
                                inclusive_seconds=sum(e['inclusive_seconds'] for e in calls)))
    roi_summary.sort(key=lambda r:r['inclusive_seconds'],reverse=True)
    csv_write(out/'roi_summary.csv',roi_summary)
    after = {str(p): digest(p) for p in protected}
    assert before == after
    exclusive_sum = sum(r['exclusive_seconds'] for r in aggregate)
    summary = dict(source=str(args.source),stage1_width_m=model['width_m'],stage1_length_m=model['length_m'],
                   python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__,
                   cv2_threads=cv2.getNumThreads(),environment={k:os.environ.get(k) for k in ('PYTHONPATH','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},
                   frames=len(per_frame),points=sum(f['points'] for f in per_frame),
                   detector_seconds=total,wall_seconds=wall,image_io_seconds=sum(f['image_io_seconds'] for f in per_frame),
                   previous_detector_seconds=sum(f['previous_detector_seconds'] for f in per_frame),
                   roi_calls=len(roi_events),native_lsd_calls=sum(e['name']=='roi.LSD.detect' for e in timer.events),
                   wide_roi_calls=sum(e['roi_width']>detector.line_extend for e in roi_events),
                   full_frame_warps=len(crop_events),full_frame_warp_pixels=sum(e['output_pixels'] for e in crop_events),
                   native_roi_pixels=sum(e['roi_pixels'] for e in native_events),
                   duplicate_frame_name_width_roi_calls=len(roi_events)-len(set((e['frame_id'],e['roi_name'],e['roi_width']) for e in roi_events)),
                   roi_width_groups=[dict(width_px=w,backend_calls=sum(e['roi_width']==w for e in roi_events),
                                          backend_seconds=sum(e['inclusive_seconds'] for e in roi_events if e['roi_width']==w),
                                          full_frame_warps=sum(e['roi_width']==w for e in crop_events))
                                     for w in sorted(set(e['roi_width'] for e in roi_events))],
                   exact_observations_equal=bool(exact_equal),max_observation_difference=max_difference,
                   exclusive_sum_seconds=exclusive_sum,exclusive_accounting_error_seconds=exclusive_sum-total,
                   protected_files_unchanged=True,input_sha256=before,modules=aggregate,
                   detector_settings=plan['detector'],timing_note='Inclusive times include children and must not be added. Exclusive times sum to detector total. Profiling overhead is included; this is a separate replay, not the authoritative original production runtime.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (out/'profile_cached_lsd.py').write_text(Path(__file__).read_text(encoding='utf-8'),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('D:/work_data/virtualAds_data'))
    p.add_argument('--source',type=Path,default=Path('D:/work_data/virtualAds_data/joint_refine_result_cached_sift'))
    p.add_argument('--out',type=Path,default=Path('D:/work_data/virtualAds_data/cached_sift_runtime_profile/lsd'))
    main(p.parse_args())
