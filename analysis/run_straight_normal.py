"""Frozen-observation comparison of ground and signed first-order normal line energies."""
import argparse
import copy
import csv
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(1, str(PROJECT/'analysis'))

import numpy as np
from analysis.calibration_cache import CACHE_PATH
from joint_refine_estimate import load_warmup_data
from shared_pitch_width import SOURCE_FILES, file_digest, fit, write_fit
from sift_occlusions import frame_occlusions, resolve_mask_dir
from straight_line_residual import support_weights
from utils import parse_params, unproject

DATA = Path('D:/work_data/virtualAds_data')
PREVIOUS = DATA/'joint_refine_result_pitch_dimensions'
DEST = DATA/'joint_refine_result_straight_normal'


def support_statistics(mark):
    points = np.asarray(mark['2d_pts'], float)
    if 'paint_sigma_px' in mark and 'independent_span_px' in mark:
        return np.asarray(mark['paint_sigma_px']), np.asarray(mark['independent_span_px']), 'paint_profile'
    cloud = np.unique(np.asarray(mark['selected_points'], float).reshape(-1, 2), axis=0)
    _, _, axes = np.linalg.svd(cloud-cloud.mean(axis=0), full_matrices=False)
    direction = axes[0]
    normal = np.array([-direction[1], direction[0]])
    t = points@direction
    order = np.argsort(t)
    ordered = t[order]
    mids = (ordered[:-1]+ordered[1:])/2
    left = np.maximum(ordered-30., np.r_[-np.inf, mids])
    right = np.minimum(ordered+30., np.r_[mids, np.inf])
    sigma, spans = np.full(len(points), 3.), np.zeros(len(points))
    for j, index in enumerate(order):
        local = cloud[((cloud@direction) >= left[j]) & ((cloud@direction) <= right[j])]
        if len(local) < 3:
            continue
        delta = (local-points[index])@normal
        sigma[index] = max(.5, 1.4826*float(np.median(abs(delta-np.median(delta)))))
        bins = np.unique(np.floor(((local@direction)-left[j])/6.))
        spans[index] = min(right[j]-left[j], 6.*len(bins))
    return sigma, spans, 'local_lsd_scatter'


def freeze(out):
    source = PREVIOUS/'joint/full'/CACHE_PATH
    saved = np.load(source, allow_pickle=True).item()
    kw = saved['estimate_kwargs']
    masks = frame_occlusions(load_warmup_data(DATA/'warmup_frames_dir'),
                             resolve_mask_dir(DATA/'warmup_frames_dir'))
    old = {(r['frame_id'], r['x'], r['y']):r for r in saved['near_weight_reference']}
    rows = []
    raw_weights, native_slopes = [], []
    for i, (fid, marks) in enumerate(zip(saved['frame_ids'], kw['paired_lines_lst'], strict=True)):
        camera = parse_params(kw['resolution'], kw['camera_params_init'][i], kw['tripod_params_init'], kw['distort_params_init'])
        for label, mark in marks.items():
            if 'circle' in label:
                continue
            pts = np.asarray(mark['2d_pts'], float)
            if not len(pts):
                continue
            sigma, spans, origin = support_statistics(mark)
            pixels = np.rint(pts).astype(int)
            h, w = masks[fid].shape
            outside = (pixels[:, 0] < 0) | (pixels[:, 0] >= w) | (pixels[:, 1] < 0) | (pixels[:, 1] >= h)
            masked = outside | masks[fid][np.clip(pixels[:, 1], 0, h-1), np.clip(pixels[:, 0], 0, w-1)]
            spans = np.where(masked, 0., spans)
            weights = support_weights(sigma, spans)
            a, b = np.asarray(mark['3d_line'])[:, :2]
            direction = b-a
            normal = np.array([-direction[1], direction[0]])/np.linalg.norm(direction)
            derivatives = []
            for offset in np.eye(2)*.5:
                plus, valid1 = unproject(pts+offset, *camera, grounding=True)
                minus, valid2 = unproject(pts-offset, *camera, grounding=True)
                if not (valid1 & valid2).all():
                    raise ValueError('Invalid initial ray during fixed weight calibration.')
                derivatives.append((plus[:, :2]-minus[:, :2])@normal)
            gradient = np.linalg.norm(np.column_stack(derivatives), axis=1)
            for j, point in enumerate(pts):
                slope = 2.
                if label == 'Side line bottom':
                    ref = old[fid, *point]
                    slope *= np.hypot(1., ref['paint_weight']*(ref['raw_px_per_m'] or 0.))
                native_slopes.append(slope*gradient[j])
                raw_weights.append(weights[j])
                rows.append(dict(frame_id=int(fid), label=label, x=float(point[0]), y=float(point[1]),
                                 sigma_px=float(sigma[j]), support_px=float(spans[j]), masked=bool(masked[j]),
                                 source=origin, raw_weight=float(weights[j]), baseline_px_slope=float(slope*gradient[j])))
    gain = float(np.linalg.norm(native_slopes)/np.linalg.norm(raw_weights))
    for row in rows:
        row['residual_weight'] = gain*row['raw_weight']
    report = dict(source=str(source), source_sha256=file_digest(source), global_gain=gain,
                  calibration='Equal total initial squared native-pixel sensitivity across all straight samples.',
                  systematic_sigma_px=1.5, support_unit_px=60., max_mass_per_frame_line=4.,
                  masked_samples=sum(r['masked'] for r in rows), weight_rows=rows)
    out.mkdir(parents=True, exist_ok=True)
    (out/'weights.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    with (out/'weights.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({k:v for k,v in report.items() if k != 'weight_rows'}), flush=True)


def run(out, family, condition):
    source = PREVIOUS/'joint'/condition
    saved = np.load(source/CACHE_PATH, allow_pickle=True).item()
    model = json.loads((source/'model.json').read_text(encoding='utf-8'))
    options = dict(saved['pitch_width_options'])
    if family == 'normal':
        frozen = json.loads((out/'weights.json').read_text(encoding='utf-8'))
        lookup = {(r['frame_id'], r['label'], r['x'], r['y']):r['residual_weight'] for r in frozen['weight_rows']}
        for fid, marks in zip(saved['frame_ids'], saved['estimate_kwargs']['paired_lines_lst'], strict=True):
            for label, mark in marks.items():
                if 'circle' not in label:
                    mark['straight_weights'] = np.array([lookup[fid, label, *p] for p in mark['2d_pts']])
        saved['estimate_kwargs']['straight_residual'] = 'first_order_normal'
        options['near_weight'] = 'base'
        saved['straight_weight_provenance'] = {k:v for k,v in frozen.items() if k != 'weight_rows'}
    saved['pitch_width_options'] = options
    target = out/family/condition
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix='fitting-') as temporary:
        stage = Path(temporary)/'result'
        snapshot = stage/'run_record/fitted_source'
        names = (*SOURCE_FILES, 'analysis/run_straight_normal.py')
        for name in names:
            path = snapshot/name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(PROJECT/name, path)
        hashes = {name:file_digest(snapshot/name) for name in names}
        saved['solver_sources_sha256'] = hashes
        (stage/CACHE_PATH).parent.mkdir(parents=True, exist_ok=True)
        np.save(stage/CACHE_PATH, saved)
        fitted, report, rows = fit(saved, **options)
        report.update({k:model[k] for k in ('condition', 'observations', 'match_sha256', 'match_result')})
        report.update(solver_cache_sha256=file_digest(stage/CACHE_PATH), solver_sources_sha256=hashes,
                      straight_residual=saved['estimate_kwargs'].get('straight_residual', 'ground'),
                      straight_weights=saved.get('straight_weight_provenance'), source_cache_sha256=file_digest(source/CACHE_PATH))
        write_fit(stage, saved, fitted, report, rows)
        stage.rename(target)
    print(json.dumps({k:report[k] for k in ('length_m', 'width_m', 'solve_seconds', 'nfev', 'block_costs')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('prepare', 'baseline-full', 'normal-full', 'baseline-held', 'normal-held'))
    parser.add_argument('--out', type=Path, default=DEST)
    args = parser.parse_args()
    if args.case == 'prepare':
        freeze(args.out)
    else:
        run(args.out, *args.case.split('-'))
