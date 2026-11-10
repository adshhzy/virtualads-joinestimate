"""Redetect all 52 images under perturbed camera/pitch starts, then jointly fit PTZ and dimensions."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from unittest.mock import patch

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(1, str(PROJECT/'analysis'))

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from analysis.calibration_cache import CACHE_PATH
from analysis.initialization_study import CASES, perturbed, initial_summary
from joint_refine_estimate import load_warmup_data
from pitch_geometry import segment_world, circle_world
from shared_pitch_width import SOURCE_FILES, file_digest, fit, frozen_near_rows, write_fit
from soccer_lsd import SoccerLSD
from utils import parse_params

DATA = Path('D:/work_data/virtualAds_data')
SOURCE = DATA/'joint_refine_result_straight_normal/baseline/full'
OUT = DATA/'joint_refine_result_end_to_end_initialization'
ALL_CASES = ('raw_original', 'shared_original', *CASES)


def prepare(out):
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    snapshot = out/'run_record'
    names = (*SOURCE_FILES, 'analysis/initialization_study.py', 'analysis/end_to_end_initialization.py')
    for name in names:
        target = snapshot/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT/name, target)
    plan = dict(source=str(SOURCE), source_cache_sha256=file_digest(SOURCE/CACHE_PATH), cases=ALL_CASES,
                source_hashes={name:file_digest(snapshot/name) for name in names},
                detector=dict(lower_sampling='coherent', line_sample_density=.005, line_min_points=5,
                              line_sample_points_max=12, max_line_bend_ratio=.08),
                projection='Raw NPY cameras for raw_original. Shared initial PTZ/tripod/lens and initial L/W for other cases.',
                masks='Original per-frame bboxes passed to unchanged SoccerLSD. SIFT graph and its masks remain frozen.',
                optimizer='166 free parameters, shared L/W and tripod and cubic k1, per-frame PTZ, original ground line energy with strong near weighting.')
    (out/'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    print(json.dumps(plan, indent=2), flush=True)


def run(out, case):
    start = perf_counter()
    plan = json.loads((out/'plan.json').read_text(encoding='utf-8'))
    assert file_digest(SOURCE/CACHE_PATH) == plan['source_cache_sha256']
    original = np.load(SOURCE/CACHE_PATH, allow_pickle=True).item()
    saved = copy.deepcopy(original) if case in ('raw_original', 'shared_original') else perturbed(original, case)
    kw = saved['estimate_kwargs']
    options = saved['pitch_width_options']
    target = out/case
    target.mkdir(parents=True, exist_ok=False)
    (target/'initial.json').write_text(json.dumps(initial_summary(saved, original), indent=2), encoding='utf-8')
    records = {int(r['index']):r for r in load_warmup_data(DATA/'warmup_frames_dir')}
    detector = SoccerLSD(**plan['detector'])
    nominal_lines = copy.deepcopy(detector.lines_dict_3d)
    nominal_circles = copy.deepcopy(detector.circle_dict_3d)
    if case != 'raw_original':
        detector.lines_dict_3d = {name:segment_world(line, options['width_m'], options['length_m'])
                                  for name,line in nominal_lines.items()}
        detector.circle_dict_3d = {name:circle_world(circle, options['width_m'], options['length_m'])
                                   for name,circle in nominal_circles.items()}
    marks = []
    audit = []
    cv2.setNumThreads(1)
    for i, fid in enumerate(saved['frame_ids']):
        raw = records[fid]
        path = DATA/'warmup_frames'/f'{fid:05d}.png'
        frame = cv2.imread(str(path))
        if frame is None:
            raise FileNotFoundError(path)
        camera = (raw['K'], raw['w2c'], raw['dist_coeffs']) if case == 'raw_original' else parse_params(
            kw['resolution'], kw['camera_params_init'][i], kw['tripod_params_init'], kw['distort_params_init'])
        cv2.setRNGSeed(fid)
        np.random.seed(fid)
        frame_start = perf_counter()
        current = detector(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), *camera, raw.get('bboxes'))
        for label, item in current.items():
            # The solver always transforms canonical geometry. The detector alone uses trial geometry.
            item['3d_line'] = copy.deepcopy(nominal_lines[label])
            if 'circle' in label:
                item['3d_circle'] = copy.deepcopy(nominal_circles[label])
        marks.append(current)
        audit.append(dict(frame_id=fid, detect_seconds=perf_counter()-frame_start,
                          counts={label:len(item['2d_pts']) for label,item in current.items()}))
        if (i+1)%10 == 0 or i==len(saved['frame_ids'])-1:
            print(json.dumps(dict(case=case, detected_frames=i+1, points=sum(sum(r['counts'].values()) for r in audit))), flush=True)
    detection_seconds = sum(r['detect_seconds'] for r in audit)
    kw['paired_lines_lst'] = marks
    saved.pop('near_weight_reference', None)
    saved['near_weight_reference'] = frozen_near_rows(saved)
    (target/'sampling.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    # Absolute points, their world labels, and every SIFT endpoint/weight are unchanged.
    for key in ('pts2d', 'pts3d', 'kpidx', 'observation_weights'):
        if key in kw['gb_matching_dict']:
            for a,b in zip(kw['gb_matching_dict'][key], original['estimate_kwargs']['gb_matching_dict'][key], strict=True):
                np.testing.assert_array_equal(a,b)
    for edge, pair in kw['loc_matching_dict'].items():
        np.testing.assert_array_equal(pair, original['estimate_kwargs']['loc_matching_dict'][edge])
        np.testing.assert_array_equal(saved['loc_residual_weights'][edge], original['loc_residual_weights'][edge])
    (target/CACHE_PATH).parent.mkdir(parents=True)
    np.save(target/CACHE_PATH, saved)
    result = None
    def capture(*args, **kwargs):
        nonlocal result
        result = least_squares(*args, **kwargs)
        return result
    try:
        with patch('shared_pitch_width.least_squares', capture):
            fitted, report, rows = fit(saved, **options)
    except Exception as exc:
        failure = dict(case=case, error=str(exc), detection_seconds=detection_seconds)
        if result is not None:
            failure.update(nfev=int(result.nfev), cost=float(result.cost), final_LW_m=result.x[[-1,-2]].tolist())
        (target/'failure.json').write_text(json.dumps(failure, indent=2), encoding='utf-8')
        print(json.dumps(failure), flush=True)
        return
    old = json.loads((SOURCE/'model.json').read_text(encoding='utf-8'))
    counts = dict(global_points=sum(map(len,kw['gb_matching_dict']['pts2d'])), sift_pairs=len(kw['loc_matching_dict']),
                  sift_matches=sum(len(p) for p,q in kw['loc_matching_dict'].values()),
                  line_points=sum(sum(r['counts'].values()) for r in audit))
    report.update(case=case, condition='full', observations=counts, detection_seconds=detection_seconds,
                  match_sha256=old['match_sha256'], match_result=old['match_result'],
                  solver_cache_sha256=file_digest(target/CACHE_PATH), source_cache_sha256=plan['source_cache_sha256'],
                  solver_sources_sha256=plan['source_hashes'], wall_seconds=perf_counter()-start)
    write_fit(target, saved, fitted, report, rows)
    print(json.dumps({key:report[key] for key in ('case','length_m','width_m','observations','detection_seconds','solve_seconds')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('prepare', *ALL_CASES))
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    if args.case == 'prepare':
        prepare(args.out)
    else:
        run(args.out,args.case)
