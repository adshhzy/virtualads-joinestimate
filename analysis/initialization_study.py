"""Perturb only initial parameters while retaining frozen 52-frame observations and weights."""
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

import numpy as np
from scipy.optimize import least_squares
import shared_pitch_width as solver
from analysis.calibration_cache import CACHE_PATH

DATA = Path('D:/work_data/virtualAds_data')
PREVIOUS = DATA/'joint_refine_result_straight_normal'
OUT = DATA/'joint_refine_result_initialization'
CASES = ('dimensions_low', 'dimensions_high', 'mount_plus', 'mount_minus', 'lens_zero',
         'ptz_medium', 'ptz_large', 'combined_a', 'combined_b')
FAMILIES = ('baseline', 'normal')


def perturbed(source, case):
    saved = copy.deepcopy(source)
    kw = saved['estimate_kwargs']
    options = saved['pitch_width_options']
    rng = np.random.default_rng(20261110 + CASES.index(case))
    if case in ('dimensions_low', 'dimensions_high'):
        options['length_m'], options['width_m'] = (98., 64.) if case == 'dimensions_low' else (112., 70.)
    if case in ('mount_plus', 'mount_minus'):
        sign = 1 if case == 'mount_plus' else -1
        kw['tripod_params_init'] = kw['tripod_params_init'] + sign*np.array([3., 8., 3., .3])
    if case == 'lens_zero':
        kw['distort_params_init'] = np.zeros_like(kw['distort_params_init'])
    if case in ('combined_a', 'combined_b'):
        sign = 1 if case == 'combined_a' else -1
        options['length_m'], options['width_m'] = (100., 64.) if sign == 1 else (112., 72.)
        kw['tripod_params_init'] = kw['tripod_params_init'] + sign*np.array([-2., 5., 2., .2])
        kw['distort_params_init'] = kw['distort_params_init'] * (.5 if sign == 1 else 1.5)
    if case in ('ptz_medium', 'ptz_large', 'combined_a', 'combined_b'):
        large = case == 'ptz_large'
        sigma_f, sigma_angle = (.25, 2.) if large else (.10, .5)
        camera = kw['camera_params_init'].copy()
        factors = np.exp(rng.normal(0., sigma_f, len(camera)))
        focal_units = .5/np.tan(camera[:, 0]/2)
        camera[:, 0] = 2*np.arctan(.5/(focal_units*factors))
        camera[:, 1:] += np.deg2rad(rng.normal(0., sigma_angle, camera[:, 1:].shape))
        kw['camera_params_init'] = camera
    return saved


def verify_observations(original, trial):
    a, b = (s['estimate_kwargs'] for s in (original, trial))
    assert original['frame_ids'] == trial['frame_ids']
    for key in a['gb_matching_dict']:
        for p, q in zip(a['gb_matching_dict'][key], b['gb_matching_dict'][key], strict=True):
            np.testing.assert_array_equal(p, q)
    for edge, points in a['loc_matching_dict'].items():
        np.testing.assert_array_equal(points, b['loc_matching_dict'][edge])
        np.testing.assert_array_equal(original['loc_residual_weights'][edge], trial['loc_residual_weights'][edge])
    for left, right in zip(a['paired_lines_lst'], b['paired_lines_lst'], strict=True):
        for name in left:
            for key in ('2d_pts', '3d_line', 'straight_weights', 'paint_sigma_px', 'independent_span_px'):
                if key in left[name]:
                    np.testing.assert_array_equal(left[name][key], right[name][key])
    assert original['near_weight_reference'] == trial['near_weight_reference']


def initial_summary(saved, source):
    kw, old = (s['estimate_kwargs'] for s in (saved, source))
    camera = kw['camera_params_init']
    ratio = np.tan(old['camera_params_init'][:, 0]/2)/np.tan(camera[:, 0]/2)
    delta = np.rad2deg(camera[:, 1:]-old['camera_params_init'][:, 1:])
    return dict(length_m=saved['pitch_width_options']['length_m'], width_m=saved['pitch_width_options']['width_m'],
                tripod_xyz_m_and_roll_deg=kw['tripod_params_init'].tolist(),
                tripod_delta_m_and_deg=(kw['tripod_params_init']-old['tripod_params_init']).tolist(),
                focal_ratio_range=[float(ratio.min()), float(ratio.max())],
                pan_tilt_delta_rms_deg=np.sqrt(np.mean(delta**2, axis=0)).tolist(),
                pan_tilt_max_abs_deg=np.max(abs(delta), axis=0).tolist(),
                distortion_polynomial=kw['distort_params_init'].tolist())


def prepare(out):
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    snapshot = out/'run_record'
    for name in (*solver.SOURCE_FILES, 'analysis/initialization_study.py'):
        target = snapshot/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT/name, target)
    hashes = {name:solver.file_digest(snapshot/name) for name in (*solver.SOURCE_FILES, 'analysis/initialization_study.py')}
    sources = {}
    for family in FAMILIES:
        folder = PREVIOUS/family/'full'
        sources[family] = dict(folder=str(folder), cache_sha256=solver.file_digest(folder/CACHE_PATH),
                               model_sha256=solver.file_digest(folder/'model.json'))
    plan = dict(seed_base=20261110, cases=CASES, families=FAMILIES, sources=sources,
                source_hashes=hashes, max_nfev=100,
                scope='Same observations, masks, fixed straight weights, near references, bounds and 166 free parameters.')
    (out/'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    print(json.dumps(plan, indent=2), flush=True)


def run(out, family, case, max_nfev):
    plan = json.loads((out/'plan.json').read_text(encoding='utf-8'))
    source = Path(plan['sources'][family]['folder'])
    assert solver.file_digest(source/CACHE_PATH) == plan['sources'][family]['cache_sha256']
    saved_original = np.load(source/CACHE_PATH, allow_pickle=True).item()
    saved = perturbed(saved_original, case)
    verify_observations(saved_original, saved)
    target = out/family/case
    target.mkdir(parents=True, exist_ok=False)
    initial = initial_summary(saved, saved_original)
    (target/'initial.json').write_text(json.dumps(initial, indent=2), encoding='utf-8')
    saved['pitch_width_options']['max_nfev'] = max_nfev
    (target/CACHE_PATH).parent.mkdir(parents=True)
    np.save(target/CACHE_PATH, saved)
    captured = None
    def capture(*args, **kwargs):
        nonlocal captured
        captured = least_squares(*args, **kwargs)
        return captured
    start = perf_counter()
    try:
        with patch.object(solver, 'least_squares', capture):
            fitted, report, rows = solver.fit(saved, **saved['pitch_width_options'])
    except Exception as exc:
        failure = dict(family=family, case=case, error=str(exc), elapsed_seconds=perf_counter()-start,
                       initial=initial, max_nfev=max_nfev)
        if captured is not None:
            failure.update(cost=float(captured.cost), nfev=int(captured.nfev),
                           final_length_width_m=captured.x[[-1, -2]].tolist(),
                           optimality=float(captured.optimality), status=int(captured.status))
            np.savez(target/'failed_state.npz', x=captured.x, residual=captured.fun)
        (target/'failure.json').write_text(json.dumps(failure, indent=2), encoding='utf-8')
        print(json.dumps(failure), flush=True)
        return
    prior_model = json.loads((source/'model.json').read_text(encoding='utf-8'))
    report.update({k:prior_model[k] for k in ('condition', 'observations', 'match_sha256', 'match_result')})
    report.update(case=case, family=family, initial=initial, source_model=str(source/'model.json'),
                  solver_cache_sha256=solver.file_digest(target/CACHE_PATH), solver_sources_sha256=plan['source_hashes'])
    solver.write_fit(target, saved, fitted, report, rows)
    print(json.dumps({k:report[k] for k in ('family', 'case', 'length_m', 'width_m', 'cost', 'nfev',
                                         'global_reprojection_px', 'solve_seconds', 'termination')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('prepare', *CASES))
    parser.add_argument('--family', choices=FAMILIES, default='baseline')
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--max-nfev', type=int, default=100)
    args = parser.parse_args()
    if args.case == 'prepare':
        prepare(args.out)
    else:
        run(args.out, args.family, args.case, args.max_nfev)
