"""Isolated old/new replay of the retained 52-frame two-stage calibration protocol.

Matching is reused unchanged. Run prepare per variant only when that source is ready;
the baseline is always copied from the published cached-SIFT run_record, never from
the working tree. Every actual replay imports only its frozen source snapshot.
"""
import argparse
import csv
import hashlib
import importlib
import importlib.util
import runpy
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

PROJECT = Path(os.environ.get('JOIN_RUNTIME_PROJECT', Path(__file__).resolve().parents[1]))
DATA = Path('D:/work_data/virtualAds_data')
PUBLISHED = DATA/'joint_refine_result_cached_sift'
DEFAULT_OUT = DATA/'runtime_optimization'
CACHE = Path('analysis/solver_benchmark/problem.npy')
CASES = ('raw_original', 'mount_plus')
VARIANTS = ('baseline', 'optimized')
CRITICAL_MODULES = ('utils', 'soccer_lsd', 'joint_refine_estimate', 'shared_pitch_width',
                    'analysis.run_two_stage', 'analysis.solver_benchmark', 'analysis.calibration_cache',
                    'analysis.initialization_study', 'analysis.end_to_end_initialization', 'pitch_geometry')


def current_sources():
    # prepare() also runs from a copied harness, outside the project import path.
    return runpy.run_path(str(PROJECT / "joinestimate/sources.py"))["TWO_STAGE_SOURCES"]


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def archive_runner(out):
    """Keep every actually launched runner version, including development fixes."""
    source=Path(__file__).resolve();sha=digest(source)
    target=out/'runner_versions'/f'{sha}.py'
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():shutil.copyfile(source,target)
    return target,sha


def protected_files():
    files = [PUBLISHED/'plan.json', PUBLISHED/'prepared_source'/CACHE,
             PUBLISHED/'prepared_source/model.json', PUBLISHED/'matching/hybrid/h10.npy',
             PUBLISHED/'matching/timing.json']
    files += sorted((PUBLISHED/'run_record').rglob('*.py'))
    files += sorted((DATA/'warmup_frames_dir').glob('*.npy'))
    files += sorted((DATA/'warmup_frames').glob('*'))
    files += sorted(DATA.glob('tripod_params*.npy'))
    for masks in (DATA/'sift_broadcast_masks', DATA/'warmup_frames_dir/sift_broadcast_masks'):
        if masks.is_dir():
            files += sorted(masks.glob('*.png')) + [masks/'manifest.json']
    for case in CASES:
        for name in ('initial.json', 'sampling.json', 'timing.json'):
            files.append(PUBLISHED/case/name)
        for stage in ('stage1', 'stage2'):
            files += [PUBLISHED/case/stage/name for name in
                      ('model.json', 'refined_result.npz', 'refined_frames.npy', 'near_weights.csv', CACHE)]
    return sorted({p.resolve() for p in files if p.is_file()})


def verify_protected(out):
    expected = read_json(out/'protected_sha256.json')
    changed = [path for path, sha in expected.items() if not Path(path).is_file() or digest(path) != sha]
    if changed:
        raise AssertionError(f'Protected original inputs/results changed: {changed}')
    return dict(files_checked=len(expected), unchanged=True)


def prepare(out, variant):
    out.mkdir(parents=True, exist_ok=True)
    original_plan = read_json(PUBLISHED/'plan.json')
    if not (out/'protected_sha256.json').exists():
        write_json(out/'protected_sha256.json', {str(p):digest(p) for p in protected_files()})
        write_json(out/'protocol.json', dict(
            source=str((PUBLISHED/'prepared_source').resolve()),
            source_cache_sha256=digest(PUBLISHED/'prepared_source'/CACHE),
            match_result=original_plan['match_result'], match_sha256=original_plan['match_sha256'],
            cases=CASES, detector=original_plan['detector'], stages=original_plan['stages'],
            cpu=24, numerical_threads=1,
            matching=dict(reused=True, measured_this_run=False,
                          historical_wall_seconds=read_json(PUBLISHED/'matching/timing.json')['total_wall_seconds'],
                          note='Same h10.npy reused in every replay; historical matching time is not part of actual A/B timing.'),
            timing='pipeline wall includes its cache/data/image I/O and writes, excludes imports and post-run audits. subprocess wall also recorded.',
            scope='Only computational implementation changes; same 52 cached inputs, initial states, shared length/width/PTZ, energy weights, detector settings, bounds and stopping conditions.'))
    verify_protected(out)
    variants = VARIANTS if variant == 'all' else (variant,)
    for current in variants:
        root = out/current
        if root.exists():
            raise FileExistsError(root)
        snapshot = root/'run_record'
        origin = PUBLISHED/'run_record' if current == 'baseline' else PROJECT
        hashes = {}
        names = original_plan['source_hashes'] if current == 'baseline' else current_sources()
        for name in names:
            old_sha = original_plan['source_hashes'].get(name)
            source = origin/name
            if current == 'baseline' and digest(source) != old_sha:
                raise AssertionError(f'Published snapshot hash mismatch: {name}')
            target = snapshot/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            hashes[name] = digest(target)
        # Namespace packages prevent imports from the current working project.
        (snapshot/'analysis/__init__.py').write_text('', encoding='utf-8')
        plan = dict(original_plan, source=str((PUBLISHED/'prepared_source').resolve()),
                    source_cache_sha256=digest(PUBLISHED/'prepared_source'/CACHE), source_hashes=hashes,
                    variant=current, source_origin=str(origin.resolve()),
                    source_differences_from_baseline=[name for name, sha in hashes.items()
                                                     if sha != original_plan['source_hashes'].get(name)],
                    runtime_optimization_protocol=str((out/'protocol.json').resolve()))
        if current == 'optimized':
            plan['detection_workers'] = 1  # This experiment measures a single CPU core.
        write_json(root/'plan.json', plan)
        print(json.dumps(dict(prepared=current, snapshot=str(snapshot), changed=plan['source_differences_from_baseline'])), flush=True)
    support = out/'audit_support'
    support.mkdir(exist_ok=True)
    helper = support/'straight_projection_errors.py'
    if not helper.exists():
        shutil.copyfile(PROJECT/'analysis/lines/straight_projection_errors.py', helper)
    script_copy = out/'run_runtime_optimization.py'
    if not script_copy.exists():
        shutil.copyfile(__file__, script_copy)
    archive_runner(out)


def configure(cpu):
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    numpy_root = Path(os.environ.get('TEMP', 'C:/Users/Administrator/AppData/Local/Temp'))/'joinestimate-benchmark-numpy226-cp312'
    if not (numpy_root/'numpy/__init__.py').is_file():
        raise FileNotFoundError(f'Pinned NumPy 2.2.6 unavailable: {numpy_root}')
    os.environ['PYTHONPATH'] = str(numpy_root)
    sys.path.insert(0, str(numpy_root))
    if os.name == 'nt':
        import ctypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), 1 << cpu):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        os.sched_setaffinity(0, {cpu})


def bootstrap(out, variant, cpu):
    configure(cpu)
    snapshot = (out/variant/'run_record').resolve()
    plan = read_json(out/variant/'plan.json')
    for name, sha in plan['source_hashes'].items():
        if digest(snapshot/name) != sha:
            raise AssertionError(f'Frozen source changed: {name}')
    # The executable script lives in current analysis/, but no computational
    # imports have occurred yet. Remove that entire working project from lookup.
    sys.path[:] = [str(snapshot), str(snapshot/'analysis')] + [p for p in sys.path if p and
                    not Path(p).resolve().is_relative_to(PROJECT.resolve()) and Path(p).resolve() != snapshot]
    os.chdir(snapshot)
    pipeline = importlib.import_module('analysis.run_two_stage')
    import cv2
    import numpy as np
    import torch
    import scipy
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if np.__version__ != '2.2.6':
        raise AssertionError(f'Wrong NumPy: {np.__version__}, {np.__file__}')
    pipeline.SOURCE = Path(plan['source'])
    if digest(pipeline.SOURCE/CACHE) != plan['source_cache_sha256']:
        raise AssertionError('Prepared input cache changed')
    if digest(plan['match_result']) != plan['match_sha256']:
        raise AssertionError('Reused h10 changed')
    loaded = audit_imports(snapshot)
    environment = dict(cpu=cpu, affinity_mask=1 << cpu, numpy=np.__version__, numpy_file=np.__file__,
                       scipy=scipy.__version__, torch=torch.__version__, opencv=cv2.__version__,
                       opencv_threads=cv2.getNumThreads(), torch_threads=torch.get_num_threads(),
                       numerical_threads={name:os.environ[name] for name in
                                          ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
                       loaded_modules=loaded)
    return pipeline, plan, environment


def audit_imports(snapshot):
    loaded = {}
    modules = CRITICAL_MODULES
    if (snapshot / 'joinestimate/solver/problem.py').is_file():
        modules = ('utils', 'soccer_lsd', 'joint_refine_estimate', 'analysis.run_two_stage',
                   'joinestimate.solver.shared_pitch_width', 'joinestimate.solver.problem',
                   'joinestimate.solver.calibration_cache', 'joinestimate.geometry.pitch_geometry',
                   'joinestimate.detection.parallel_paint_detection', 'analysis.stages.initialization_study',
                   'analysis.stages.end_to_end_initialization')
    for name in modules:
        module = sys.modules[name]
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(snapshot):
            raise AssertionError(f'Leaked current source: {name} from {path}')
        loaded[name] = str(path)
    for name, module in list(sys.modules.items()):
        path = getattr(module, '__file__', None)
        if path and Path(path).resolve().is_relative_to(PROJECT.resolve()) and name not in ('__main__','__mp_main__'):
            raise AssertionError(f'Working-tree module leaked into isolated run: {name}: {path}')
    return loaded


def serializable(value):
    import numpy as np
    if isinstance(value, np.ndarray):
        return dict(shape=list(value.shape), dtype=str(value.dtype), sha256=hashlib.sha256(value.tobytes()).hexdigest())
    if hasattr(value, 'shape') and hasattr(value, 'nnz'):
        return dict(shape=list(value.shape), nnz=value.nnz,
                    indices_sha256=hashlib.sha256(value.tocsr().indices.tobytes()).hexdigest(),
                    indptr_sha256=hashlib.sha256(value.tocsr().indptr.tobytes()).hexdigest(),
                    data_sha256=hashlib.sha256(value.tocsr().data.tobytes()).hexdigest())
    if isinstance(value, dict):
        return {str(k):serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def worker(out, variant, case, cpu, probe=False):
    pipeline, plan, environment = bootstrap(out, variant, cpu)
    if probe:
        write_json(out/variant/'import_probe.json', environment)
        print(json.dumps(dict(variant=variant, probe='passed', **environment)), flush=True)
        return
    import cv2
    solver = sys.modules[pipeline.fit.__module__]
    records = []
    original = solver.least_squares

    def capture(*args, **kwargs):
        bound=inspect.signature(original).bind_partial(*args, **kwargs)
        bound.apply_defaults()
        effective = dict(bound.arguments)
        effective.pop('fun', None)
        effective.pop('x0', None)
        jac_times = []
        if plan.get('measure_jacobian', False):
            def timed_jacobian(function):
                def evaluate(*a, **k):
                    started = perf_counter()
                    value = function(*a, **k)
                    jac_times.append(perf_counter() - started)
                    return value
                return evaluate
            if callable(effective['jac']):
                result = original(*args, **dict(kwargs, jac=timed_jacobian(effective['jac'])))
            else:
                from scipy.optimize import _differentiable_functions as scipy_vector
                with patch.object(scipy_vector, 'approx_derivative', timed_jacobian(scipy_vector.approx_derivative)):
                    result = original(*args, **kwargs)
            if len(jac_times) != result.njev:
                raise AssertionError(f'Jacobian timer counted {len(jac_times)} calls; solver reported {result.njev}')
        else:
            result = original(*args, **kwargs)
        records.append(dict(effective_options=serializable(effective),
                            default_ftol=inspect.signature(original).parameters['ftol'].default,
                            default_xtol=inspect.signature(original).parameters['xtol'].default,
                            default_gtol=inspect.signature(original).parameters['gtol'].default,
                            status=int(result.status), success=bool(result.success),
                            nfev=int(result.nfev), njev=int(result.njev), cost=float(result.cost)))
        if jac_times:
            records[-1]['jacobian_seconds_per_call'] = jac_times
        return result

    def forbidden(*args, **kwargs):
        raise AssertionError('New SIFT extraction forbidden: existing matching h10 must be reused')

    if plan.get('detector_transport_sha256'):
        source = out/'audit_support/independent_paint_workers.py'
        if digest(source) != plan['detector_transport_sha256']:
            raise AssertionError('Study detector transport changed')
        spec = importlib.util.spec_from_file_location('study_detector_transport', source)
        transport = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(transport)
        pipeline.measure_frames = transport.measure_frames
    verify_protected(out)
    with patch.object(solver, 'least_squares', capture), patch.object(cv2, 'SIFT_create', forbidden):
        pipeline.run(out/variant, case)
    environment['loaded_modules_after_run'] = audit_imports((out/variant/'run_record').resolve())
    write_json(out/variant/case/'runtime_audit.json', dict(environment=environment, least_squares=records,
               protected=verify_protected(out), matching_reused=True, matching_measured_this_run=False,
               match_sha256=plan['match_sha256'],runner_sha256=digest(__file__),runner_file=str(Path(__file__).resolve())))
    if len(records) != 2:
        raise AssertionError(f'Expected exactly stage1/stage2, got {len(records)} solves')


def run_child(out, variant, case, cpu, probe=False):
    if not (out/variant/'plan.json').is_file():
        raise FileNotFoundError(f'Prepare {variant} first')
    if not probe and (out/variant/case).exists():
        raise FileExistsError(out/variant/case)
    runner,runner_sha=archive_runner(out)
    command = [sys.executable, str(runner), '_worker', '--out', str(out.resolve()),
               '--variant', variant, '--case', case, '--cpu', str(cpu)]
    if probe:
        command.append('--probe')
    logfile = out/variant/('import_probe.log' if probe else f'{case}.log')
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    env['JOIN_RUNTIME_PROJECT'] = str(PROJECT.resolve())
    start = perf_counter()
    with logfile.open('w', encoding='utf-8') as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env, check=False)
    elapsed = perf_counter()-start
    if result.returncode:
        raise RuntimeError(f'{variant}/{case} exited {result.returncode}; see {logfile}')
    if not probe:
        timing_path = out/variant/case/'timing.json'
        timing = read_json(timing_path)
        timing.update(subprocess_wall_seconds=elapsed, matching_reused=True, matching_measured_this_run=False,
                      matching_reused_sha256=read_json(out/'protocol.json')['match_sha256'],runner_sha256=runner_sha,
                      runner_file=str(runner))
        write_json(timing_path, timing)
    print(json.dumps(dict(variant=variant, case=case, probe=probe, subprocess_wall_seconds=elapsed, log=str(logfile))), flush=True)


def recursive_comparison(left, right):
    import numpy as np
    differences = []
    checked = 0
    max_delta = 0.

    def walk(a, b, path):
        nonlocal checked, max_delta
        checked += 1
        if isinstance(a, dict) and isinstance(b, dict):
            if a.keys() != b.keys():
                differences.append(dict(path=path, reason='keys', left=list(map(str,a)), right=list(map(str,b))))
            for key in a.keys() & b.keys():
                walk(a[key], b[key], f'{path}/{key}')
        elif isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
            if len(a) != len(b):
                differences.append(dict(path=path, reason='length', left=len(a), right=len(b)))
            for i, (x,y) in enumerate(zip(a,b)):
                walk(x,y,f'{path}/{i}')
        elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            aa, bb = np.asarray(a), np.asarray(b)
            if aa.shape != bb.shape:
                differences.append(dict(path=path, reason='shape', left=list(aa.shape), right=list(bb.shape)))
            elif not np.array_equal(aa, bb, equal_nan=True):
                item = dict(path=path, reason='array_values', shape=list(aa.shape))
                if aa.dtype.kind in 'fiu' and bb.dtype.kind in 'fiu':
                    delta = np.abs(aa.astype(float)-bb.astype(float))
                    finite = delta[np.isfinite(delta)]
                    item['max_abs_delta'] = float(finite.max()) if finite.size else None
                    if finite.size:max_delta=max(max_delta, float(finite.max()))
                    item['different_elements'] = int(np.count_nonzero(aa != bb))
                differences.append(item)
        elif a != b:
            item=dict(path=path,reason='value',left=serializable(a),right=serializable(b))
            if isinstance(a,(int,float,np.number)) and isinstance(b,(int,float,np.number)):
                change=float(abs(a-b));item['abs_delta']=change;max_delta=max(max_delta,change)
            differences.append(item)
    walk(left,right,'')
    return dict(exact=not differences, checked_nodes=checked, mismatch_count=len(differences),
                max_numeric_abs_delta=max_delta, first_differences=differences[:120])


def stats(values):
    import numpy as np
    data=np.asarray(values,dtype=float)
    return dict(n=int(data.size), mean_px=float(data.mean()), p90_px=float(np.percentile(data,90)),
                max_px=float(data.max())) if data.size else dict(n=0)


def pixel_metrics(folder, sample_cache, helper):
    import numpy as np
    # compare() has already isolated the baseline snapshot, which can have either layout.
    if 'joinestimate.geometry.pitch_geometry' in sys.modules:
        from joinestimate.geometry.pitch_geometry import global_world, segment_world, circle_world
        from joinestimate.solver.projected_circle import normal_pixel_distance
    else:
        from pitch_geometry import global_world, segment_world, circle_world
        from projected_circle import normal_pixel_distance
    from utils import project, unproject
    model=read_json(folder/'model.json')
    cameras={int(c['frame_id']):c for c in np.load(folder/'refined_frames.npy',allow_pickle=True)}
    ids=sample_cache['frame_ids'];kw=sample_cache['estimate_kwargs'];gb=kw['gb_matching_dict']
    global_errors=[]
    for i,fid in enumerate(ids):
        c=cameras[fid]
        world=global_world(gb['pts3d'][i],gb['kpidx'][i],model['width_m'],model['length_m'])
        global_errors.extend(np.linalg.norm(project(world,c['K'],c['w2c'],c['dist_coeffs'])-gb['pts2d'][i],axis=1))
    local=[];local_by_weight={}
    for edge,(p,q) in kw['loc_matching_dict'].items():
        ca,cb=[cameras[ids[index]] for index in edge]
        poses=[]
        for c in (ca,cb):
            pose=c['w2c'].copy();pose[:3,3]=0.;poses.append(pose)
        r1,_=unproject(p,ca['K'],poses[0],ca['dist_coeffs'],grounding=False)
        r2,_=unproject(q,cb['K'],poses[1],cb['dist_coeffs'],grounding=False)
        errors=.5*(np.linalg.norm(project(r1,cb['K'],poses[1],cb['dist_coeffs'])-q,axis=1)+
                   np.linalg.norm(project(r2,ca['K'],poses[0],ca['dist_coeffs'])-p,axis=1))
        local.extend(errors)
        weights=np.asarray(sample_cache['loc_residual_weights'][edge])
        for weight in np.unique(weights):
            local_by_weight.setdefault(str(float(weight)),[]).extend(errors[weights==weight])
    lines={};per_frame=[]
    for fid,marks in zip(ids,kw['paired_lines_lst'],strict=True):
        c=cameras[fid]
        for label,mark in marks.items():
            points=np.asarray(mark['2d_pts'])
            if 'circle' in label:
                values=abs(normal_pixel_distance(points,circle_world(mark['3d_circle'],model['width_m'],model['length_m']),
                           c['K'],c['w2c'],c['dist_coeffs']))
            else:
                curve=helper.ProjectedSegment(c,segment_world(mark['3d_line'],model['width_m'],model['length_m']))
                values=[]
                for x,y in points:
                    roots=(curve.uv_derivative_product-x*curve.du-y*curve.dv).roots()
                    positions=roots.real[abs(roots.imag)<1.e-8]
                    z0,z1=curve.xyz[:,2]
                    positions=positions[((1-positions)*z1+positions*z0)>1.e-10]
                    if not len(positions):raise ValueError(f'No exact nearest projected line: {fid}/{label}')
                    values.append(float(np.min(np.hypot(curve.u(positions)-x,curve.v(positions)-y))))
            lines.setdefault(label,[]).extend(values)
            per_frame.append(dict(frame_id=fid,label=label,**stats(values)))
    return dict(global_points=stats(global_errors),sift=stats(local),
                sift_by_residual_multiplier={k:stats(v) for k,v in local_by_weight.items()},
                markings={label:stats(values) for label,values in lines.items()},
                all_markings=stats([x for values in lines.values() for x in values]),per_frame_markings=per_frame,
                definitions='Unweighted native pixels; SIFT mean of two rotation-only transfers. Straight markings use exact polynomial normal distance to the supporting projected line; circles use native normal pixels. Both camera fits are scored on each identical sample set.')


def parameter_delta(left,right):
    import numpy as np
    a,b=[read_json(folder/'model.json') for folder in (left,right)]
    frames=[{int(f['frame_id']):f for f in np.load(folder/'refined_frames.npy',allow_pickle=True)} for folder in (left,right)]
    tripod=np.asarray(b['tripod_params'])-a['tripod_params']
    camera=np.array([frames[1][fid]['camera_params']-c['camera_params'] for fid,c in frames[0].items()])
    focal=np.array([100*(frames[1][fid]['K'][0,0]/c['K'][0,0]-1) for fid,c in frames[0].items()])
    k1=np.array([frames[1][fid]['dist_coeffs'][0]-c['dist_coeffs'][0] for fid,c in frames[0].items()])
    return dict(length_m=b['length_m']-a['length_m'],width_m=b['width_m']-a['width_m'],
                tripod_xyz_m_and_roll_deg=tripod.tolist(),center_shift_m=float(np.linalg.norm(tripod[:3])),
                camera_fovy_pan_tilt_max_abs_deg=np.rad2deg(abs(camera).max(axis=0)).tolist(),
                focal_max_abs_percent=float(abs(focal).max()),k1_max_abs=float(abs(k1).max()),
                polynomial_delta=(np.asarray(b['distort_params'])-a['distort_params']).tolist())


def algorithm_options(record):
    """Normalize early captures against the same installed SciPy signature.

    Early runner versions recorded explicit kwargs and separately recorded default
    tolerances. The frozen fit call uses default 2-point Jacobians. Do not pretend
    their omitted CSR data hash was captured; raw solver_options retains that gap.
    """
    from scipy.optimize import least_squares
    defaults={name:serializable(parameter.default) for name,parameter in inspect.signature(least_squares).parameters.items()
              if parameter.default is not inspect.Parameter.empty and name not in ('fun','x0','jac_sparsity')}
    defaults.update({k:v for k,v in record['effective_options'].items() if k!='jac_sparsity'})
    for name in ('ftol','xtol','gtol'):
        if 'default_'+name in record and name not in record['effective_options']:
            defaults[name]=record['default_'+name]
    return defaults


def environment_settings(audit):
    return {k:v for k,v in audit['environment'].items() if k not in ('loaded_modules','loaded_modules_after_run')}


def compare(out,cpu):
    bootstrap(out,'baseline',cpu)
    import numpy as np
    spec=importlib.util.spec_from_file_location('runtime_projection_audit',out/'audit_support/straight_projection_errors.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    archived,runner_sha=archive_runner(out)
    result=dict(protected=verify_protected(out),matching=read_json(out/'protocol.json')['matching'],cases={},
                comparison_runner=dict(file=str(archived),sha256=runner_sha),
                early_capture_note='Early capture defaults are normalized from the same pinned SciPy. Missing original CSR data hashes remain explicit in raw solver_options and are not fabricated.')
    rows=[]
    for case in CASES:
        roots=[out/v/case for v in VARIANTS]
        audits=[read_json(r/'runtime_audit.json') for r in roots]
        times=[read_json(r/'timing.json') for r in roots]
        item=dict(initial_state=recursive_comparison(*[read_json(r/'initial.json') for r in roots]),
                  solver_settings=recursive_comparison(audits[0]['least_squares'][0]['effective_options'],audits[1]['least_squares'][0]['effective_options']),
                  environment=recursive_comparison(*map(environment_settings,audits)),
                  timings={v:t for v,t in zip(VARIANTS,times)},stages={})
        for index,stage in enumerate(('stage1','stage2')):
            folders=[r/stage for r in roots]
            models=[read_json(folder/'model.json') for folder in folders]
            caches=[np.load(folder/CACHE,allow_pickle=True).item() for folder in folders]
            fixed=[]
            for cache in caches:
                kw=cache['estimate_kwargs']
                settings={k:v for k,v in kw.items() if k not in
                          ('paired_lines_lst','camera_params_init','tripod_params_init','distort_params_init')}
                fixed.append(dict(frame_ids=cache['frame_ids'],settings=settings,loc_residual_weights=cache['loc_residual_weights'],
                                  pitch_options={k:v for k,v in cache['pitch_width_options'].items() if k not in ('width_m','length_m')}))
            sampling=recursive_comparison(caches[0]['estimate_kwargs']['paired_lines_lst'],caches[1]['estimate_kwargs']['paired_lines_lst'])
            entry=dict(protocol=recursive_comparison(*fixed),sampling=sampling,
                       solver_options=recursive_comparison(audits[0]['least_squares'][index]['effective_options'],audits[1]['least_squares'][index]['effective_options']),
                       solver_configuration=recursive_comparison(*[algorithm_options(audit['least_squares'][index]) for audit in audits]),
                       parameter_change=parameter_delta(*folders),
                       models={v:{k:m.get(k) for k in ('cost','block_costs','observations','nfev','njev','residual_calls','solve_seconds',
                                'optimality','termination','parameter_count','residual_count','global_reprojection_px','length_m','width_m')}
                               for v,m in zip(VARIANTS,models)})
            if stage=='stage1':
                entry['complete_initial_state']=recursive_comparison(*[dict(
                    camera=cache['estimate_kwargs']['camera_params_init'],tripod=cache['estimate_kwargs']['tripod_params_init'],
                    distortion=cache['estimate_kwargs']['distort_params_init'],pitch_options=cache['pitch_width_options']) for cache in caches])
            if stage=='stage2':
                entry['sampling_by_frame']=[dict(frame_id=fid,**recursive_comparison(a,b)) for fid,a,b in
                    zip(caches[0]['frame_ids'],caches[0]['estimate_kwargs']['paired_lines_lst'],caches[1]['estimate_kwargs']['paired_lines_lst'],strict=True)]
                entry['pixel_metrics_on_common_sample_sets']={pool:{variant:pixel_metrics(folder,cache,helper)
                    for variant,folder in zip(VARIANTS,folders)} for pool,cache in zip(('baseline_samples','optimized_samples'),caches)}
            item['stages'][stage]=entry
            for variant,model,timing in zip(VARIANTS,models,times):
                rows.append(dict(case=case,stage=stage,variant=variant,cost=model['cost'],nfev=model['nfev'],njev=model['njev'],
                                 residual_calls=model['residual_calls'],solve_seconds=model['solve_seconds'],length_m=model['length_m'],width_m=model['width_m'],
                                 global_cost=model['block_costs'].get('global',0.),sift_cost=model['block_costs'].get('local',0.),
                                 straight_cost=model['block_costs'].get('straight',0.),circle_cost=model['block_costs'].get('arc',0.),
                                 global_reprojection_px=model['global_reprojection_px'],line_points=model['observations']['line_points'],
                                 detection_seconds=timing['detection_seconds'],total_wall_seconds=timing['total_wall_seconds']))
        result['cases'][case]=item
    result['all_protocols_identical']=all(c['initial_state']['exact'] and c['environment']['exact'] and
        c['stages']['stage1']['complete_initial_state']['exact'] and all(s['protocol']['exact'] and s['solver_configuration']['exact']
        for s in c['stages'].values()) for c in result['cases'].values())
    result['all_sampling_identical']=all(c['stages']['stage2']['sampling']['exact'] for c in result['cases'].values())
    write_json(out/'comparison.json',result)
    with (out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(dict(comparison=str(out/'comparison.json'),protocols_identical=result['all_protocols_identical'],
                          sampling_identical=result['all_sampling_identical'],protected=result['protected'])),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('step',choices=('prepare','probe','run','run-all','compare','_worker'))
    p.add_argument('--out',type=Path,default=DEFAULT_OUT)
    p.add_argument('--variant',choices=(*VARIANTS,'all'),default='all')
    p.add_argument('--case',choices=CASES,default='raw_original')
    p.add_argument('--cpu',type=int,default=24)
    p.add_argument('--probe',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args();a.out=a.out.resolve()
    if a.step=='prepare':prepare(a.out,a.variant)
    elif a.step=='compare':compare(a.out,a.cpu)
    elif a.step=='run-all':
        # Fixed, balanced sequential order avoids competition between the replays.
        for variant,case in (('baseline','raw_original'),('optimized','raw_original'),('optimized','mount_plus'),('baseline','mount_plus')):
            run_child(a.out,variant,case,a.cpu)
    elif a.step in ('probe','run'):
        if a.variant=='all':p.error('Choose a single --variant for probe/run')
        run_child(a.out,a.variant,a.case,a.cpu,probe=a.step=='probe')
    else:
        if a.variant=='all':p.error('Worker requires a single variant')
        worker(a.out,a.variant,a.case,a.cpu,a.probe)


if __name__=='__main__':main()
