"""Replay both 52-frame cases, changing only grouped numerical Jacobian evaluation."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.run_parallel_batch_study import DATA, WORKER_CPUS, load_harness, prepare


PREVIOUS = DATA / 'runtime_parallel_batch' / 'optimized'
OUT = DATA / 'runtime_partial_jacobian' / 'paired_runs'
JACOBIAN_MODULE = 'joinestimate/solver/partial_numeric_jacobian.py'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('prepare', 'probe', 'run', 'compare'))
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--variant', choices=('baseline', 'optimized'), default='baseline')
    parser.add_argument('--case', choices=('raw_original', 'mount_plus'), default='raw_original')
    args = parser.parse_args()
    out = args.out.resolve()
    harness = load_harness(out)
    if args.step == 'prepare':
        source = Path(__file__).resolve().parent / 'performance/independent_paint_workers.py'
        frozen = out/'audit_support'/source.name
        frozen.parent.mkdir(exist_ok=True)
        if not frozen.exists():
            shutil.copyfile(source, frozen)
        if harness.digest(frozen) != harness.digest(source):
            raise ValueError('Use the same frozen transport in both variants')
        prepare(harness, out, args.variant, prior=PREVIOUS, baseline_cpus=WORKER_CPUS,
                added_modules=(JACOBIAN_MODULE,), plan_options={
                    'partial_jacobian': args.variant == 'optimized',
                    'measure_jacobian': True,
                    'detector_transport_sha256': harness.digest(frozen),
                })
    elif args.step == 'compare':
        compare(harness, out)
    else:
        harness.run_child(out, args.variant, args.case, 24, probe=args.step == 'probe')


def compare(harness, out):
    # The archived analysis process has the same import isolation as the fits.
    # Keep the current orchestration module out of that interpreter entirely.
    subprocess.run([sys.executable, str(harness.__file__), 'compare', '--out', str(out),
                    '--cpu', '24'], check=True)
    report = harness.read_json(out / 'comparison.json')
    checks = []
    expected_transport = harness.read_json(out/'baseline/plan.json').get('detector_transport_sha256')
    for case, result in report['cases'].items():
        audits = [harness.read_json(out / variant / case / 'runtime_audit.json')
                  for variant in harness.VARIANTS]
        if expected_transport:
            for variant in harness.VARIANTS:
                workers = result['timings'][variant]['detection_worker_details']
                if (len(workers) != 4 or len({w['pid'] for w in workers}) != 4
                        or sorted(w['cpu_affinity'] for w in workers) != [[cpu] for cpu in WORKER_CPUS]
                        or not all(w['transport_sha256'] == expected_transport and w['opencv_threads'] == 1
                                   and Path(w['module_file']).is_relative_to(out/variant/'run_record')
                                   for w in workers)):
                    raise AssertionError(f'{variant}/{case} detector pool mismatch')
        for idx, (stage, entry) in enumerate(result['stages'].items()):
            options = [dict(a['least_squares'][idx]['effective_options']) for a in audits]
            methods = [o.pop('jac') for o in options]
            settings = harness.recursive_comparison(*options)
            entry['jacobian_methods'] = methods
            entry['solver_options_except_jac'] = settings
            for variant, audit in zip(harness.VARIANTS, audits):
                timings = audit['least_squares'][idx]['jacobian_seconds_per_call']
                entry['models'][variant]['jacobian_total_seconds'] = sum(timings)
                entry['models'][variant]['jacobian_call_seconds'] = timings
                entry['models'][variant]['partial_jacobian_stats'] = harness.read_json(
                    out / variant / case / stage / 'model.json').get('partial_jacobian_stats')
            checks.append(settings['exact'] and methods[0] == '2-point' and methods[1] != methods[0]
                          and entry['protocol']['exact'])
        checks.extend([result['initial_state']['exact'], result['environment']['exact'],
                       result['stages']['stage1']['complete_initial_state']['exact']])
    report['same_protocol_except_jacobian'] = all(checks)
    report['detector_transport_sha256'] = expected_transport
    harness.write_json(out / 'comparison.json', report)
    if not report['same_protocol_except_jacobian']:
        raise AssertionError('Detected a protocol difference outside the tested Jacobian strategy')
    print('Verified identical solver settings, initial states and fixed observations except for the Jacobian implementation.')


if __name__ == '__main__':
    main()
