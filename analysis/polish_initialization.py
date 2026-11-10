"""Continue a stress-test solution using its final camera/lens/geometry as the new start."""
import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(1, str(PROJECT/'analysis'))

import numpy as np
from analysis.calibration_cache import CACHE_PATH
from shared_pitch_width import fit, file_digest, write_fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    source = args.source
    target = source.with_name(source.name+'_polish')
    if target.exists():
        raise FileExistsError(target)
    saved = np.load(source/CACHE_PATH, allow_pickle=True).item()
    model = json.loads((source/'model.json').read_text(encoding='utf-8'))
    with np.load(source/'refined_result.npz') as result:
        kw = saved['estimate_kwargs']
        kw['camera_params_init'] = result['camera_params']
        kw['tripod_params_init'] = result['tripod_params']
        kw['distort_params_init'] = result['distort_params']
        saved['pitch_width_options'].update(length_m=float(result['pitch_length_m']), width_m=float(result['pitch_width_m']))
    target.mkdir()
    (target/CACHE_PATH).parent.mkdir(parents=True)
    np.save(target/CACHE_PATH, saved)
    fitted, report, rows = fit(saved, **saved['pitch_width_options'])
    report.update({k:model[k] for k in ('condition', 'observations', 'match_sha256', 'match_result', 'family')})
    report.update(case=source.name+'_polish', resumed_from=str(source), original_cost=model['cost'],
                  solver_cache_sha256=file_digest(target/CACHE_PATH))
    write_fit(target, saved, fitted, report, rows)
    print(json.dumps({k:report[k] for k in ('case', 'cost', 'length_m', 'width_m', 'nfev', 'solve_seconds')}), flush=True)


if __name__ == '__main__':
    main()
