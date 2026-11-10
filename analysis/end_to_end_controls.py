"""Separate a poor detection set from continuous optimization starts and frozen near weighting."""
import argparse
import copy
import json
from pathlib import Path
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
sys.path.insert(1,str(PROJECT/'analysis'))

import numpy as np
from analysis.end_to_end_initialization import OUT,SOURCE
from analysis.calibration_cache import CACHE_PATH
from shared_pitch_width import fit,write_fit,frozen_near_rows,file_digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind',choices=('good_start','good_metric'))
    args=parser.parse_args()
    source=OUT/'mount_plus'
    saved=np.load(source/CACHE_PATH,allow_pickle=True).item()
    reference=np.load(SOURCE/CACHE_PATH,allow_pickle=True).item()
    kw=saved['estimate_kwargs']
    for key in ('camera_params_init','tripod_params_init','distort_params_init'):
        kw[key]=reference['estimate_kwargs'][key].copy()
    saved['pitch_width_options']=copy.deepcopy(reference['pitch_width_options'])
    if args.kind=='good_metric':
        saved['near_weight_reference']=frozen_near_rows(saved)
    case='control_mount_plus_'+args.kind
    target=OUT/case
    target.mkdir(exist_ok=False)
    (target/CACHE_PATH).parent.mkdir(parents=True)
    np.save(target/CACHE_PATH,saved)
    fitted,report,rows=fit(saved,**saved['pitch_width_options'])
    old=json.loads((source/'model.json').read_text(encoding='utf-8'))
    report.update({key:old[key] for key in ('condition','observations','match_sha256','match_result')})
    report.update(case=case,detection_seconds=0., reused_sampling_from=str(source),
                  solver_cache_sha256=file_digest(target/CACHE_PATH),
                  note='Original good camera, tripod, lens and dimensions start on the 194-point mount_plus sampling set.',
                  recomputed_near_metric=args.kind=='good_metric')
    write_fit(target,saved,fitted,report,rows)
    print(json.dumps({key:report[key] for key in ('case','length_m','width_m','cost','global_reprojection_px')}),flush=True)


if __name__=='__main__':
    main()
