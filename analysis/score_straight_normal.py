"""Compare exact native-pixel marking errors and frozen held-out paint for line energy trials."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(1, str(PROJECT/'analysis'))

import cv2
import numpy as np
import analysis.score_joint_dimensions as scoring
from analysis.run_straight_normal import DEST, PREVIOUS
from straight_line_residual import signed_pixel_normal


def main():
    cv2.setNumThreads(1)
    caches, graphs = scoring.observations()
    refs, reserve, hashes = scoring.frozen_inputs()
    out = DEST/'comparison'
    out.mkdir(parents=True, exist_ok=True)
    summaries = {}
    scoring.TAGS = ('baseline', 'normal')
    for condition in ('full', 'held'):
        groups, projectors = {}, {}
        for family in scoring.TAGS:
            folder = DEST/family/condition
            destination = out/family/condition
            destination.mkdir(parents=True, exist_ok=True)
            mapper = scoring.Projection(folder, caches[condition], caches['full'])
            summary = scoring.score_one(folder, destination, caches['full'], caches['held'], refs, graphs, hashes, caches[condition])
            summary['length_m'] = mapper.pitch.length_m
            groups[family] = scoring.primary_sites(destination)
            groups[family]['reserve'] = scoring.reserve_sites(mapper, reserve, caches[condition])
            summary['sift_percentiles'] = scoring.sift_percentiles(mapper, caches['full'], graphs)
            summary['clearance'] = scoring.site_clearances(groups[family], caches[condition])
            summary['reserve'] = {key:scoring.metrics([r for r in groups[family]['reserve'] if r['frame'] == fid])
                                  for key, fid in (('39934',39934), ('52006',52006), ('52038',52038),
                                                   ('52055',52055), ('52104',52104), ('8442',8442), ('14414',14414))}
            scoring.write_json(destination/'score.json', summary)
            summaries[family+'/'+condition] = summary
            projectors[family] = mapper
        for name in ('near', 'circle', 'boxes'):
            scoring.draw_plate(out/f'{name}_{condition}.png', condition, name,
                               {k:v[name] for k,v in groups.items()}, projectors)
    snapshot = out/'eval_line_samples.py'
    shutil.copyfile(PREVIOUS/'line_constraint_errors.py', snapshot)
    spec = importlib.util.spec_from_file_location('line_samples', snapshot)
    samples = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(samples)
    samples.ROOT = DEST
    sample_summary, sample_rows = {}, []
    for family in scoring.TAGS:
        rows, summary = samples.run(family)
        sample_rows.extend(rows)
        sample_summary[family] = summary
    scoring.write_json(out/'line_samples.json', sample_summary)
    scoring.write_csv(out/'line_samples.csv', sample_rows)
    scoring.write_json(out/'scores.json', summaries)
    # Verify the first-order residual against exact normal distances at the final fit.
    mapper = projectors['normal']
    full_mapper = scoring.Projection(DEST/'normal/full', caches['full'], caches['full'])
    approximation = []
    for fid, marks in zip(caches['full']['frame_ids'], caches['full']['estimate_kwargs']['paired_lines_lst'], strict=True):
        cam = full_mapper.cams[fid]
        for label, mark in marks.items():
            if 'circle' in label:
                continue
            approximate = abs(signed_pixel_normal(mark['2d_pts'], full_mapper.pitch.segment(mark['3d_line']),
                                                  cam['K'], cam['w2c'], cam['dist_coeffs']))
            exact = np.array([r['normal_error_px'] for r in sample_rows
                              if r['model']=='normal' and r['frame_id']==fid and r['label']==label])
            approximation.extend(abs(approximate-exact))
    scoring.write_json(out/'first_order_audit.json', dict(points=len(approximation),
        mean_abs_difference_px=float(np.mean(approximation)), max_abs_difference_px=float(np.max(approximation))))
    print(json.dumps({k:dict(near=v['focus']['near_block52']['mae_px'],
        circle=v['focus']['arc_three']['mae_px'], global_px=v['global_anchors']['all']['mae_px'],
        sift=v['sift']['bbox_all']['mean_px']) for k,v in summaries.items()}, indent=2), flush=True)


if __name__ == '__main__':
    main()
