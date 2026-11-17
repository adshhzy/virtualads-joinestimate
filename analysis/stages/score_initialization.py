"""Evaluate every multistart fit on identical exact line and frozen-paint measurements."""
import csv
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

import numpy as np
from analysis.stages.initialization_study import OUT, PREVIOUS, CASES, FAMILIES
import analysis.geometry.score_joint_dimensions as scoring
from analysis.lines.straight_projection_errors import ProjectedSegment
from joinestimate.geometry.pitch_geometry import PENALTY_ARC_LABELS
from joinestimate.solver.projected_circle import normal_pixel_distance, penalty_arc_pixel_residual


def exact_line_distance(curve, point):
    x, y = point
    roots = (curve.uv_derivative_product-x*curve.du-y*curve.dv).roots()
    positions = roots.real[abs(roots.imag) < 1.e-8]
    z0, z1 = curve.xyz[:, 2]
    positions = positions[((1-positions)*z1+positions*z0) > 1.e-10]
    if not len(positions):
        raise ValueError('No front-facing nearest line projection.')
    return float(np.min(np.hypot(curve.u(positions)-x, curve.v(positions)-y)))


def line_metrics(mapper, cache):
    groups = {}
    for fid, marks in zip(cache['frame_ids'], cache['estimate_kwargs']['paired_lines_lst'], strict=True):
        cam = mapper.cams[fid]
        for label, mark in marks.items():
            points = mark['2d_pts']
            if label in PENALTY_ARC_LABELS:
                nominal = mark['3d_circle']
                offset = penalty_arc_pixel_residual(points, mapper.pitch.circle(nominal),
                                                   cam['K'], cam['w2c'], cam['dist_coeffs'],
                                                   interval=mapper.pitch.arc_angles(nominal))
                distances = np.linalg.norm(offset, axis=1)
            elif 'circle' in label:
                distances = abs(normal_pixel_distance(points, mapper.pitch.circle(mark['3d_circle']),
                                 cam['K'], cam['w2c'], cam['dist_coeffs']))
            else:
                curve = ProjectedSegment(cam, mapper.pitch.segment(mark['3d_line']))
                distances = [exact_line_distance(curve, point) for point in points]
            groups.setdefault(label, []).extend(map(float, distances))
    return {label:dict(n=len(values), mean_px=float(np.mean(values)), p90_px=float(np.percentile(values, 90)))
            for label, values in groups.items()}


def parameter_difference(mapper, reference):
    a, b = mapper.model, reference.model
    tripod = np.asarray(a['tripod_params'])-b['tripod_params']
    camera_changes = np.array([100*(mapper.cams[f]['K'][0, 0]/reference.cams[f]['K'][0, 0]-1)
                                for f in reference.cams])
    zooms = np.array([c['K'][0, 0]/1080 for c in reference.cams.values()])
    pa, pb = np.asarray(a['distort_params'])[0], np.asarray(b['distort_params'])[0]
    curve_difference = np.polyval(pa, zooms)-np.polyval(pb, zooms)
    angles = []
    for fid in reference.cams:
        relative = mapper.cams[fid]['w2c'][:3, :3] @ reference.cams[fid]['w2c'][:3, :3].T
        angles.append(np.rad2deg(np.arccos(np.clip((np.trace(relative)-1)/2, -1., 1.))))
    return dict(center_difference_m=float(np.linalg.norm(tripod[:3])), roll_difference_deg=float(tripod[3]),
                max_focal_difference_percent=float(np.max(abs(camera_changes))),
                max_orientation_difference_deg=float(max(angles)),
                max_k1_curve_difference=float(np.max(abs(curve_difference))))


def main():
    caches, graphs = scoring.observations()
    refs, reserve, hashes = scoring.frozen_inputs()
    destination = OUT/'evaluation'
    destination.mkdir(exist_ok=True)
    records, details, failures = [], {}, []
    for family in FAMILIES:
        reference = scoring.Projection(PREVIOUS/family/'full', caches['full'], caches['full'])
        cases = ('original', *CASES)
        if (OUT/family/'ptz_large_polish'/'model.json').is_file():
            cases += ('ptz_large_polish',)
        for case in cases:
            folder = PREVIOUS/family/'full' if case == 'original' else OUT/family/case
            if (folder/'failure.json').exists():
                failures.append(json.loads((folder/'failure.json').read_text(encoding='utf-8')))
                continue
            if not (folder/'model.json').exists():
                print('Pending', family, case, flush=True)
                continue
            target = destination/family/case
            target.mkdir(parents=True, exist_ok=True)
            mapper = scoring.Projection(folder, caches['full'], caches['full'])
            summary_path = target/'score.json'
            if summary_path.exists():
                summary = json.loads(summary_path.read_text(encoding='utf-8'))
            else:
                summary = scoring.score_one(folder, target, caches['full'], caches['held'], refs, graphs, hashes, caches['full'])
                summary['lines'] = line_metrics(mapper, caches['full'])
                scoring.write_json(summary_path, summary)
            focus = summary['focus']
            row = dict(family=family, case=case, length_m=mapper.pitch.length_m, width_m=mapper.pitch.width_m,
                       cost=mapper.model['cost'], solve_seconds=mapper.model['solve_seconds'], nfev=mapper.model['nfev'],
                       global_mae_px=summary['global_anchors']['all']['mae_px'],
                       sift_mae_px=summary['sift']['bbox_all']['mean_px'],
                       circle_frozen_px=focus['arc_three']['mae_px'], near39934_frozen_px=focus['target3']['mae_px'],
                       near52_frozen_px=focus['near_block52']['mae_px'],
                       **parameter_difference(mapper, reference))
            for label in ('Side line bottom', 'Side line left', 'Side line right',
                          'Big rect. left main', 'Big rect. right main', 'Middle circle'):
                row[label] = summary['lines'][label]['mean_px']
            values = summary['lines']
            row['all_markings_mae_px'] = sum(v['n']*v['mean_px'] for v in values.values())/sum(v['n'] for v in values.values())
            records.append(row)
            details[family+'/'+case] = row
            print(json.dumps({k:row[k] for k in ('family', 'case', 'cost', 'length_m', 'width_m', 'global_mae_px')}), flush=True)
    scoring.write_json(OUT/'summary.json', dict(results=details, failures=failures))
    scoring.write_csv(OUT/'summary.csv', records)


if __name__ == '__main__':
    main()
