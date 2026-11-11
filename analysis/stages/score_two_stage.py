"""Evaluate two-stage calibration and direct detection on common pixels and native sampling."""
import argparse
import json
import os
from pathlib import Path
import sys

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

import cv2
import numpy as np
import analysis.geometry.score_joint_dimensions as scoring
from joinestimate.solver.calibration_cache import CACHE_PATH
from analysis.stages.end_to_end_initialization import ALL_CASES, DATA
from analysis.stages.score_end_to_end_initialization import CRITICAL, FOCUS, point_audit
from analysis.stages.score_initialization import line_metrics
from analysis.lines.straight_projection_errors import ProjectedSegment
from joint_refine_estimate import load_warmup_data
from joinestimate.geometry.pitch_result import ResultPitch
from joinestimate.solver.projected_circle import normal_pixel_distance
from soccer_lsd import SoccerLSD

OUT = DATA / 'joint_refine_result_two_stage'
DIRECT = DATA / 'joint_refine_result_end_to_end_initialization'
PUBLISHED = DATA / 'joint_refine_result_straight_normal/baseline/full'


def verify_absolute_observations(training, common):
    """Detection may change marking rows, while absolute and pairwise data stay exact."""
    if training['frame_ids'] != common['frame_ids'] or len(training['frame_ids']) != 52:
        raise ValueError('Expected identical 52-frame order.')
    wanted, actual = (cache['estimate_kwargs'] for cache in (common, training))
    if wanted['gb_matching_dict'].keys() != actual['gb_matching_dict'].keys():
        raise ValueError('Global landmark representations differ.')
    for key in wanted['gb_matching_dict']:
        for left, right in zip(wanted['gb_matching_dict'][key], actual['gb_matching_dict'][key], strict=True):
            np.testing.assert_array_equal(left, right)
    if wanted['loc_matching_dict'].keys() != actual['loc_matching_dict'].keys():
        raise ValueError('SIFT edge membership differs.')
    for edge, pair in wanted['loc_matching_dict'].items():
        np.testing.assert_array_equal(pair, actual['loc_matching_dict'][edge])
        np.testing.assert_array_equal(common['loc_residual_weights'][edge], training['loc_residual_weights'][edge])
    for key in ('global_points_total_weights', 'local_points_total_weights', 'line_points_total_weights',
                'circle_residual', 'lower_residual', 'tripod_prior', 'update_camera_params',
                'update_tripod_params', 'update_distort_params'):
        np.testing.assert_equal(actual.get(key), wanted.get(key))
    if actual.get('straight_residual', 'ground') != 'ground':
        raise ValueError('Expected the current ground straight-line objective.')
    if actual['paired_lines_lst'] is None or len(actual['paired_lines_lst']) != 52:
        raise ValueError('Expected 52 marking dictionaries, including empty stage-1 dictionaries.')


def confusion_52006(case, stage, cache, published_cameras, pitch):
    fid = 52006
    marks = cache['estimate_kwargs']['paired_lines_lst'][cache['frame_ids'].index(fid)]
    points = np.asarray(marks.get('Side line bottom', {}).get('2d_pts', [])).reshape(-1, 2)
    if not len(points):
        return []
    camera = published_cameras[fid]
    nominal = SoccerLSD().lines_dict_3d['Side line bottom']
    near = ProjectedSegment(camera, pitch.segment(nominal))
    circle = abs(normal_pixel_distance(points, pitch.circle((np.zeros(3), 9.15)),
                 camera['K'], camera['w2c'], camera['dist_coeffs']))
    rows = []
    for index, point in enumerate(points):
        distance = near.nearest(point)['dist_px']
        rows.append(dict(case=case, stage=stage, frame_id=fid, index=index,
                         x=float(point[0]), y=float(point[1]), near_reference_distance_px=distance,
                         circle_reference_distance_px=float(circle[index]),
                         likely_circle_misassociation=bool(circle[index] < 12. and distance > circle[index] + 10.)))
    return rows


def score(folder, target, common, held, graphs, refs, hashes):
    model = json.loads((folder / 'model.json').read_text(encoding='utf-8'))
    if model['parameter_count'] != 166 or model['width_mode'] != 'joint' or model['length_mode'] != 'joint':
        raise ValueError('Expected all 166 free PTZ/shared-pitch parameters.')
    if folder.name == 'stage2' and model['near_gain'] != 2.:
        raise ValueError('Second-stage near-line gain differs from the current strong configuration.')
    cache = np.load(folder / CACHE_PATH, allow_pickle=True).item()
    verify_absolute_observations(cache, common)
    mapper = scoring.Projection(folder, cache, common)
    target.mkdir(parents=True, exist_ok=True)
    path = target / 'score.json'
    if path.exists():
        summary = json.loads(path.read_text(encoding='utf-8'))
        valid = summary.get('model_sha256') == scoring.digest(folder / 'model.json')
    else:
        valid = False
    if not valid:
        summary = scoring.score_one(folder, target, common, held, refs, graphs, hashes, cache)
        summary['common_lines'] = line_metrics(mapper, common)
        summary['own_lines'] = line_metrics(mapper, cache)
        summary['sift_percentiles'] = scoring.sift_percentiles(mapper, common, graphs)
        summary['absolute_observations_verified'] = True
        scoring.write_json(path, summary)
    return model, cache, mapper, summary


def summarize(case, stage, model, cache, mapper, summary):
    focus = summary['focus']
    row = dict(case=case, stage=stage, length_m=mapper.pitch.length_m, width_m=mapper.pitch.width_m,
               samples=sum(len(mark['2d_pts']) for marks in cache['estimate_kwargs']['paired_lines_lst']
                           for mark in marks.values()),
               line_frames=sum(bool(marks) for marks in cache['estimate_kwargs']['paired_lines_lst']),
               solve_seconds=model['solve_seconds'], near39934=focus['target3']['mae_px'],
               near52=focus['near_block52']['mae_px'], circle=focus['arc_three']['mae_px'],
               left_box=focus['box_left_primary']['mae_px'], right_box=focus['box_right_primary']['mae_px'],
               global_px=summary['global_anchors']['all']['mae_px'], sift_px=summary['sift']['bbox_all']['mean_px'],
               sift_p90_px=summary['sift_percentiles']['bbox_all']['p90_px'],
               sift_full_weight_px=summary['sift_percentiles']['residual_scale_1']['mean_px'],
               sift_supplemental_px=summary['sift_percentiles']['residual_scale_0.1']['mean_px'])
    for fid in FOCUS[1:]:
        by_frame = focus['near_by_frame']
        item = by_frame[fid] if fid in by_frame else by_frame[str(fid)]
        row[f'near_{fid}'] = item['mae_px']
    for fid in (8442, 39934, 151438):
        by_frame = focus['arc_by_frame']
        item = by_frame[fid] if fid in by_frame else by_frame[str(fid)]
        row[f'circle_{fid}'] = item['mae_px']
    for label in CRITICAL:
        row[label] = summary['common_lines'][label]['mean_px']
        row[label + '_points'] = sum(len(m[label]['2d_pts']) for m in cache['estimate_kwargs']['paired_lines_lst'] if label in m)
    for fid in FOCUS:
        marks = cache['estimate_kwargs']['paired_lines_lst'][cache['frame_ids'].index(fid)]
        row[f'near_points_{fid}'] = len(marks.get('Side line bottom', {}).get('2d_pts', []))
    samples = summary['common_lines']
    row['all_common_markings_px'] = sum(v['n'] * v['mean_px'] for v in samples.values()) / sum(v['n'] for v in samples.values())
    return row


def comparison_row(case, rows, timing):
    direct, final = rows['direct'], rows['stage2']
    result = dict(case=case)
    fields = ('samples', 'length_m', 'width_m', 'near39934', 'near52', 'circle', 'left_box', 'right_box',
              'global_px', 'sift_px', 'sift_p90_px', 'all_common_markings_px', *CRITICAL)
    for key in fields:
        result['direct_' + key] = direct[key]
        result['two_stage_' + key] = final[key]
        result['delta_' + key] = final[key] - direct[key]
    result['direct_total_seconds'] = timing.get('direct_total_seconds')
    result['stage1_solve_seconds'] = timing.get('stage1_solve_seconds')
    result['detection_seconds'] = timing.get('detection_seconds')
    result['stage2_solve_seconds'] = timing.get('stage2_solve_seconds')
    result['two_stage_total_seconds'] = timing.get('compute_total_seconds')
    a, b = result['direct_total_seconds'], result['two_stage_total_seconds']
    result['total_time_ratio'] = b / a if a is not None and b is not None else None
    result['direct_near52006_circle_confusions'] = direct.get('circle_confusion_52006')
    result['two_stage_near52006_circle_confusions'] = final.get('circle_confusion_52006')
    result['direct_near52006_points'] = direct['near_points_52006']
    result['two_stage_near52006_points'] = final['near_points_52006']
    return result


def report(out, comparisons):
    text = ['# 两阶段流程与直接检测的共同像素评价', '',
            '每个初值组都以相同的原图固定漆心、原有 931 个标线采样坐标、823 个全局点及 15,926 条 SIFT 对应评价。'
            '重新检测带来的采样增删不会改变评分位置。球门线和禁区前沿使用原采样坐标作共同参考，其误差属于固定位置的投影检查。', '',
            '| 初值组 | 直接采样数 → 两阶段 | 39934 px | 四个 52xxx px | 中圈 px | 全局点 px | SIFT px | 总计算秒 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in comparisons:
        def pair(key):
            return f"{row['direct_' + key]:.3f} → {row['two_stage_' + key]:.3f}"
        seconds = (f"{row['direct_total_seconds']:.1f} → {row['two_stage_total_seconds']:.1f}"
                   if row['two_stage_total_seconds'] is not None else '待计时')
        text.append(f"| {row['case']} | {int(row['direct_samples'])} → {int(row['two_stage_samples'])} | "
                    + ' | '.join(pair(k) for k in ('near39934', 'near52', 'circle', 'global_px', 'sift_px'))
                    + f' | {seconds} |')
    text += ['', '总计算时间采用直接方案的 detection_seconds + solve_seconds，与两阶段的 '
             'stage1_solve_seconds + detection_seconds + stage2_solve_seconds 比较。输入读取和结果写入的 wall 时间另存于 timing_summary.json。', '',
             '52006 的中圈误关联诊断使用当前发布标定作固定几何参考。若一个被标为近侧边线的点到中圈不足 12 px，'
             '且到近侧线的距离比到中圈至少大 10 px，记为可能的中圈身份错配。该判据只用于检查，不参与求解。'
             '没有近侧采样的情况同时记录点数为零，不能作为身份正确的证明。', '',
             '[共同误差与计时对比](comparison.csv) · [各阶段完整汇总](stage_summary.csv) · '
             '[逐帧逐线采样变化](sampling_comparison.csv) · [白漆剖面检查](sampling_profiles.csv) · '
             '[52006 误关联逐点检查](association_52006.csv)']
    (out / 'comparison.md').write_text('\n'.join(text) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--case', choices=ALL_CASES)
    parser.add_argument('--direct-only', action='store_true')
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    common_caches, graphs = scoring.observations()
    common = common_caches['full']
    refs, _, hashes = scoring.frozen_inputs()
    records = {int(r['index']): r for r in load_warmup_data(DATA / 'warmup_frames_dir')}
    published_model = json.loads((PUBLISHED / 'model.json').read_text(encoding='utf-8'))
    published_pitch = ResultPitch.read(published_model)
    published_cameras = {int(c['frame_id']): c for c in np.load(PUBLISHED / 'refined_frames.npy', allow_pickle=True)}
    all_rows, comparisons, association_rows, sampling_rows, profile_rows = [], [], [], [], []
    timing_summary, statuses = {}, {}
    for case in ((args.case,) if args.case else ALL_CASES):
        rows, models, caches = {}, {}, {}
        for stage in (('direct',) if args.direct_only else ('direct', 'stage1', 'stage2')):
            folder = DIRECT / case if stage == 'direct' else out / case / stage
            if not (folder / 'model.json').exists():
                print('Pending', case, stage, flush=True)
                statuses[case + '/' + stage] = 'pending'
                continue
            target = out / 'evaluation' / case / stage
            model, cache, mapper, summary = score(folder, target, common, common_caches['held'], graphs, refs, hashes)
            row = summarize(case, stage, model, cache, mapper, summary)
            associations = confusion_52006(case, stage, cache, published_cameras, published_pitch)
            association_rows.extend(associations)
            row['circle_confusion_52006'] = sum(r['likely_circle_misassociation'] for r in associations)
            rows[stage], models[stage], caches[stage] = row, model, cache
            all_rows.append(row)
            statuses[case + '/' + stage] = 'scored'
            print(json.dumps({k: row[k] for k in ('case', 'stage', 'samples', 'near39934', 'near52', 'global_px', 'sift_px')}), flush=True)
        if 'stage2' in rows and 'direct' in rows:
            audit_path = out / 'evaluation' / case / 'sampling_audit.json'
            audit_hashes = dict(stage2_cache_sha256=models['stage2']['solver_cache_sha256'],
                                direct_cache_sha256=models['direct']['solver_cache_sha256'])
            if audit_path.exists():
                audit = json.loads(audit_path.read_text(encoding='utf-8'))
                audit_valid = all(audit.get(key) == value for key, value in audit_hashes.items())
            else:
                audit_valid = False
            if not audit_valid:
                changes, photo = point_audit(case, caches['stage2'], caches['direct'], records)
                audit = dict(changes=changes, samples=photo, **audit_hashes)
                scoring.write_json(audit_path, audit)
            sampling_rows.extend(audit['changes'])
            profile_rows.extend(audit['samples'])
            timing_path = out / case / 'timing.json'
            timing = json.loads(timing_path.read_text(encoding='utf-8')) if timing_path.exists() else {}
            timing['direct_total_seconds'] = models['direct']['detection_seconds'] + models['direct']['solve_seconds']
            timing['direct_detection_seconds'] = models['direct']['detection_seconds']
            timing['direct_solve_seconds'] = models['direct']['solve_seconds']
            timing['direct_wall_seconds'] = models['direct'].get('wall_seconds')
            timing_summary[case] = timing
            comparisons.append(comparison_row(case, rows, timing))
    scoring.write_json(out / 'evaluation_summary.json', dict(rows=all_rows, status=statuses))
    scoring.write_json(out / 'timing_summary.json', timing_summary)
    if all_rows:
        scoring.write_csv(out / 'stage_summary.csv', all_rows)
    if comparisons:
        scoring.write_csv(out / 'comparison.csv', comparisons)
        report(out, comparisons)
    if association_rows:
        scoring.write_csv(out / 'association_52006.csv', association_rows)
    if sampling_rows:
        scoring.write_csv(out / 'sampling_comparison.csv', sampling_rows)
    if profile_rows:
        scoring.write_csv(out / 'sampling_profiles.csv', profile_rows)


if __name__ == '__main__':
    main()
