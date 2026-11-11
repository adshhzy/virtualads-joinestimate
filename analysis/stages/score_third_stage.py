"""Compare stage three with stage two on fixed image evidence and canonical geometry."""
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
from analysis.stages.score_end_to_end_initialization import CRITICAL, FOCUS, point_audit
from analysis.stages.score_two_stage import score, summarize, confusion_52006
from joint_refine_estimate import load_warmup_data
from joinestimate.geometry.pitch_result import ResultPitch

DATA = Path('D:/work_data/virtualAds_data')
OUT = DATA / 'joint_refine_result_third_stage'
SECOND = DATA / 'joint_refine_result_two_stage'
PUBLISHED = DATA / 'joint_refine_result_straight_normal/baseline/full'
CASES = ('raw_original', 'mount_plus')


def parameter_changes(folder2, folder3):
    models = [json.loads((p / 'model.json').read_text(encoding='utf-8')) for p in (folder2, folder3)]
    frames = [{int(c['frame_id']): c for c in np.load(p / 'refined_frames.npy', allow_pickle=True)}
              for p in (folder2, folder3)]
    a, b = models
    tripod2, tripod3 = [np.asarray(m['tripod_params'], dtype=float) for m in models]
    focal2 = np.array([c['K'][0, 0] for c in frames[0].values()])
    focal3 = np.array([frames[1][fid]['K'][0, 0] for fid in frames[0]])
    lo = max(float(focal2.min()), float(focal3.min())) / 1080
    hi = min(float(focal2.max()), float(focal3.max())) / 1080
    zoom = np.linspace(lo, hi, 256)
    curves = [np.polyval(np.asarray(m['distort_params'])[0], zoom) for m in models]
    per_frame = []
    for fid, left in frames[0].items():
        right = frames[1][fid]
        angle_delta = (right['camera_params'][1:3] - left['camera_params'][1:3] + np.pi) % (2*np.pi) - np.pi
        relative = right['w2c'][:3, :3] @ left['w2c'][:3, :3].T
        rotation = np.rad2deg(np.arccos(np.clip((np.trace(relative)-1)/2, -1, 1)))
        k1_delta = float(right['dist_coeffs'][0] - left['dist_coeffs'][0])
        f = float(left['K'][0, 0])
        radius = np.hypot(960., 540.) / f
        per_frame.append(dict(frame_id=fid, focal2_px=f, focal3_px=float(right['K'][0, 0]),
                              focal_delta_percent=float(100*(right['K'][0, 0]/f-1)),
                              pan_delta_deg=float(np.rad2deg(angle_delta[0])),
                              tilt_delta_deg=float(np.rad2deg(angle_delta[1])),
                              rotation_delta_deg=float(rotation), k1_stage2=float(left['dist_coeffs'][0]),
                              k1_stage3=float(right['dist_coeffs'][0]), k1_delta=k1_delta,
                              k1_only_corner_change_px=float(abs(k1_delta)*f*radius**3)))
    max_abs = lambda field: float(max(abs(r[field]) for r in per_frame))
    return dict(stage2_length_m=a['length_m'], stage3_length_m=b['length_m'],
                length_delta_m=b['length_m']-a['length_m'],
                stage2_width_m=a['width_m'], stage3_width_m=b['width_m'],
                width_delta_m=b['width_m']-a['width_m'],
                stage2_tripod_xyz_m_and_roll_deg=tripod2.tolist(),
                stage3_tripod_xyz_m_and_roll_deg=tripod3.tolist(),
                tripod_delta_m_and_deg=(tripod3-tripod2).tolist(),
                center_shift_m=float(np.linalg.norm(tripod3[:3]-tripod2[:3])),
                roll_delta_deg=float(tripod3[3]-tripod2[3]),
                focal_delta_mean_percent=float(np.mean([r['focal_delta_percent'] for r in per_frame])),
                focal_delta_max_abs_percent=max_abs('focal_delta_percent'),
                pan_delta_max_abs_deg=max_abs('pan_delta_deg'), tilt_delta_max_abs_deg=max_abs('tilt_delta_deg'),
                rotation_delta_max_deg=max_abs('rotation_delta_deg'),
                k1_curve_zoom_range=[lo, hi], k1_curve_max_abs_delta=float(np.max(abs(curves[1]-curves[0]))),
                k1_curve_rms_delta=float(np.sqrt(np.mean((curves[1]-curves[0])**2))),
                actual_k1_max_abs_delta=max_abs('k1_delta'),
                k1_only_corner_change_max_px=max_abs('k1_only_corner_change_px'), per_frame=per_frame,
                k1_curve=dict(focal_over_height=zoom.tolist(),stage2=curves[0].tolist(),stage3=curves[1].tolist()))


def comparison(case, rows, timing):
    before, after = rows['stage2'], rows['stage3']
    result = dict(case=case)
    fields = ('samples', 'length_m', 'width_m', 'near39934', 'near52', 'circle', 'left_box', 'right_box',
              'global_px', 'sift_px', 'sift_p90_px', 'sift_full_weight_px', 'sift_supplemental_px',
              'all_common_markings_px', *CRITICAL, 'near_52006', 'near_52038', 'near_52055', 'near_52104',
              'circle_8442', 'circle_39934', 'circle_151438')
    for field in fields:
        result['stage2_' + field] = before[field]
        result['stage3_' + field] = after[field]
        result['delta_' + field] = after[field] - before[field]
    for field in ('detection_seconds', 'detection_wall_seconds', 'stage3_solve_seconds', 'added_compute_seconds',
                  'added_wall_seconds', 'stage2_cumulative_compute_seconds', 'stage2_cumulative_wall_seconds',
                  'cumulative_compute_seconds', 'cumulative_wall_seconds'):
        result[field] = timing.get(field)
    return result


def sampling_coverage(case, before, after):
    """Use the stage-two image tangent to compare straight-line sample spans."""
    rows = []
    keys = ('frame_ids', 'estimate_kwargs')
    old = {int(fid): marks for fid, marks in zip(before[keys[0]], before[keys[1]]['paired_lines_lst'], strict=True)}
    new = {int(fid): marks for fid, marks in zip(after[keys[0]], after[keys[1]]['paired_lines_lst'], strict=True)}
    for fid, marks in old.items():
        for label in CRITICAL:
            a = np.asarray(marks.get(label, {}).get('2d_pts', []), dtype=float).reshape(-1, 2)
            b = np.asarray(new[fid].get(label, {}).get('2d_pts', []), dtype=float).reshape(-1, 2)
            row = dict(case=case, frame_id=fid, label=label, stage2_points=len(a), stage3_points=len(b),
                       stage2_span_px=0., stage3_span_px=0., shared_span_px=0.,
                       retained_stage2_span_fraction=None, delta_span_px=0.)
            base = a if len(a) >= 2 else b
            if len(base) >= 2:
                origin = base.mean(axis=0)
                _, _, axes = np.linalg.svd(base - origin, full_matrices=False)
                axis = axes[0]
                intervals = []
                for stage, points in (('stage2', a), ('stage3', b)):
                    values = (points-origin) @ axis
                    span = float(np.ptp(values)) if len(values) else 0.
                    row[stage+'_span_px'] = span
                    intervals.append((float(values.min()), float(values.max())) if len(values) else None)
                left, right = intervals
                intersection = max(0., min(left[1], right[1])-max(left[0], right[0])) if left and right else 0.
                row['shared_span_px'] = intersection
                row['retained_stage2_span_fraction'] = intersection/row['stage2_span_px'] if row['stage2_span_px'] else None
                row['delta_span_px'] = row['stage3_span_px']-row['stage2_span_px']
            rows.append(row)
    return rows


def report(out, comparisons):
    text = ['# 第三阶段与第二阶段的共同位置评分', '',
            '两组均使用同一批固定原图漆心、原有 931 个参考标线位置、823 个全局点和 15,926 条 SIFT 对应。'
            '检测采样的增删不会改变这些评分位置。球门线与禁区前沿采用固定位置投影距离评价。', '',
            '| 初值组 | 线点数 | 39934 px | 四个52xxx px | 中圈 px | 左禁区下边 px | 右禁区下边 px | 全局点 px | SIFT px |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in comparisons:
        pair = lambda key: f"{row['stage2_'+key]:.4f} → {row['stage3_'+key]:.4f}"
        text.append(f"| {row['case']} | {int(row['stage2_samples'])} → {int(row['stage3_samples'])} | "
                    + ' | '.join(pair(k) for k in ('near39934','near52','circle','left_box','right_box','global_px','sift_px')) + ' |')
    text += ['', '52006 的标线身份检查沿用同一个发布标定作几何参考，同时记录实际近侧采样点数。'
             '一个近侧样本距中圈不足 12 px 且距近侧线比距中圈多出至少 10 px时，记作可能的中圈误关联。'
             '该诊断不进入优化能量。', '',
             '[完整阶段指标](stage_summary.csv) · [2到3阶段对比](comparison.csv) · '
             '[采样变化](sampling_comparison.csv) · [52006身份诊断](association_52006.csv) · '
             '[沿线采样跨度](coverage_comparison.csv) · [参数变化](parameter_changes.json) · [完整计时](timing_summary.json)', '',
             '覆盖跨度在第二阶段样本的固定图像主方向上计算，仅描述首末约束点间的沿线范围；'
             '它不衡量漆心法向误差，也不把遮挡间隙当作有白线支撑。']
    (out/'comparison.md').write_text('\n'.join(text)+'\n',encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    common_caches, graphs = scoring.observations()
    common = common_caches['full']
    refs, _, hashes = scoring.frozen_inputs()
    records = {int(r['index']):r for r in load_warmup_data(DATA/'warmup_frames_dir')}
    published_model = json.loads((PUBLISHED/'model.json').read_text(encoding='utf-8'))
    published_pitch = ResultPitch.read(published_model)
    published_cameras = {int(c['frame_id']):c for c in np.load(PUBLISHED/'refined_frames.npy',allow_pickle=True)}
    all_rows, comparisons, associations, sampling_rows, profiles, coverage = [], [], [], [], [], []
    parameters, timings, statuses = {}, {}, {}
    for case in CASES:
        group_rows, models, caches = {}, {}, {}
        for stage in ('stage2','stage3'):
            folder = SECOND/case/stage if stage=='stage2' else out/case/stage
            if not (folder/'model.json').is_file():
                statuses[case+'/'+stage] = 'pending'
                print('Pending',case,stage,flush=True)
                continue
            target = out/'evaluation'/case/stage
            model,cache,mapper,summary = score(folder,target,common,common_caches['held'],graphs,refs,hashes)
            if model['near_gain'] != 2.:
                raise ValueError('Expected unchanged strong near-line gain.')
            row = summarize(case,stage,model,cache,mapper,summary)
            diagnosis = confusion_52006(case,stage,cache,published_cameras,published_pitch)
            associations.extend(diagnosis)
            row['circle_confusion_52006'] = sum(r['likely_circle_misassociation'] for r in diagnosis)
            all_rows.append(row)
            group_rows[stage],models[stage],caches[stage] = row,model,cache
            statuses[case+'/'+stage] = 'scored'
            print(json.dumps({k:row[k] for k in ('case','stage','samples','near39934','near52','global_px','sift_px')}),flush=True)
        if len(group_rows) != 2:
            continue
        audit_path = out/'evaluation'/case/'sampling_audit.json'
        digests = dict(stage2_cache_sha256=models['stage2']['solver_cache_sha256'],
                       stage3_cache_sha256=models['stage3']['solver_cache_sha256'])
        audit = json.loads(audit_path.read_text(encoding='utf-8')) if audit_path.is_file() else {}
        if not all(audit.get(k)==v for k,v in digests.items()):
            changes,photo = point_audit(case,caches['stage3'],caches['stage2'],records)
            audit = dict(changes=changes,samples=photo,**digests)
            scoring.write_json(audit_path,audit)
        sampling_rows.extend(audit['changes']);profiles.extend(audit['samples'])
        coverage.extend(sampling_coverage(case,caches['stage2'],caches['stage3']))
        path=out/case/'timing.json'
        timing=json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
        timings[case]=timing
        parameters[case]=parameter_changes(SECOND/case/'stage2',out/case/'stage3')
        comparisons.append(comparison(case,group_rows,timing))
    scoring.write_json(out/'evaluation_summary.json',dict(rows=all_rows,status=statuses))
    scoring.write_json(out/'parameter_changes.json',parameters)
    scoring.write_json(out/'timing_summary.json',timings)
    if all_rows:scoring.write_csv(out/'stage_summary.csv',all_rows)
    if comparisons:
        scoring.write_csv(out/'comparison.csv',comparisons)
        report(out,comparisons)
    if associations:scoring.write_csv(out/'association_52006.csv',associations)
    if sampling_rows:scoring.write_csv(out/'sampling_comparison.csv',sampling_rows)
    if profiles:scoring.write_csv(out/'sampling_profiles.csv',profiles)
    if coverage:scoring.write_csv(out/'coverage_comparison.csv',coverage)


if __name__=='__main__':
    main()
