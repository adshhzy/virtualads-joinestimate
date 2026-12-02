# -*- coding: utf-8 -*-
"""
viz_compare_frames.py
---------------------
参考 init_key_frame_process_distortion.gen_render_frames 的可视化方式, 对每一关键帧渲染两张图对比:
    原始结果(数据 npy 中的 K/w2c/dist_coeffs)  vs  联合估计结果(joint_refine_estimate 的 refined_frames.npy)
每帧输出(分开文件夹):
    {out_dir}/distorted/{frame_id:05d}_compare.jpg            - 原始/修正 球场线+全局关键点渲染对比(含重投影误差/焦距/欧拉角标注)
    {out_dir}/undistorted/{frame_id:05d}_undistort_compare.jpg - 相应去畸变后的对比图

用法示例:
    python viz_compare_frames.py --data_dir data/warmup_frames_dir \
        --frame_dir data/warmup_frames \
        --refined data/joint_refine_result/refined_frames.npy \
        --out_dir data/viz_compare_result
"""

import argparse
import glob
import json
import os
from pathlib import Path

import cv2
import numpy as np

from loguru import logger
from tqdm import tqdm

from .utils import correct_legacy_keypoint_51, draw_field, draw_keypoints, project
from .soccer_lsd import SoccerLSD
from .geometry.pitch_result import ResultPitch
from .geometry.distortion_curve import validate_distortion_variable


from .visualization.overlays import (
    width_anchors,
    width_wireframe,
    fitted_anchors,
    fitted_wireframe,
    camera_params_from_K_w2c,
    camera_readout,
    camera_text_lines,
    draw_frame_readout,
    draw_sift_points,
    draw_global_keypoints,
)


def load_warmup_data(data_dir):
    data_list = []
    for path in sorted(glob.glob(os.path.join(data_dir, '*.npy'))):
        data_list.append(np.load(path, allow_pickle=True).flatten()[0])
    return data_list


def load_loc_match_map(match_result_path, frame_ids=None, min_matches=10):
    """Collect exact endpoints from the same frame pairs retained by the offline solver."""
    if match_result_path is None or not os.path.exists(match_result_path):
        return None
    from .solver.observations import build_loc_matching_dict

    results = np.load(match_result_path, allow_pickle=True)
    if frame_ids is None:
        frame_ids = sorted({int(r[key]) for r in results for key in ('frame_id_i', 'frame_id_j')})
    id_to_pos = {int(fid): i for i, fid in enumerate(frame_ids)}
    filtered = [r for r in results if r.get('num_matches', len(r['pts_cur'])) >= min_matches]
    edges = build_loc_matching_dict(filtered, id_to_pos)
    points = {}
    for (i, j), (a, b) in edges.items():
        points.setdefault(int(frame_ids[i]), []).append(a)
        points.setdefault(int(frame_ids[j]), []).append(b)
    return {fid: np.unique(np.concatenate(arrays), axis=0) for fid, arrays in points.items()}


def render_frame(frame, K, w2c, dist_coeffs, gb_pts3d, gb_pts2d, title, loc_pts2d=None,
                 paired_line_dict=None, tripod_params=None, distort_poly=None, line_detector=None,
                 tri_label='tripod', poly_label='distort poly', camera_params=None, pitch_width=68., pitch=None,
                 *, distortion_variable="focal_over_height"):
    """参考 gen_render_frames: 球场线 + 全局关键点(投影点绿/观测点黄)
    + 白线约束采样点(红) + 状态标注(重投影误差/Euler/focal/fovy/dist_coeffs/tripod/畸变曲线系数)"""
    rendered = frame.copy()
    rendered = draw_field(rendered, K, w2c, dist_coeffs, fitted_wireframe(pitch or ResultPitch(pitch_width)),
                          thickness=2, draw_ellipse=False)

    proj_pts = project(gb_pts3d, K, w2c, dist_coeffs)

    if paired_line_dict is not None:
        for line_name, line_dict in paired_line_dict.items():
            line_pts2d = line_dict.get('2d_pts')
            if line_pts2d is not None and len(line_pts2d) > 0:
                if line_detector is not None:
                    rendered = line_detector.draw_points(rendered, line_pts2d, radius=1, color=(0, 0, 255))
                else:
                    rendered = draw_keypoints(rendered, line_pts2d, color=(0, 0, 255), radius=1, thickness=-1)

    draw_sift_points(rendered, loc_pts2d)
    draw_global_keypoints(rendered, gb_pts2d, proj_pts)
    err = float(np.linalg.norm(proj_pts - gb_pts2d, axis=1).mean())
    if camera_params is None:
        camera_params = camera_params_from_K_w2c(K, w2c, frame.shape[0])
    info = camera_readout(K, camera_params, dist_coeffs, tripod_params, distort_poly,
                          distortion_variable=distortion_variable)
    loc_count = len(loc_pts2d) if loc_pts2d is not None and len(loc_pts2d) else None
    return draw_frame_readout(rendered, title, err, info, loc_count, tri_label, poly_label)


def undistort_copy(rendered, K, dist_coeffs):
    dc = np.asarray(dist_coeffs).ravel()
    if len(dc) == 0:
        dc = np.zeros(5)
    dist5 = np.concatenate([dc, np.zeros(max(0, 5 - len(dc)))])[:5]
    return cv2.undistort(rendered, K, dist5, None, K)


def put_tagband(img, text):
    img = img.copy()
    cv2.putText(img, text, (30, img.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 255), 2, cv2.LINE_AA)
    return img


def find_frame_path(frame_dir, fid):
    for ext in ('jpg', 'png', 'jpeg'):
        p = os.path.join(frame_dir, f'{fid:05d}.{ext}')
        if os.path.exists(p):
            return p
    return None


def render_calibration_gallery(export_dir, out_dir, max_frames=None):
    from .visualization.render_joint_frames import render_exported_frames

    render_exported_frames(export_dir, out_dir, max_frames)


def main():
    parser = argparse.ArgumentParser(description='对比可视化: 原始结果 vs 联合估计结果')
    parser.add_argument('--export_dir', type=Path, help='calibrate_keyframes 导出的目录，直接绘制本次求解实际使用的观测')
    parser.add_argument('--data_dir', type=str, help='warmup_frames_dir 原始数据')
    parser.add_argument('--frame_dir', type=str, help='原始帧图片目录, 按原视频帧号读取')
    parser.add_argument('--refined', type=str, help='joint_refine_estimate 输出的 refined_frames.npy')
    parser.add_argument('--solver_cache', type=str, help='用求解输入缓存 problem.npy 绘制参与优化的标线采样、SIFT 匹配和场地投影')
    parser.add_argument('--out_dir', type=str, help='输出目录；导出模式默认写入 export_dir/visualization_52')
    parser.add_argument('--max_frames', type=int, default=None, help='只可视化前 N 帧')
    parser.add_argument('--match_result', type=str, default=None, help='帧间局部匹配结果 npy(用于绘制该帧局部匹配点), 默认取 data_dir 上级 warmup_matching_result*')
    parser.add_argument('--min_matches', type=int, default=10, help='离线估计保留帧对所需的最少匹配数(非缓存模式)')
    parser.add_argument('--line_density', type=float, default=0.005, help='白线采样密度(与估计保持一致, 默认0.005)')
    parser.add_argument('--line_min_points', type=int, default=5, help='每线最少采样点数(与估计保持一致)')
    parser.add_argument('--line_max_points', type=int, default=12, help='每线最多采样点数(与估计保持一致)')
    parser.add_argument('--line_bend_ratio', type=float, default=0.08, help='相对弯曲阈值(与估计保持一致)')
    args = parser.parse_args()
    if args.export_dir is not None:
        if any((args.data_dir, args.frame_dir, args.refined, args.solver_cache, args.match_result)):
            parser.error('--export_dir already supplies the images, observations and fitted cameras')
        render_calibration_gallery(args.export_dir, args.out_dir or args.export_dir / 'visualization_52',
                                   args.max_frames)
        return
    if not all((args.data_dir, args.frame_dir, args.refined)):
        parser.error('supply --export_dir or all of --data_dir, --frame_dir and --refined')
    args.out_dir = args.out_dir or 'results/viz_compare_result'
    if args.solver_cache:
        from .visualization.render_joint_frames import render_cached_frames
        render_cached_frames(args)
        return

    os.makedirs(args.out_dir, exist_ok=True)

    distorted_dir = os.path.join(args.out_dir, 'distorted')
    undistorted_dir = os.path.join(args.out_dir, 'undistorted')
    os.makedirs(distorted_dir, exist_ok=True)
    os.makedirs(undistorted_dir, exist_ok=True)

    data_list = load_warmup_data(args.data_dir)
    frame_ids = [int(d['index']) for d in data_list]
    if args.max_frames:
        data_list = data_list[:args.max_frames]

    refined_list = np.load(args.refined, allow_pickle=True)
    refined_map = {int(r['frame_id']): r for r in refined_list}
    summary_path = os.path.join(os.path.dirname(args.refined), 'summary.json')
    corrected_world_used = False
    lower_sampling = "legacy"
    if os.path.isfile(summary_path):
        with open(summary_path, encoding='utf-8') as f:
            saved_summary = json.load(f)
            corrected_world_used = 'corrected_legacy_keypoint_51_count' in saved_summary
            lower_sampling = saved_summary.get('white_lines', {}).get('lower_sampling', 'legacy')

    if args.match_result is None:
        base = os.path.dirname(os.path.abspath(args.data_dir))
        canonical = os.path.join(base, 'warmup_matching_result', 'match_result.npy')
        if os.path.isfile(canonical):
            args.match_result = canonical
        else:
            candidates = glob.glob(os.path.join(base, 'warmup_matching_result*', 'match_result.npy'))
            args.match_result = max(candidates, key=os.path.getmtime, default=None)
    loc_match_map = load_loc_match_map(args.match_result, frame_ids, args.min_matches)
    logger.info(f"[viz_compare] loc match result source = {args.match_result}, frames with loc pts = "
                f"{0 if loc_match_map is None else len(loc_match_map)}")

    tripod_params = None
    distort_params = None
    init_tripod_params = None
    init_distort_params = None
    model_path = Path(args.refined).with_name('model.json')
    model = json.loads(model_path.read_text(encoding='utf-8')) if model_path.is_file() else {}
    distortion_variable = validate_distortion_variable(model.get('distortion_variable', 'focal_over_height'))
    init_distortion_variable = validate_distortion_variable(model.get('init_distortion_variable', distortion_variable))
    pitch = ResultPitch.read(model)
    npz_path = os.path.join(os.path.dirname(args.refined), 'refined_result.npz')
    if os.path.exists(npz_path):
        with np.load(npz_path) as z:
            tripod_params = z['tripod_params']
            distort_params = z['distort_params']
            distortion_variable = validate_distortion_variable(str(z.get('distortion_variable', distortion_variable)))
            if 'distortion_variable' in model and model['distortion_variable'] != distortion_variable:
                raise ValueError('Distortion variable in model.json differs from refined_result.npz')
            init_distortion_variable = validate_distortion_variable(str(z.get(
                'init_distortion_variable', model.get('init_distortion_variable', distortion_variable))))
            if 'init_distortion_variable' in model and model['init_distortion_variable'] != init_distortion_variable:
                raise ValueError('Initial distortion variable in model.json differs from refined_result.npz')
            pitch = ResultPitch.read(model, z)
            init_tripod_params = z.get('init_tripod_params', tripod_params)
            init_distort_params = z.get('init_distort_params', distort_params)
    logger.info(f"[viz_compare] init tripod = {init_tripod_params}, final tripod = {tripod_params}")
    logger.info(f"[viz_compare] init distort poly ({init_distortion_variable}) = {init_distort_params}, "
                f"final distort poly ({distortion_variable}) = {distort_params}")

    line_detector = SoccerLSD(lower_sampling=lower_sampling, max_line_bend_ratio=args.line_bend_ratio,
                                  line_sample_density=args.line_density,
                                  line_min_points=args.line_min_points,
                                  line_sample_points_max=args.line_max_points)
    n_total_pts = 0
    n_det_lines = 0
    n_ok, n_skip = 0, 0
    for data in tqdm(data_list, desc='render compare'):
        fid = int(data['index'])
        frame_path = os.path.join(args.frame_dir, f'{fid:05d}.jpg')
        frame = cv2.imread(find_frame_path(args.frame_dir, fid))
        if frame is None:
            n_skip += 1
            continue

        K0, w2c0 = np.asarray(data['K']), np.asarray(data['w2c'])
        dc0 = np.asarray(data['dist_coeffs'])

        bboxes = data.get('bboxes')
        bboxes = None if bboxes is None else np.asarray(bboxes, dtype=np.float64).reshape(-1, 4)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        paired = line_detector(frame_rgb, K0, w2c0, dc0, bboxes)
        n_det_lines += sum(1 for v in paired.values() if v.get('2d_pts') is not None)
        n_total_pts += sum(len(v['2d_pts']) for v in paired.values() if v.get('2d_pts') is not None)

        world = np.asarray(data['pts3d'])
        if corrected_world_used or pitch.version:
            world, _ = correct_legacy_keypoint_51(world, data['kpidx'])
        observed = np.asarray(data['pts2d'])
        proj0 = project(world, K0, w2c0, dc0)
        err0 = float(np.linalg.norm(proj0 - observed, axis=1).mean())

        K1, w2c1, dc1 = None, None, None
        ref = refined_map.get(fid)
        if ref is None:
            n_skip += 1
            logger.warning(f"[viz_compare] frame {fid} not in refined result, skip")
            continue
        K1, w2c1, dc1 = np.asarray(ref['K']), np.asarray(ref['w2c']), np.asarray(ref['dist_coeffs'])
        refined_world = fitted_anchors(world, data.get('kpidx'), pitch)
        proj1 = project(refined_world, K1, w2c1, dc1)
        err1 = float(np.linalg.norm(proj1 - observed, axis=1).mean())

        loc_pts = None if loc_match_map is None else loc_match_map.get(fid)
        rgb0 = render_frame(frame, K0, w2c0, dc0, world, observed,
                            f'ORIGINAL err={err0:.2f}px', loc_pts2d=loc_pts,
                            paired_line_dict=paired, line_detector=line_detector,
                            tripod_params=init_tripod_params, distort_poly=init_distort_params,
                            tri_label='tripod(init)', poly_label='distort poly(init)',
                            camera_params=camera_params_from_K_w2c(K0, w2c0, int(round(2.0 * K0[1, 2]))),
                            distortion_variable=init_distortion_variable)
        rgb1 = render_frame(frame, K1, w2c1, dc1, refined_world, observed,
                            f'REFINED  err={err1:.2f}px', loc_pts2d=loc_pts,
                            paired_line_dict=paired, line_detector=line_detector,
                            tripod_params=tripod_params, distort_poly=distort_params,
                            tri_label='tripod(opt)', poly_label='distort poly(opt)',
                            camera_params=np.asarray(ref['camera_params']), pitch=pitch,
                            distortion_variable=distortion_variable)

        h0, w0 = rgb0.shape[:2]
        compare = np.hstack([rgb0, rgb1])
        cv2.imwrite(os.path.join(distorted_dir, f'{fid:05d}_compare.jpg'), compare)

        und0 = undistort_copy(rgb0, K0, dc0)
        und1 = undistort_copy(rgb1, K1, dc1)
        und = np.hstack([put_tagband(und0, 'ORIGINAL undistorted'), put_tagband(und1, 'REFINED undistorted')])
        cv2.imwrite(os.path.join(undistorted_dir, f'{fid:05d}_undistort_compare.jpg'), und)
        n_ok += 1

    logger.info(f"[viz_compare] rendered {n_ok} frames, skipped {n_skip}, "
                f"line pts total = {n_total_pts}, mean lines/frame = {n_det_lines / max(n_ok, 1):.2f}, "
                f"distorted -> {distorted_dir}, undistorted -> {undistorted_dir}")


if __name__ == '__main__':
    main()
