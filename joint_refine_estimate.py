# -*- coding: utf-8 -*-
"""
joint_refine_estimate.py
------------------------
参考 init_key_frame_online_process.api_init_online 的联合估计流程, 但相比线上版本的
estimate(gb_matching_dict=..., loc_matching_dict=None) 额外加入 loc_matching_dict:

1. 数据加载: 参考 init_key_frame_process_distortion.get_keyframes 的加载方式, 读取 warmup_frames_dir
   内每个 npy 的 pts3d/pts2d/kpidx/K/w2c/dist_coeffs/loc_feats 等字段;
2. 起始值: 每帧 camera_params 由 K/w2c 反推 (fovy, pan, tilt), tripod_params 从 checkpoint npy 加载,
   distort_params 用数据内的 dist_coeffs;
3. loc_matching_dict 构建: 加载之前 match_nearby_frames.py 输出的帧间 LightGlue(SIFT) 匹配结果
   (match_result.npy), 转换为 {(idx1, idx2): (pts_2d_of_idx1, pts_2d_of_idx2)} 格式;
4. 联合修正估计: 调用 estimate(..., online=False), gb(全局关键点 3D-2D) 与 loc(帧间 2D 匹配)
   一起优化相机参数 + tripod 参数, 输出修正后的每帧 K/w2c/dist_coeffs 及重投影误差对比.

用法示例:
    python joint_refine_estimate.py --data_dir E:/Xftp_copy/suchao01/warmup_frames_dir \
        --match_result D:/dev/python_soccer_server/warmup_matching_result/match_result.npy \
        --tripod_path E:/Xftp_copy/suchao01/tripod_params_checkpoint2.npy \
        --out_dir D:/dev/python_soccer_server/joint_refine_result
"""

import argparse
import glob
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from loguru import logger
from tqdm import tqdm

from utils import estimate, project, unproject, compute_reprojection_error, correct_legacy_keypoint_51
from soccer_lsd import SoccerLSD
from analysis.calibration_cache import save_solver_cache
from corner_constraints import make_tripod_prior, read_corner_readings, replace_corner_observations
from pitch_geometry import LENGTH_BOUNDS, NOMINAL_LENGTH_M, PITCH_GEOMETRY_VERSION, validate_pitch_length
from sift_occlusions import clean_match_records, frame_occlusions, resolve_mask_dir


def loc_reproj_error(loc_matching_dict, K_list, w2c_list, dist_coeffs_list, *, rotation_only=False):
    """计算帧间匹配点的平均双向像素误差。rotation_only 将各相机光心移至共同原点。"""
    if rotation_only:
        # unproject(..., grounding=False) 给出距源相机一单位的射线点。
        # 将平移置零后，跨帧投影仅受两帧朝向、内参和畸变影响。
        w2c_list = [w2c.copy() for w2c in w2c_list]
        for w2c in w2c_list:
            w2c[:3, 3] = 0
    errs = []
    for (idx1, idx2), (p1, p2) in loc_matching_dict.items():
        K1, w2c1, d1 = K_list[idx1], w2c_list[idx1], dist_coeffs_list[idx1]
        K2, w2c2, d2 = K_list[idx2], w2c_list[idx2], dist_coeffs_list[idx2]
        pts3d1, _ = unproject(p1, K1, w2c1, d1, grounding=False)
        e12 = np.linalg.norm(project(pts3d1, K2, w2c2, d2) - p2, axis=1)
        pts3d2, _ = unproject(p2, K2, w2c2, d2, grounding=False)
        e21 = np.linalg.norm(project(pts3d2, K1, w2c1, d1) - p1, axis=1)
        errs.append(np.concatenate([e12, e21]))
    return float(np.concatenate(errs).mean()) if errs else 0.0


def load_warmup_data(data_dir):
    """参考 init_key_frame_process_distortion.get_keyframes 的数据加载方式"""
    data_list = []
    file_list = sorted(glob.glob(os.path.join(data_dir, '*.npy')))
    logger.info(f"[joint_refine] load {len(file_list)} npy files from {data_dir}")
    for path in file_list:
        data_list.append(np.load(path, allow_pickle=True).flatten()[0])
    return data_list


def camera_params_from_K_w2c(K, w2c, height):
    """由 K/w2c 反推 parse_params 约定下的 (fovy, pan, tilt) 起始值:
    - fovy: 由 K[0,0] 焦距与图像高度得出;
    - pan/tilt: 由 c2w 的 lookat 方向(Z 轴)在 get_tripod_camera_w2c 约定下反解"""
    focal = float(K[0, 0])
    fovy = 2.0 * np.arctan(0.5 * height / focal)

    c2w = np.linalg.inv(w2c)
    lookat = c2w[:3, 2]
    lookat = lookat / np.linalg.norm(lookat)
    tilt = np.arccos(np.clip(lookat[2], -1.0, 1.0))
    sin_tilt = np.sin(tilt)
    if sin_tilt > 1e-8:
        pan = np.arctan2(lookat[0], lookat[1]) - np.pi
    else:
        pan = 0.0
    pan = (pan + np.pi) % (2.0 * np.pi) - np.pi
    return np.array([fovy, pan, tilt], dtype=np.float64)


def build_loc_matching_dict(match_results, id_to_pos):
    """将 match_nearby_frames 的匹配结果转换为 estimate 的 loc_matching_dict:
    {(idx1, idx2): (pts2d_frame_idx1, pts2d_frame_idx2)}
    每条匹配记录 pts_cur 属于当前帧 i, pts_nb 属于邻居帧 j"""
    loc_matching_dict = {}
    for res in match_results:
        pos_i = id_to_pos.get(res['frame_id_i'])
        pos_j = id_to_pos.get(res['frame_id_j'])
        if pos_i is None or pos_j is None:
            continue
        # pts_cur 属于帧 i(匹配时的 image1/当前帧), pts_nb 属于帧 j(邻居帧)
        pts_i = np.asarray(res['pts_cur'], dtype=np.float64)
        pts_j = np.asarray(res['pts_nb'], dtype=np.float64)
        if len(pts_i) == 0 or len(pts_i) != len(pts_j):
            continue
        loc_matching_dict[(pos_i, pos_j)] = (pts_i, pts_j)
    logger.info(f"[joint_refine] loc_matching_dict pairs = {len(loc_matching_dict)}")
    return loc_matching_dict


def build_loc_residual_weights(records, id_to_pos, graph):
    """Load optional per-correspondence residual multipliers in the same order as the graph."""
    if not any("residual_weights" in record for record in records):
        return None
    weights = {}
    for record in records:
        edge = (id_to_pos.get(record["frame_id_i"]), id_to_pos.get(record["frame_id_j"]))
        if edge not in graph:
            continue
        if edge in weights:
            raise ValueError(f"Duplicate weighted SIFT edge {edge}")
        count = len(graph[edge][0])
        row = np.asarray(record.get("residual_weights", np.ones(count)), dtype=float)
        if row.shape != (count,) or not np.isfinite(row).all() or np.any(row < 0):
            raise ValueError(f"Invalid residual_weights on SIFT edge {edge}")
        weights[edge] = row
    if set(weights) != set(graph):
        raise ValueError("Incomplete SIFT observation weight graph.")
    return weights


def load_sift_graph(match_path, frame_ids, masks, min_matches):
    """Filter both native-pixel endpoints before testing edge size and assigning weights."""
    positions = {fid: i for i, fid in enumerate(frame_ids)}
    records = np.load(match_path, allow_pickle=True)
    clean = clean_match_records(records, {fid: masks[fid] for fid in frame_ids}, min_matches)
    graph = build_loc_matching_dict(clean, positions)
    weights = build_loc_residual_weights(clean, positions, graph)
    logger.info(f"[joint_refine] kept {len(graph)} of {len(records)} SIFT edges, "
                f"{sum(len(p) for p, _ in graph.values())} matches after masking and min_matches={min_matches}")
    return graph, weights


def find_frame_path(frame_dir, fid):
    for ext in ('jpg', 'png', 'jpeg'):
        p = os.path.join(frame_dir, f'{fid:05d}.{ext}')
        if os.path.exists(p):
            return p
    return None


def main():
    parser = argparse.ArgumentParser(description='基于数据 K/w2c/tripod 起始值, 联合 gb+loc 匹配做一次离线修正估计')
    parser.add_argument('--data_dir', type=str, required=True, help='warmup_frames_dir, 含 pts3d/pts2d/kpidx/K/w2c/dist_coeffs/loc_feats 的 npy 数据')
    parser.add_argument('--frame_dir', type=str, default=None, help='原始帧图片目录(按 {frame_id:05d}.jpg 读取), 用于 SoccerLSD 白线检测; 缺省跳过白线约束')
    parser.add_argument('--match_result', type=str, default=None, help='match_nearby_frames 输出的 match_result.npy, 默认 data_dir 上一级的 warmup_matching_result/match_result.npy')
    parser.add_argument('--sift_mask_dir', type=Path, help='逐帧附加遮挡 PNG 目录，非零像素屏蔽 SIFT；默认以 npy 的 bboxes 屏蔽人物，sift_broadcast_masks 补充字幕区域')
    parser.add_argument('--tripod_path', type=str, default=None, help='tripod_params checkpoint npy(起始值), 缺省取各帧初始光心的均值，roll 置零')
    parser.add_argument('--corner_readings', type=Path,
                        help='已复核的原图角点 CSV，按帧号和关键点 ID 替换原有二维标签')
    parser.add_argument('--corner_information_multiplier', type=float, default=1.,
                        help='已复核角点的信息倍率（正数，默认 1）；像素残差乘其平方根')
    parser.add_argument('--tripod_prior_sigma_m', type=float, nargs='+', metavar='M',
                        help='共享机位位置软先验尺度，支持一个值或依次指定 x、y、z 三个值（米）')
    parser.add_argument('--tripod_prior_sigma_deg', type=float, metavar='DEG', help='共享机位横滚角软先验尺度（度）')
    parser.add_argument('--tripod_prior_weight_px', type=float,
                        help='每个先验尺度对应的像素残差，启用先验时默认 1')
    parser.add_argument('--out_dir', type=str, default='results/joint_refine_result', help='输出目录(统一放在 results/ 下)')
    parser.add_argument('--update_camera', action='store_true', default=True, help='是否优化相机参数(默认True)')
    parser.add_argument('--update_tripod', action='store_true', default=True, help='是否优化tripod参数(默认True)')
    parser.add_argument('--fixed_tripod', dest='update_tripod', action='store_false',
                        help='将所有帧的光心和 roll 固定在输入的三脚架参数')
    parser.add_argument('--update_distort', action='store_true', default=False, help='是否优化畸变参数(默认False)')
    parser.add_argument('--max_nfev', type=int, default=30000, help='least_squares 最大迭代次数')
    parser.add_argument('--poly_deg', type=int, default=3, help='畸变曲线的多项式拟合阶数(k 随 focal 的曲线), 默认3次')
    parser.add_argument('--enable_k2', action='store_true', default=False, help='开启 k2 畸变曲线(初始参数为2xN), 默认关闭(仅优化 k1)')
    parser.add_argument('--axis_offset_init', type=float, default=0.0, help='【已屏蔽】光心偏移不再作为优化变量, 该参数保留仅作占位')
    parser.add_argument('--line_weight', type=float, default=0.25,
                        help='白线约束权重倍率(乘在 8.0/16.0 之后, 默认0.25即降到原始1/4)')
    parser.add_argument('--circle_residual', choices=('image_normal', 'ground'), default='image_normal',
                        help='中圈残差：image_normal 使用原图法向像素距离（默认线权重时每像素残差为 1）；ground 使用原版地面径向米制距离')
    parser.add_argument('--lower_sampling', choices=('coherent', 'legacy'), default='coherent',
                        help='近侧边线与禁区下边的采样，可选择连续白漆支撑或旧版多项式')
    parser.add_argument('--lower_residual', choices=('ground', 'weighted_normal', 'unit_normal'), default='ground',
                        help='近侧三条标线使用地面距离、置信度加权法向像素距离或单位权重法向像素距离')
    parser.add_argument('--pitch_width_mode', choices=('fixed', 'joint'),
                        help='对称场宽（米），joint 与所有 PTZ、机位和镜头系数使用同一个稀疏最小二乘求解')
    parser.add_argument('--pitch_width_m', type=float,
                        help='固定场宽或联合求解起始场宽（默认 68 米，范围 60–75 米）')
    parser.add_argument('--pitch_length_mode', choices=('fixed', 'joint'),
                        help='场长默认固定；joint 将所有帧的共享场长与相机参数一起估计')
    parser.add_argument('--pitch_length_m', type=float,
                        help='固定场长或联合求解起始场长，默认 105 米。固定值须大于 33 米；联合起始值范围 90–120 米')
    parser.add_argument('--near_weight', choices=('base', 'moderate', 'strong', 'high'), default='base',
                        help='仅提高连续原图漆心支持的近侧边线权重')
    parser.add_argument('--save_solver_cache', action='store_true', help='保存本次求解的实际观测，供误差图和复算使用')
    parser.add_argument('--prepare_only', action='store_true', help='提取并保存实际求解输入，供权重验证使用')
    parser.add_argument('--line_min_points', type=int, default=5, help='每条线最少采样点数(保底, 防透视短线过稀)')
    parser.add_argument('--line_max_points', type=int, default=12, help='每条线采样点数上限保护')
    parser.add_argument('--line_density', type=float, default=0.005, help='按画面内线长均匀采样的密度(点/px), 约200px一个点(推荐0.005)')
    parser.add_argument('--line_bend_ratio', type=float, default=0.08, help='非circle线相对弯曲阈值(sagitta/线长), 超过则移除该线约束')
    parser.add_argument('--min_matches', type=int, default=10, help='loc 匹配对最少匹配点数(过滤稀疏匹配)')
    args = parser.parse_args()
    width_requested = (args.pitch_width_mode is not None or args.pitch_width_m is not None
                       or args.pitch_length_mode is not None or args.pitch_length_m is not None or args.near_weight != 'base')
    try:
        length_m = validate_pitch_length(args.pitch_length_m if args.pitch_length_m is not None else NOMINAL_LENGTH_M)
    except ValueError as exc:
        parser.error(f"--pitch_length_m: {exc}")
    if args.pitch_length_mode == 'joint' and not LENGTH_BOUNDS[0] <= length_m <= LENGTH_BOUNDS[1]:
        parser.error(f"--pitch_length_m must be in {LENGTH_BOUNDS} metres for joint length.")
    if args.pitch_width_m is not None and not 60. <= args.pitch_width_m <= 75.:
        parser.error("--pitch_width_m must be in [60, 75] metres.")
    if args.near_weight != 'base' and args.lower_residual != 'ground':
        parser.error("--near_weight requires --lower_residual ground")
    if not np.isfinite(args.corner_information_multiplier) or args.corner_information_multiplier <= 0:
        parser.error("--corner_information_multiplier must be finite and positive")
    if args.corner_readings is None and args.corner_information_multiplier != 1.:
        parser.error("--corner_information_multiplier requires --corner_readings")
    use_prior = any(value is not None for value in (
        args.tripod_prior_sigma_m, args.tripod_prior_sigma_deg, args.tripod_prior_weight_px))
    if use_prior:
        if args.tripod_prior_sigma_m is None or args.tripod_prior_sigma_deg is None:
            parser.error("Provide both --tripod_prior_sigma_m and --tripod_prior_sigma_deg for a soft prior.")
        if not args.update_tripod or args.tripod_path is None or not os.path.isfile(args.tripod_path):
            parser.error("A soft prior requires an existing --tripod_path and an optimizable shared tripod.")

    os.makedirs(args.out_dir, exist_ok=True)

    data_list = load_warmup_data(args.data_dir)
    if len(data_list) == 0:
        logger.error(f"[joint_refine] no npy file found in {args.data_dir}")
        return

    frame_ids = []
    gb_pts3d_list, gb_pts2d_list, kpidx_list = [], [], []
    K0_list, w2c0_list, dist_coeffs0_list = [], [], []
    n_frames = len(data_list)
    corrected_keypoint_51_count = 0
    for data in data_list:
        fid = int(data['index'])
        frame_ids.append(fid)

        world, corrected = correct_legacy_keypoint_51(data['pts3d'], data['kpidx'])
        gb_pts3d_list.append(world)
        corrected_keypoint_51_count += corrected
        gb_pts2d_list.append(np.asarray(data['pts2d'], dtype=np.float64))
        kpidx_list.append(np.asarray(data['kpidx']))
        K0_list.append(np.asarray(data['K'], dtype=np.float64))
        w2c0_list.append(np.asarray(data['w2c'], dtype=np.float64))
        dist_coeffs0_list.append(np.asarray(data['dist_coeffs'], dtype=np.float64))

    logger.info(f"[joint_refine] corrected {corrected_keypoint_51_count} legacy ID 51 anchors from 9.00 m to 9.15 m")
    K_first = K0_list[0]
    frame_height = int(round(2.0 * K_first[1, 2]))
    frame_width = int(round(2.0 * K_first[0, 2]))
    resolution = [frame_height, frame_width]
    logger.info(f"[joint_refine] resolution = {resolution}, frames = {n_frames}")

    # ---- 起始值 ----
    camera_params_init = np.stack([
        camera_params_from_K_w2c(K, w2c, frame_height) for K, w2c in zip(K0_list, w2c0_list)
    ])

    tripod_prior = None
    if args.tripod_path is not None and os.path.exists(args.tripod_path):
        tripod_params = np.load(args.tripod_path).astype(np.float64)
        logger.info(f"[joint_refine] tripod_params loaded from checkpoint = {tripod_params}")
        if use_prior:
            tripod_prior = make_tripod_prior(tripod_params, args.tripod_prior_sigma_m, args.tripod_prior_sigma_deg,
                                             1. if args.tripod_prior_weight_px is None else args.tripod_prior_weight_px)
            logger.info(f"[joint_refine] shared tripod soft prior = {tripod_prior}")
    else:
        # 与数据自洽的初始值: 各帧相机位置(c2w 平移)的均值作为共享轴心位置, roll 置 0
        locations = np.stack([
            np.linalg.inv(w2c)[:3, 3] for w2c in w2c0_list
        ]).mean(axis=0)
        tripod_params = np.concatenate([locations, [0.0]])
        logger.info(f"[joint_refine] tripod_params from data mean = {tripod_params}")
    # 屏蔽光心偏移优化变量: tripod 固定为 4 元 [x, y, z, roll], 不带 axis_offset(恒 0, 不参与优化)
    if len(tripod_params) == 3:
        tripod_params = np.concatenate([tripod_params, [0.0]])
    logger.info(f"[joint_refine] tripod_params init (x,y,z,roll) = {tripod_params}")

    # 注意: estimate/parse_params 中畸变采用"多项式建模"模式(dist_coeffs_mode=1):
    # k = np.polyval(poly_coeffs, focal_unit), 即每条畸变曲线用一组多项式系数描述、
    # 由每帧 focal_unit(=focal/height) 解出逐帧畸变系数。
    # k1 曲线由数据每帧 dist_coeffs(k1) 对 focal_unit 做多项式拟合得到起始值;
    # k2 曲线起始为 0 多项式(k2≡0, 数据无 k2 观测), 优化时两条曲线(2 行系数)联合学习。
    focal_units = np.array([K[0, 0] / frame_height for K in K0_list])
    k1_all = np.array([dc[0] for dc in dist_coeffs0_list])
    poly_deg = args.poly_deg
    if len(k1_all) > poly_deg:
        poly_k1 = np.polyfit(focal_units, k1_all, poly_deg)
    else:
        poly_k1 = np.asarray([k1_all.mean()] * (poly_deg + 1))
    poly_k2 = np.zeros(poly_deg + 1)  # k2 曲线起始 = 0 多项式(仅在启用 k2 时使用)
    if args.enable_k2:
        distort_params_init = np.stack([poly_k1, poly_k2]).astype(np.float64)  # (2, N): 第0行 k1 曲线, 第1行 k2 曲线
    else:
        distort_params_init = poly_k1[None, :].astype(np.float64)  # (1, N): 仅 k1 曲线, k2 屏蔽
    logger.info(f"[joint_refine] distort poly init shape = {distort_params_init.shape} "
                f"(k2 enabled={args.enable_k2}, N={poly_deg + 1} 个系数): focal_unit range "
                f"[{focal_units.min():.4f}, {focal_units.max():.4f}], k1 range "
                f"[{k1_all.min():.4f}, {k1_all.max():.4f}], poly_k1 = {poly_k1}, poly_k2 = {poly_k2}")

    # ---- gb_matching_dict ----
    gb_matching_dict = {
        'pts3d': gb_pts3d_list,
        'pts2d': gb_pts2d_list,
        'kpidx': kpidx_list,
    }
    corner_metadata = None
    if args.corner_readings is not None:
        readings = read_corner_readings(args.corner_readings)
        if not readings:
            raise ValueError("The corner CSV contains no reviewed intersections")
        gb_matching_dict = replace_corner_observations(gb_matching_dict, frame_ids, readings, resolution,
                                                       information_multiplier=args.corner_information_multiplier)
        gb_pts2d_list = gb_matching_dict["pts2d"]
        corner_metadata = dict(count=len(readings), frames=len({r["frame"] for r in readings}),
                               sha256=hashlib.sha256(args.corner_readings.read_bytes()).hexdigest())
        if args.corner_information_multiplier != 1.:
            corner_metadata["information_multiplier"] = args.corner_information_multiplier
        logger.info(f"[joint_refine] replaced {len(readings)} global labels with reviewed corner pixels")

    # ---- loc_matching_dict ----
    if args.match_result is None:
        default_match = os.path.normpath(os.path.join(args.data_dir, '..', 'warmup_matching_result', 'match_result.npy'))
        args.match_result = default_match
    logger.info(f"[joint_refine] load match result from {args.match_result}")
    mask_dir = resolve_mask_dir(args.data_dir, args.sift_mask_dir)
    masks = frame_occlusions(data_list, mask_dir)
    loc_matching_dict, loc_weights = load_sift_graph(args.match_result, frame_ids, masks, args.min_matches)
    del masks
    width_requested = width_requested or loc_weights is not None

    # ---- paired_line_dict: SoccerLSD 画面白线检测(参考 init_key_frame_process_distortion.get_keyframes2) ----
    paired_lines_lst = None
    line_point_counts = Counter()
    n_has = 0
    if args.frame_dir is not None:
        soccer_line_detector = SoccerLSD(lower_sampling=args.lower_sampling, max_line_bend_ratio=args.line_bend_ratio,
                                         line_sample_density=args.line_density,
                                         line_min_points=args.line_min_points,
                                         line_sample_points_max=args.line_max_points)
        paired_lines_lst = []
        n_det_lines = []
        for i, data in enumerate(tqdm(data_list, desc='soccer line detect')):
            frame_bgr = cv2.imread(find_frame_path(args.frame_dir, frame_ids[i]))
            if frame_bgr is None:
                paired_lines_lst.append({})
                n_det_lines.append(0)
                continue
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            bboxes = data.get('bboxes')
            bboxes = None if bboxes is None else np.asarray(bboxes, dtype=np.float64).reshape(-1, 4)
            paired = soccer_line_detector(frame_rgb, np.asarray(data['K']), np.asarray(data['w2c']),
                                          np.asarray(data['dist_coeffs']), bboxes)
            paired_lines_lst.append(paired)
            valid_lines = {name: len(v['2d_pts']) for name, v in paired.items()
                           if v.get('2d_pts') is not None and len(v['2d_pts']) > 0
                           and v.get('3d_circle' if 'circle' in name else '3d_line') is not None}
            n_det_lines.append(len(valid_lines))
            line_point_counts.update(valid_lines)
        n_has = sum(1 for n in n_det_lines if n > 0)
        logger.info(f"[joint_refine] soccer line detect: mean lines/frame = {np.mean(n_det_lines):.2f}, "
                    f"frames with lines = {n_has}/{len(data_list)}, "
                    f"line 2d pts total = {sum(line_point_counts.values())}, by marking = {dict(line_point_counts)}")

    # ---- 修正前误差 ----
    err_before = compute_reprojection_error(K0_list, w2c0_list, dist_coeffs0_list, gb_pts3d_list, gb_pts2d_list)
    loc_err_before = loc_reproj_error(loc_matching_dict, K0_list, w2c0_list, dist_coeffs0_list)
    loc_rot_err_before = loc_reproj_error(loc_matching_dict, K0_list, w2c0_list, dist_coeffs0_list, rotation_only=True)
    logger.info(f"[joint_refine] BEFORE: gb reproj = {err_before:.4f} px, loc reproj = {loc_err_before:.4f} px")

    # ---- 联合修正估计 ----
    import time as _time
    t0 = _time.perf_counter()
    estimate_kwargs = dict(
        gb_matching_dict=gb_matching_dict,
        loc_matching_dict=loc_matching_dict,
        resolution=resolution,
        camera_params_init=camera_params_init,
        tripod_params_init=tripod_params,
        distort_params_init=distort_params_init,
        update_camera_params=args.update_camera,
        update_tripod_params=args.update_tripod,
        update_distort_params=args.update_distort,
        online=False,
        max_nfev=args.max_nfev,
        verbose=2,
        paired_lines_lst=paired_lines_lst,
        line_points_total_weights=args.line_weight,
        circle_residual=args.circle_residual,
        lower_residual=args.lower_residual,
    )
    if tripod_prior is not None:
        estimate_kwargs["tripod_prior"] = tripod_prior
    width_report = None
    width_extra = None
    if width_requested:
        from shared_pitch_width import SOURCE_FILES, file_digest, fit, frozen_near_rows, write_fit
        width_saved = dict(frame_ids=frame_ids, estimate_kwargs=estimate_kwargs, lower_sampling=args.lower_sampling)
        if loc_weights is not None:
            width_saved["loc_residual_weights"] = loc_weights
        width_options = dict(mode=args.pitch_width_mode or "fixed",
                             width_m=68. if args.pitch_width_m is None else args.pitch_width_m,
                             length_mode=args.pitch_length_mode or "fixed", length_m=length_m,
                             near_weight=args.near_weight, max_nfev=args.max_nfev)
        source_dir = Path(__file__).resolve().parent
        snapshot = Path(args.out_dir) / "run_record/fitted_source"
        for name in SOURCE_FILES:
            target = snapshot / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_dir / name, target)
        width_extra = dict(pitch_width_options=width_options, pitch_geometry_version=PITCH_GEOMETRY_VERSION,
                           near_weight_reference=frozen_near_rows(width_saved),
                           solver_sources_sha256={k: file_digest(snapshot / k) for k in SOURCE_FILES})
        width_saved.update(width_extra)
        if loc_weights is not None:
            width_extra["loc_residual_weights"] = loc_weights
    if args.save_solver_cache or args.prepare_only or width_requested:
        cache = save_solver_cache(args.out_dir, os.path.dirname(os.path.abspath(args.data_dir)),
                                  frame_ids, estimate_kwargs, args.lower_sampling, corner_metadata,
                                  match_path=args.match_result, sift_mask_dir=mask_dir, extra=width_extra)
        logger.info(f"[joint_refine] saved actual solver inputs to {cache}")
    if args.prepare_only:
        return
    if width_requested:
        fitted, width_report, near_rows = fit(width_saved, **width_options)
        width_report.update(condition="full", frame_count=len(frame_ids), corner_readings=corner_metadata,
                            match_result=str(Path(args.match_result).resolve()), match_sha256=file_digest(args.match_result),
                            solver_cache_sha256=file_digest(cache),
                            solver_sources_sha256=width_extra["solver_sources_sha256"])
        write_fit(args.out_dir, width_saved, fitted, width_report, near_rows)
    else:
        fitted = estimate(**estimate_kwargs)
    K_list, w2c_list, dist_coeffs_list, final_camera_params, final_tripod_params, final_distort_params = fitted
    t_estimate = _time.perf_counter() - t0
    logger.info(f"[joint_refine] estimate time cost = {t_estimate:.1f} s")
    logger.info(f"[joint_refine] final tripod_params = {final_tripod_params}")

    # ---- 修正后误差 ----
    err_after = (width_report["global_reprojection_px"] if width_requested else
                 compute_reprojection_error(K_list, w2c_list, dist_coeffs_list, gb_pts3d_list, gb_pts2d_list))
    loc_err_after = loc_reproj_error(loc_matching_dict, K_list, w2c_list, dist_coeffs_list)
    loc_rot_err_after = loc_reproj_error(loc_matching_dict, K_list, w2c_list, dist_coeffs_list, rotation_only=True)
    logger.info(f"[joint_refine] AFTER: gb reproj = {err_after:.4f} px, loc reproj = {loc_err_after:.4f} px")

    # 校验: 逐帧畸变系数应随 fov/focal_unit 变化
    k1_final = np.array([dc[0] for dc in dist_coeffs_list])
    if len(k1_final) > 1 and np.std(focal_units) > 1e-9:
        corr = float(np.corrcoef(focal_units, k1_final)[0, 1])
    else:
        corr = 0.0
    logger.info(f"[joint_refine] final k1 per frame: min={k1_final.min():.4f} max={k1_final.max():.4f} "
                f"std={k1_final.std():.4f}, corr(focal_unit, k1)={corr:.3f}")

    # ---- 导出 ----
    if not width_requested:
        out_npz = os.path.join(args.out_dir, 'refined_result.npz')
        np.savez(out_npz,
                 frame_ids=np.asarray(frame_ids),
                 camera_params=final_camera_params,
                 tripod_params=final_tripod_params,
                 distort_params=final_distort_params,
                 init_tripod_params=np.asarray(tripod_params),
                 init_distort_params=distort_params_init)
        refined = np.array([
            {'frame_id': fid,
             'K': K, 'w2c': w2c, 'dist_coeffs': dist_coeffs,
             'camera_params': cam}
            for fid, K, w2c, dist_coeffs, cam in zip(
                frame_ids, K_list, w2c_list, dist_coeffs_list, final_camera_params)
        ], dtype=object)
        np.save(os.path.join(args.out_dir, 'refined_frames.npy'), refined, allow_pickle=True)

    summary = {
        'resolution': resolution,
        'n_frames': n_frames,
        'corrected_legacy_keypoint_51_count': corrected_keypoint_51_count,
        'reprojection_error_before_px': float(err_before),
        'reprojection_error_after_px': float(err_after),
        'loc_reproj_error_before_px': loc_err_before,
        'loc_reproj_error_after_px': loc_err_after,
        'loc_rotation_only_reproj_error_before_px': loc_rot_err_before,
        'loc_rotation_only_reproj_error_after_px': loc_rot_err_after,
        'n_loc_pairs': len(loc_matching_dict),
        'white_lines': {
            'weight': args.line_weight,
            'circle_residual': args.circle_residual,
            'lower_sampling': args.lower_sampling,
            'lower_residual': args.lower_residual,
            'frames_with_observations': n_has,
            'straight_points': sum(n for name, n in line_point_counts.items() if 'circle' not in name),
            'arc_points': sum(n for name, n in line_point_counts.items() if 'circle' in name),
            'points_by_marking': dict(line_point_counts),
        },
        'tripod_params': final_tripod_params.tolist(),
    }
    if corner_metadata is not None:
        summary["corner_readings"] = corner_metadata
    if width_requested:
        summary.update(pitch_width_m=width_report["width_m"], pitch_width_mode=width_options["mode"],
                       pitch_length_m=width_report["length_m"], pitch_length_mode=width_options["length_mode"],
                       pitch_geometry_version=PITCH_GEOMETRY_VERSION,
                       before_geometry_width_m=68., before_geometry_length_m=NOMINAL_LENGTH_M, near_weight=args.near_weight)
    if tripod_prior is not None:
        summary["tripod_prior"] = tripod_prior
    with open(os.path.join(args.out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info(f"[joint_refine] outputs saved to {args.out_dir}")


if __name__ == '__main__':
    main()
