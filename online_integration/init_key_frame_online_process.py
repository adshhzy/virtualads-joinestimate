import os

import numpy as np
import time
import re
from datetime import datetime, timedelta
from loguru import logger
from multiprocessing import Process
from multiprocessing import shared_memory
from scipy import stats
import matplotlib.pyplot as plt

from utils import filter_keypoints_from_2d_constraints,project, filter_keypoints_from_3d_constraints, estimate, line_world_coords_3D, WarmupFrames, update_pts3d_for_curve_points, show_time
from utils_dir.segment_utils import WarmupWhiteLineThresholdDetector

class InitKeyFrameOnlineProcess(Process):
    def __init__(self,
                 config,
                 stop_event,
                 memory_pool_online_init,
                 model_ready_event,
                 online_init_processing_event,
                 online_init_processing_event2,
                 online_init_done,
                 online_init_done2,
                 init_key_frames_ready_signal,
                 init_key_frames_ready_signal2,
                 kp_match_anchor_init_ready,
                 kp_match_anchor_init_ready2,
                 to_init_key_frame_online_buffer,
                 key_frames_set,
                 camera_params,
                 white_line_threshold_list,
                 device_id=0,
                 task_id=0,
                 process_id=0):
        super().__init__()
        self.config = config
        self.device = f"cuda:{device_id}"
        self.task_id = task_id
        self.process_id = process_id

        self.stop_event = stop_event
        self.memory_pool_online_init = memory_pool_online_init
        self.model_ready_event = model_ready_event
        self.online_init_processing_event = online_init_processing_event
        self.online_init_processing_event2 = online_init_processing_event2
        self.online_init_done = online_init_done
        self.online_init_done2 = online_init_done2
        self.init_key_frames_ready_signal = init_key_frames_ready_signal
        self.init_key_frames_ready_signal2 = init_key_frames_ready_signal2
        self.kp_match_anchor_init_ready = kp_match_anchor_init_ready
        self.kp_match_anchor_init_ready2 = kp_match_anchor_init_ready2
        self.to_init_key_frame_online_buffer = to_init_key_frame_online_buffer

        self.processed_frame_count = 0
        self.cumulate_wait_time = 0
        self.test_start_time = time.time()

        self.keyframes = key_frames_set
        self.camera_params = camera_params
        self.corner_3d = [[-52.5,-34, 0], [52.5, -34. ,0.], [52.5 ,34. ,0.], [-52.5 ,34. ,0.]]

        self.line_world_coords_3D = line_world_coords_3D

        self.init_camera_params = np.array(
            [6.5 / 180 * np.pi, 0., 76.5 / 180 * np.pi]
        )

        self.init_tripod_params = np.array(
            [0., 100., -35., 0.0]  # x, y, z, roll
        )

        self.init_distort_params = np.array(self.config.init_distort_params)

        self.white_line_threshold_detector = WarmupWhiteLineThresholdDetector()
        self.white_line_threshold_list = white_line_threshold_list

    def update_all_anchor_keyframes(self, api_init_output, replace_all=False):
        gb_pts3d_list, gb_pts2d_list, loc_feats_list, bboxes_list, K_list, w2c_list, dist_coeffs_list, frame_id_list, frame_height, frame_width, slot_indices_list = api_init_output
        for i, (gb_pts3d, gb_pts2d, loc_feats, invalid_bboxes, K, w2c, dist_coeffs, frame_id, slot_indices) in enumerate(zip(\
                gb_pts3d_list, gb_pts2d_list, loc_feats_list, bboxes_list, K_list, w2c_list, dist_coeffs_list, frame_id_list, slot_indices_list)):
            local_features = loc_feats['keypoints'][0].cpu().numpy()

            mask2d, _ = filter_keypoints_from_2d_constraints(frame_height, frame_width, local_features, invalid_bboxes)

            mask_all = loc_feats['local_features_mask']

            # 3D filter
            mask3d, loc_pts3d = filter_keypoints_from_3d_constraints(local_features, K, w2c, dist_coeffs)

            # update
            anchor = {
                'K': K, 'w2c': w2c, 'dist_coeffs': dist_coeffs,
                'local_features': {k: v.cpu() for k, v in loc_feats.items()},
                'local_features_mask': mask_all,
                'local_points3d': loc_pts3d,
                'local_points3d_mask': mask3d,
                'invalid_bboxes': invalid_bboxes,
                'slot_indices': slot_indices,
            }
            if replace_all:
                self.keyframes.anchor(anchor, frame_id, to_replace_index=frame_id)
            else:
                self.keyframes.anchor(anchor, frame_id)

    @show_time
    def api_init_online(self, frames_dict, frame_height, frame_width, tripod_params_checkpoint):
        frame_id_list = []
        gb_pts3d_list = []
        gb_pts2d_list = []
        kpidx_list = []
        K_list = []
        w2c_list = []
        dist_coeffs_list = []
        loc_feats_list = []
        bboxes_list = []
        slot_indices_list = []

        for frame_data in frames_dict:
            frame_id_list.append(frame_data['index'])
            gb_pts3d_list.append(frame_data['pts3d'])
            gb_pts2d_list.append(frame_data['pts2d'])
            kpidx_list.append(frame_data['kpidx'])
            K_list.append(frame_data['K'])
            w2c_list.append(frame_data['w2c'])
            dist_coeffs_list.append(frame_data['dist_coeffs'])
            loc_feats_list.append(frame_data['loc_feats'])
            bboxes_list.append(frame_data['bboxes'])
            slot_indices_list.append(frame_data.get('slot_indices', (-1, -1, -1)))

        if os.path.exists(tripod_params_checkpoint):
            tripod_params = np.load(tripod_params_checkpoint)
            distort_params = self.init_distort_params.copy()  # 场边广告
        else:
            import json
            from importlib.util import find_spec
            from multiprocessing import current_process
            from pathlib import Path
            from tempfile import NamedTemporaryFile

            import cv2
            import torch
            # A packaged VirtualAds process can keep the calibration package beside this file.
            if __package__ and find_spec(f"{__package__}.joinestimate") is not None:
                from .joinestimate import calibrate_keyframes
            else:
                from joinestimate import calibrate_keyframes

            # WarmupFrames records may only contain geometry. Resolve native pixels
            # by video ID; their grid slot and the half-size preview have different meanings.
            frames = []
            by_id = getattr(self.config, 'joinestimate_frame_inputs', {})
            for row in frames_dict:
                fid = int(row['index'])
                extra = by_id.get(fid, {})
                image = row.get('image_bgr')
                if image is None:
                    image = extra.get('image_bgr')
                if image is None:
                    folder = Path(getattr(self.config, 'joinestimate_image_dir', 'warmup_frames'))
                    path = folder / f'{fid:05d}.png'
                    image = cv2.imread(str(path), cv2.IMREAD_COLOR) if path.is_file() else None
                    if image is None:
                        raise ValueError(f"Frame {fid}: supply image_bgr or a native PNG at {path}")
                if image.shape[:2] != (frame_height, frame_width):
                    raise ValueError(f"Frame {fid}: expected {frame_width}x{frame_height} native BGR, "
                                     f"got {image.shape}")
                frame = dict(row, image_bgr=image)
                if frame.get('sift_mask') is None and extra.get('sift_mask') is not None:
                    frame['sift_mask'] = extra['sift_mask']
                if 'nominal_pts3d' in row:
                    frame['pts3d'] = row['nominal_pts3d']
                frames.append(frame)

            curve = (np.atleast_2d(self.init_distort_params)
                     if self.config.init_distort_params is not None and np.size(self.init_distort_params) else None)
            workers = 1 if current_process().daemon else getattr(self.config, 'joint_detection_workers', 4)
            export_root = getattr(self.config, 'joinestimate_export_dir', None)
            # Each online initialization round has its own checkpoint and visualization archive.
            export_options = {}
            if export_root:
                export_options['export_dir'] = Path(export_root) / Path(tripod_params_checkpoint).stem
            gallery_root = getattr(self.config, 'joinestimate_visualization_dir', None)
            if gallery_root:
                export_options['visualization_dir'] = Path(gallery_root) / Path(tripod_params_checkpoint).stem
            result = calibrate_keyframes(
                frames, tripod_init=self.init_tripod_params, distort_init=curve,
                device=self.device if torch.cuda.is_available() else 'cpu',
                auto_junctions=getattr(self.config, 'joinestimate_auto_junctions', False),
                estimate_penalty_arc_center_offsets=getattr(self.config, 'estimate_penalty_arc_center_offsets', True),
                detection_workers=workers, **export_options,
            )
            cameras = [result.cameras[int(fid)] for fid in frame_id_list]
            K_list = [cam['K'] for cam in cameras]
            w2c_list = [cam['w2c'] for cam in cameras]
            dist_coeffs_list = [cam['dist_coeffs'] for cam in cameras]
            gb_pts3d_list = [cam['gbpts_3d'] for cam in cameras]
            tripod_params, distort_params = result.tripod_params, result.distort_params
            # The live calibration process can restore this geometry alongside its tripod.
            pitch_path = Path(tripod_params_checkpoint).with_suffix('.pitch.json')
            stream = NamedTemporaryFile(dir=pitch_path.parent, mode='w', encoding='utf-8', delete=False)
            temporary_pitch = Path(stream.name)
            try:
                with stream:
                    json.dump(result.pitch.as_model(), stream, allow_nan=False)
                os.replace(temporary_pitch, pitch_path)
            finally:
                temporary_pitch.unlink(missing_ok=True)
            logger.info(f"[Init Key Frame Online] joint fit: {len(cameras)} frames, "
                        f"pitch={result.pitch_length_m:.3f} x {result.pitch_width_m:.3f} m, "
                        f"penalty arc offsets (left, right)={result.penalty_arc_center_offsets_m} m, "
                        f"observations={result.stage2['observations']}, timing={result.timing}")
        np.save(tripod_params_checkpoint, tripod_params)
        self.camera_params.set_tripod_params(tripod_params)

        logger.info(f'[Init Key Frame Online] Update tripod_params to {tripod_params} s')

        # 场边广告---加畸变        
        self.camera_params.set_distort_params(distort_params)
        logger.info(f'[Init Key Frame Online] Update distort_params to {distort_params}')

        # keyframe anchors
        return gb_pts3d_list, gb_pts2d_list, loc_feats_list, bboxes_list, K_list, w2c_list, dist_coeffs_list, frame_id_list, frame_height, frame_width, slot_indices_list

    def _compute_90ci(self, values):
        if len(values) < 2:
            return (float(values.min()), float(values.max())) if len(values) == 1 else None
        mean = np.mean(values)
        std = np.std(values)
        ci_low = mean - 1.645 * std
        ci_high = mean + 1.645 * std
        return (ci_low, ci_high)

    def vote_by_density(self, data, bandwidth=0.5):
        """
        利用高斯核密度估计找出数据最密集的区域
        :param data: list 或 np.array
        :param bandwidth: 带宽，值越小对精度要求越高，主镜头抖动小可以设0.3，抖动大设0.8
        :return: (boolean mask, float mean_value) True表示属于主镜头，以及主镜头簇的平均值
        """
        data = np.array(data)

        # 如果数据点太少或标准差极小，直接返回全部True
        if len(data) < 3:
            return np.ones(len(data), dtype=bool), np.mean(data)

        # 计算密度
        kde = stats.gaussian_kde(data, bw_method=bandwidth)
        # 在数据点位置评估密度
        densities = kde.evaluate(data)

        # 找到密度最大的点作为主镜头中心
        main_cluster_center = data[np.argmax(densities)]

        # 设定阈值：密度大于最大密度的一半即视为同一簇
        threshold = np.max(densities) * 0.5
        mask = densities >= threshold

        # 计算主镜头簇的平均值
        main_cluster_mean = np.mean(data[mask])

        return mask

    def vote_by_window(self, data, window_size=2.0):
        """
        使用滑动窗口投票：找到包含数据点最多的窗口，窗口内的点标记为True

        :param data: list 或 np.array
        :param window_size: 窗口大小（半径），默认2.0m
        :return: (boolean mask, float center_mean) True表示属于主镜头簇，以及窗口内数据的平均值
        """
        data = np.array(data)

        # 如果数据点太少，直接返回全部True
        if len(data) < 3:
            return np.ones(len(data), dtype=bool), np.mean(data)

        # 对数据排序
        sorted_data = np.sort(data)
        n = len(sorted_data)

        best_count = 0
        best_center = None
        best_mask_indices = []

        # 以每个点为中心，统计窗口内的点数
        for i, center in enumerate(sorted_data):
            # 窗口范围 [center - window_size/2, center + window_size/2]
            left = center - window_size / 2
            right = center + window_size / 2

            # 找到窗口内的点
            indices = np.where((sorted_data >= left) & (sorted_data <= right))[0]
            count = len(indices)

            # 更新最佳窗口
            if count > best_count:
                best_count = count
                best_center = center
                best_mask_indices = indices

        # 如果所有点都在窗口内，直接返回全部True
        if best_count == n:
            return np.ones(n, dtype=bool)

        # 如果找到的最佳窗口点数太少（少于总点数的30%），可能数据太分散
        # 退回到选择中位数附近的点
        if best_count < n * 0.3:
            # 改用中位数作为中心
            median = np.median(sorted_data)
            left = median - window_size / 2
            right = median + window_size / 2
            best_mask_indices = np.where((sorted_data >= left) & (sorted_data <= right))[0]
            best_center = median

        # 构建mask（保持原始数据顺序）
        # 需要将排序后的索引映射回原始数据
        # 因为sorted_data是排序后的，我们需要知道每个点是否被选中
        # 简单方法：直接用原始数据判断是否在窗口内
        mask = np.zeros(len(data), dtype=bool)
        left = best_center - window_size / 2
        right = best_center + window_size / 2

        for i, val in enumerate(data):
            if left <= val <= right:
                mask[i] = True

        return mask

    def select_close_to_target_x(self, data, force_x_axis=0., window_size=0.5):
        """
        根据目标x轴值选择窗口内的点

        :param data: list 或 np.array, 一维数组
        :param force_x_axis: 目标x轴值
        :param window_size: 窗口半径，默认0.5
        :return: boolean mask, 窗口内为True
        """
        data = np.array(data)
        left = force_x_axis - window_size
        right = force_x_axis + window_size
        mask = (data >= left) & (data <= right)
        return mask

    def plot_tripod_3d(self, tripod_arr, mask, save_path='tripod_3d.png'):
        """
        简单的3D散点图：主镜头绿色，副镜头红色，保存为图片

        Args:
            tripod_arr: shape (N, 3) 的数组 [x, y, z]
            mask: boolean mask，True为主镜头
            save_path: 保存路径，默认 'tripod_3d.png'
        """
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        # 主镜头（绿色）
        ax.scatter(tripod_arr[mask, 0], tripod_arr[mask, 1], tripod_arr[mask, 2],
                   c='green', s=50, label='Main')

        # 副镜头（红色）
        ax.scatter(tripod_arr[~mask, 0], tripod_arr[~mask, 1], tripod_arr[~mask, 2],
                   c='red', s=50, label='Other')

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.legend()

        # 保存图片
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

    def plot_tripod_1d(self, tripod_arr, mask, save_path='tripod_1d.png'):
        """
        1D散点图：坐标轴显示刻度
        """
        fig, ax = plt.subplots(figsize=(12, 2))

        x_data = tripod_arr[:, 0]

        # 主镜头（绿色竖线）
        ax.scatter(x_data[mask], np.zeros(np.sum(mask)),
                   c='green', s=100, marker='|', label='Main', alpha=0.8)

        # 副镜头（红色叉号）
        ax.scatter(x_data[~mask], np.zeros(np.sum(~mask)),
                   c='red', s=100, marker='x', label='Other', alpha=0.8)

        ax.set_xlabel('X Position')
        ax.set_yticks([])
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax.legend()

        # 只显示 0, 5, 10, 15 这几个刻度
        ax.set_xticks([0, 5, 10, 15])

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

    def save_ply_manual(self, tripod_arr, mask, filename="point_cloud.ply"):
        """
        手动写入PLY格式，无需第三方库
        """
        tripod_arr = tripod_arr[:, :3]
        n_points = len(tripod_arr)

        # 生成颜色
        colors = np.zeros((n_points, 3), dtype=np.uint8)
        colors[mask] = [0, 255, 0]  # 绿色
        colors[~mask] = [255, 0, 0]  # 红色

        with open(filename, 'w') as f:
            # PLY头
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {n_points + 1}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
            f.write("end_header\n")

            # 写入数据
            for i in range(n_points):
                x, y, z = tripod_arr[i]
                r, g, b = colors[i]
                f.write(f"{x} {y} {z} {r} {g} {b}\n")

            f.write(f"{0.0} {0.0} {0.0} {255} {255} {0}\n")

        print(f"已保存到 {filename}")

    def select_frame_data_by_tripod(self, frames_dict_list):
        # 考虑赛事镜头存在如下情况：1、主镜头位于x=0,但是偶尔插播x!=0的副镜头；2、主镜头位于x!=0。因此需要进行投票选出主镜头tripod
        tripod_list = []
        for f in frames_dict_list:
            if f['raw_tripod_params'] is None or len(f['raw_tripod_params']) != 4:
                logger.info(
                    f"[Init Key Frame Online] Stage 0 to Stage 1: find illegal raw_tripod_params: {f['raw_tripod_params']}")
                tripod_list.append([200., 0., 0., 0.])
            else:
                logger.info(
                    f"[Init Key Frame Online] Stage 0 to Stage 1: add raw_tripod_params: {f['raw_tripod_params']}")
                tripod_list.append(f['raw_tripod_params'])
        tripod_arr = np.asarray(tripod_list)
        if isinstance(self.config.force_tripod_x_axis, int):
            main_tripod_selected_mask = self.select_close_to_target_x(tripod_arr[:, 0], self.config.force_tripod_x_axis,
                                                                      window_size=self.config.tripod_x_axis_tolerance)
        else:
            main_tripod_selected_mask = self.vote_by_window(tripod_arr[:, 0],
                                                            window_size=self.config.tripod_x_axis_tolerance)

        if len(tripod_arr[main_tripod_selected_mask]) == 0:
            logger.warning(f"[Init Key Frame Online] Stage 0 to Stage 1: main_tripod_selected_mask all False !!!")
            raise ValueError(f"[Init Key Frame Online] Stage 0 to Stage 1: main_tripod_selected_mask all False !!!")
        self.plot_tripod_3d(tripod_arr, main_tripod_selected_mask, save_path='tripod_3d_voted.png')
        self.plot_tripod_1d(tripod_arr, main_tripod_selected_mask, save_path='tripod_1d_voted.png')
        self.save_ply_manual(tripod_arr, main_tripod_selected_mask, filename="tripod_3d_voted.ply")
        self.init_tripod_params[0] = np.mean(tripod_arr[main_tripod_selected_mask][:, 0])
        self.init_tripod_params[1] = np.mean(tripod_arr[main_tripod_selected_mask][:, 1])
        self.init_tripod_params[2] = np.mean(tripod_arr[main_tripod_selected_mask][:, 2])
        logger.info(
            f"[Init Key Frame Online] Stage 0 to Stage 1: update init_tripod_params => {self.init_tripod_params}")
        return main_tripod_selected_mask

    def run(self):
        # try:
        #     logger.remove()
        #     logger.add("loguru.log", rotation="24 hours", retention="7 days", compression="zip",
        #                level=self.config.log_level)
        #     logger.add(sys.stderr, level=self.config.log_level)
        # except Exception:
        #     pass
        logger.info('[Init Key Frame Online] Start init ket frames. ')
        start = time.time()

        # Stage 0 parameters (same as original Stage 1 defaults)
        stage0_pan_range = (-27, 27)
        stage0_tilt_range = (50, 86)
        stage0_fovy_range = (4, 20)
        stage0_n_pan = 20
        stage0_n_tilt = 18          # 12->18 ,增加y 轴上的槽位---
        stage0_n_fovy = 16

# ============================================= stage 0: broad warmup collection =================================================#
        stage0_result_file = os.path.join('warmup_frames_dir_stage0', 'stage0_result.npy')
        wp_frames_stage0 = WarmupFrames(n_pan=stage0_n_pan, n_tilt=stage0_n_tilt, n_fovy=stage0_n_fovy,
                                        pan_range=stage0_pan_range, tilt_range=stage0_tilt_range, fovy_range=stage0_fovy_range,
                                        save_dir='warmup_frames_dir_stage0', verbose=True)
        self.model_ready_event.set()

        # Try to load Stage 0 result from previous run
        pan_real = None
        tilt_real = None
        fovy_real = None
        if os.path.exists(stage0_result_file):
            try:
                stage0_result = np.load(stage0_result_file, allow_pickle=True).item()
                pan_real = stage0_result.get('pan_real')
                tilt_real = stage0_result.get('tilt_real')
                fovy_real = stage0_result.get('fovy_real')
                if pan_real is not None and tilt_real is not None and fovy_real is not None:
                    logger.info(f'[Init Key Frame Online] Stage 0 result loaded from cache: pan_real={pan_real}, tilt_real={tilt_real}, fovy_real={fovy_real}')
            except Exception as e:
                logger.warning(f'[Init Key Frame Online] Failed to load Stage 0 result cache: {e}')
                pan_real = None
                tilt_real = None
                fovy_real = None

        if pan_real is None or tilt_real is None or fovy_real is None:
            skip_warmup_frames = self.config.skip_warmup_frames  # 跳过前N帧预热数据，避免无效镜头数据污染fovy统计
            warmup_skip_count = 0
            frame_height, frame_width = 0, 0
            count_stage0 = 0
            while True:
                data_dict = self.to_init_key_frame_online_buffer.get(timeout=1.0)
                if self.stop_event.is_set():
                    break
                if data_dict is None:
                    time.sleep(0.002)
                    continue

                frame_id = data_dict['frame_id']
                shm_name = data_dict['shm_name']
                clean_frame_shape = data_dict['clean_frame_shape']
                director_frame_shape = data_dict['director_frame_shape']
                pts3d = data_dict['pts3d']
                pts2d = data_dict['pts2d']
                kpidx = data_dict['kpidx']
                bboxes = data_dict['bbox']
                loc_feats = data_dict['loc_feats']
                K = data_dict['raw_K']
                w2c = data_dict['raw_w2c']
                dist_coeffs = data_dict['raw_dist_coeffs']
                raw_tripod_params = data_dict['raw_tripod_params']

                shm = shared_memory.SharedMemory(shm_name)
                if not self.config.use_director_video_for_process:
                    frame = np.ndarray(clean_frame_shape, dtype=np.uint8, buffer=shm.buf, offset=0).copy()
                else:
                    clean_frame_size = clean_frame_shape[0] * clean_frame_shape[1] * clean_frame_shape[2]
                    frame = np.ndarray(director_frame_shape, dtype=np.uint8, buffer=shm.buf,
                                       offset=clean_frame_size).copy()

                pattern = fr'^{self.config.shared_memory_pool_prefix}_oi_(\d+)_\d+$'
                match = re.match(pattern, shm_name)
                if match is None:
                    raise ValueError(f"[Init Key Frame Online] Stage0 invalid shm_name={shm_name}")
                slot_id = int(match.group(1))
                self.memory_pool_online_init.set_slot_free(slot_id)

                # 跳过前N帧预热数据，只释放共享内存
                if warmup_skip_count < skip_warmup_frames:
                    warmup_skip_count += 1
                    continue
                
                if len(pts3d) < 12:
                    logger.info(f"[INI FRAME ONLINE] STAGE 0, frame_id = {frame_id}, len(pts3d) = {len(pts3d)} < 12")
                    continue

                frame_height, frame_width = director_frame_shape[:2]
                gb_pts2d_reproj = project(pts3d, K, w2c, dist_coeffs)
                reproj_error = np.linalg.norm(gb_pts2d_reproj - pts2d, axis=-1).mean()
                if reproj_error > 20:
                    logger.info(f"[INI FRAME ONLINE] STAGE 0, frame_id = {frame_id}, reproj_error = {reproj_error} > 20")
                    continue
                # c_x = np.linalg.inv(w2c)[0][2]
                # if -10 < c_x < 10:
                if count_stage0 % 100 == 0:
                    logger.info(f"[INI FRAME ONLINE] STAGE 0, cumulated counted frame num = {count_stage0}")
                wp_frames_stage0.add(K, w2c, dist_coeffs, pts3d, pts2d, kpidx, frame_id, frame_height, loc_feats, bboxes, raw_tripod_params, frame, verbose=False)
                self.white_line_threshold_detector.collect(frame, pts2d, kpidx, bboxes)
                count_stage0 += 1

                if count_stage0 > 5000:
                    logger.info('[Init Key Frame Online] Stage 0 max count reached.')
                    break

                pan_obs, _, _ = wp_frames_stage0.get_observed_values()
                if len(pan_obs) > 0:
                    pan_coverage = (pan_obs.max() - pan_obs.min()) / (stage0_pan_range[1] - stage0_pan_range[0])
                    if count_stage0 % 100 == 0:
                        logger.info(f'[Init Key Frame Online] Stage 0 progress: frames={count_stage0}, pan_coverage={pan_coverage:.2f} (target={self.config.online_anchor_init_0_pan_coverage_ratio}), pan_range=[{pan_obs.min():.2f}, {pan_obs.max():.2f}], slots={wp_frames_stage0.filled_grid_count}/{wp_frames_stage0.total_grid_count}')
                    if pan_coverage >= self.config.online_anchor_init_0_pan_coverage_ratio:
                        logger.info(f'[Init Key Frame Online] Stage 0 done. Pan coverage={pan_coverage:.2f}, frames={count_stage0}')
                        break
            
            wp_frames_stage0.save_view_warmup_frames('warmup_frames_dir_stage0', 'warmup_frames_view_stage0')

            frames_stage0 = wp_frames_stage0.get_frames_dict()
            main_tripod_selected_mask = self.select_frame_data_by_tripod(frames_stage0)
            np.save("main_tripod_selected_mask.npy", np.asarray(main_tripod_selected_mask))

            # Compute 90% CI for pan, tilt, fovy
            pan_obs, tilt_obs, fovy_obs = wp_frames_stage0.get_observed_values(main_tripod_selected_mask)
            pan_real = (float(pan_obs.min()), float(pan_obs.max()))
            tilt_real = (float(tilt_obs.min()), float(tilt_obs.max()))
            logger.info(f"[Init Key Frame Online] Stage 0 - fovy_obs = {fovy_obs}")
            fovy_real = self._compute_90ci(fovy_obs)
            logger.info(f"[Init Key Frame Online] Stage 0 - fovy_real = {fovy_real}")
            
            gap = fovy_real[1] - fovy_real[0]
            fovy_real_shrink = [fovy_real[0] + 0.2 * gap, fovy_real[1] - 0.2 * gap]
            fovy_real = fovy_real_shrink
            logger.info(f"[Init Key Frame Online] Stage 0 - fovy_real_shrink = {fovy_real}")

            # Make pan_real symmetric about 0: equal absolute values, opposite signs
            if pan_real is not None:
                pan_half_width = max(abs(pan_real[0]), abs(pan_real[1]))
                pan_real = (-pan_half_width, pan_half_width)

            # Save Stage 0 result for restart recovery
            os.makedirs('warmup_frames_dir_stage0', exist_ok=True)
            np.save(stage0_result_file, {'pan_real': pan_real, 'tilt_real': tilt_real, 'fovy_real': fovy_real})
            logger.info(f'[Init Key Frame Online] Stage 0 result saved: pan_real={pan_real}, tilt_real={tilt_real}, fovy_real={fovy_real}')

            # Log normal distribution statistics
            for name, obs, ci in [('pan', pan_obs, pan_real), ('tilt', tilt_obs, tilt_real), ('fovy', fovy_obs, fovy_real)]:
                if len(obs) >= 2:
                    logger.info(f'[Init Key Frame Online] Stage 0 {name}: mean={np.mean(obs):.3f}, std={np.std(obs):.3f}, '
                                f'90%CI=[{ci[0]:.3f}, {ci[1]:.3f}], n={len(obs)}')
                elif len(obs) == 1:
                    logger.info(f'[Init Key Frame Online] Stage 0 {name}: only 1 value={obs[0]:.3f}')
                else:
                    logger.warning(f'[Init Key Frame Online] Stage 0 {name}: no observed values')
            # Plot histogram with normal distribution statistics
            try:
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt

                fig, axes = plt.subplots(1, 3, figsize=(18, 5))
                for ax, (name, obs, ci) in zip(axes, [('pan', pan_obs, pan_real), ('tilt', tilt_obs, tilt_real), ('fovy', fovy_obs, fovy_real)]):
                    if len(obs) < 2:
                        ax.set_title(f'{name}: insufficient data (n={len(obs)})')
                        continue
                    mean_val = np.mean(obs)
                    std_val = np.std(obs)
                    ax.hist(obs, bins='auto', alpha=0.7, edgecolor='black')
                    ax.axvline(mean_val, color='red', linestyle='-', linewidth=2, label=f'mean={mean_val:.2f}')
                    ax.axvline(mean_val - std_val, color='orange', linestyle='--', linewidth=1, label=f'std={std_val:.2f}')
                    ax.axvline(mean_val + std_val, color='orange', linestyle='--', linewidth=1)
                    if ci is not None:
                        ax.axvspan(ci[0], ci[1], alpha=0.15, color='green', label=f'90%CI=[{ci[0]:.2f},{ci[1]:.2f}]')
                    ax.set_xlabel(f'{name} (deg)')
                    ax.set_ylabel('count')
                    ax.set_title(f'{name} distribution (n={len(obs)})')
                    ax.legend(fontsize=8)
                fig.suptitle('Stage 0 Observed Distribution', fontsize=14)
                fig.tight_layout()
                save_path = os.path.join('warmup_frames_dir_stage0', 'stage0_distribution.png')
                os.makedirs('warmup_frames_dir_stage0', exist_ok=True)
                fig.savefig(save_path, dpi=150)
                plt.close(fig)
                logger.info(f'[Init Key Frame Online] Stage 0 distribution plot saved to {save_path}')
            except Exception as e:
                logger.warning(f'[Init Key Frame Online] Stage 0 failed to plot distribution: {e}')

# ============================================= stage 1: refined grid from CI =================================================#
        if pan_real is None or tilt_real is None or fovy_real is None:
            logger.warning('[Init Key Frame Online] Stage 0 insufficient data, falling back to default ranges')
            pan_real = stage0_pan_range
            tilt_real = stage0_tilt_range
            fovy_real = stage0_fovy_range

        # # Compute n_pan/n_tilt/n_fovy to keep same per-slot angular range as Stage 0
        # stage0_pan_slot_width = (stage0_pan_range[1] - stage0_pan_range[0]) / stage0_n_pan
        # stage0_tilt_slot_width = (stage0_tilt_range[1] - stage0_tilt_range[0]) / max(stage0_n_tilt, 1)
        # stage0_fovy_slot_width = (stage0_fovy_range[1] - stage0_fovy_range[0]) / max(stage0_n_fovy, 1)
        # 
        # pan_width_real = pan_real[1] - pan_real[0]
        # tilt_width_real = tilt_real[1] - tilt_real[0]
        # fovy_width_real = fovy_real[1] - fovy_real[0]

        # n_pan_stage1 = max(1, int(np.ceil(pan_width_real / stage0_pan_slot_width)))
        # n_tilt_stage1 = max(1, int(np.ceil(tilt_width_real / stage0_tilt_slot_width)))
        # n_fovy_stage1 = max(1, int(np.ceil(fovy_width_real / stage0_fovy_slot_width)))

        n_pan_stage1 = 15
        n_tilt_stage1 = 2
        n_fovy_stage1 = 1

        wp_frames = WarmupFrames(n_pan=n_pan_stage1, n_tilt=n_tilt_stage1, n_fovy=n_fovy_stage1,
                                 pan_range=pan_real, tilt_range=tilt_real, fovy_range=fovy_real)

        # Copy all Stage 0 frames (including edge slots)
        frames_stage0 = wp_frames_stage0.get_frames_dict()
        main_tripod_selected_mask = self.select_frame_data_by_tripod(frames_stage0)
        for i in range(len(frames_stage0)):
            f = frames_stage0[i]
            if i < len(main_tripod_selected_mask):
                if not main_tripod_selected_mask[i]:
                    logger.info(f"[Init Key Frame Online] Stage 0 to Stage 1: discard frame with tripod x-axis = {f['raw_tripod_params']}")
                    continue
            wp_frames.add(f['K'], f['w2c'], f['dist_coeffs'],
                          f['pts3d'], f['pts2d'], f['kpidx'], f['index'],
                          f['height'], f['loc_feats'], f['bboxes'], f['raw_tripod_params'], None)  # returns (update, to_replace_index, slot_indices) — unused here
        logger.info(f'[Init Key Frame Online] Stage 0 to Stage 1 grid: n_pan={n_pan_stage1}, n_tilt={n_tilt_stage1}, n_fovy={n_fovy_stage1}, '
                     f'range=pan{pan_real}, tilt{tilt_real}, fovy{fovy_real}, copied_frames={wp_frames.get_distribution():.2f}')

        # Continue Stage 1 collection loop (same logic as original Stage 1)
        frame_height, frame_width = 1080, 1920
        count = 0
        while True:
            data_dict = self.to_init_key_frame_online_buffer.get(timeout=1.0)
            if self.stop_event.is_set():
                break
            if data_dict is None:
                time.sleep(0.002)
                continue

            frame_id = data_dict['frame_id']
            shm_name = data_dict['shm_name']
            clean_frame_shape = data_dict['clean_frame_shape']
            director_frame_shape = data_dict['director_frame_shape']
            pts3d = data_dict['pts3d']
            pts2d = data_dict['pts2d']
            kpidx = data_dict['kpidx']
            bboxes = data_dict['bbox']
            loc_feats = data_dict['loc_feats']
            K = data_dict['raw_K']
            w2c = data_dict['raw_w2c']
            dist_coeffs = data_dict['raw_dist_coeffs']
            raw_tripod_params = data_dict['raw_tripod_params']

            shm = shared_memory.SharedMemory(shm_name)
            if not self.config.use_director_video_for_process:
                frame = np.ndarray(clean_frame_shape, dtype=np.uint8, buffer=shm.buf, offset=0).copy()
            else:
                clean_frame_size = clean_frame_shape[0] * clean_frame_shape[1] * clean_frame_shape[2]
                frame = np.ndarray(director_frame_shape, dtype=np.uint8, buffer=shm.buf, offset=clean_frame_size).copy()

            pattern = fr'^{self.config.shared_memory_pool_prefix}_oi_(\d+)_\d+$'
            match = re.match(pattern, shm_name)
            if match is None:
                raise ValueError(f"[Init Key Frame Online] Stage1 invalid shm_name={shm_name}")
            slot_id = int(match.group(1))

            self.memory_pool_online_init.set_slot_free(slot_id)

            if len(pts3d) < 12:
                logger.info(f"[INI FRAME ONLINE] STAGE 1, frame_id = {frame_id}, len(pts3d) = {len(pts3d)} < 12")
                continue

            frame_height, frame_width = director_frame_shape[:2]
            gb_pts2d_reproj = project(pts3d, K, w2c, dist_coeffs)
            reproj_error = np.linalg.norm(gb_pts2d_reproj - pts2d, axis=-1).mean()
            if reproj_error > 20:
                logger.info(f"[INI FRAME ONLINE] STAGE 1, frame_id = {frame_id}, reproj_error = {reproj_error} > 20")
                continue

            tripod_x_axis_error = abs(raw_tripod_params[0] - self.init_tripod_params[0])
            if tripod_x_axis_error > self.config.tripod_x_axis_tolerance:  # 如果stage1收集的帧的raw tripod x跟stage0得到的差距3米以上，则不接收(考虑畸变和粗估计等情况，阈值适当调大)
                logger.info(f"[INI FRAME ONLINE] STAGE 1, frame_id = {frame_id}, tripod_x_axis_error = {tripod_x_axis_error} > {self.config.tripod_x_axis_tolerance} m")
                continue

            # if -10 < c_x < 10:
            logger.info(f"[INI FRAME ONLINE] STAGE 1, frame_id = {frame_id}, add into dict")
            wp_frames.add(K, w2c, dist_coeffs, pts3d, pts2d, kpidx, frame_id, frame_height, loc_feats, bboxes, None, frame)  # returns (update, to_replace_index, slot_indices) — unused here
            self.white_line_threshold_detector.collect(frame, pts2d, kpidx, bboxes)
            count += 1

            if count > 5000:
                break
            if os.path.exists('tripod_params_checkpoint1.npy'):
                break
            if wp_frames.get_distribution() > self.config.online_anchor_init_1_ratio:
                break
        self.online_init_processing_event.clear()
        frames_dict = wp_frames.get_frames_dict()

        self.camera_params.set_tripod_params(self.init_tripod_params)
        self.camera_params.set_camera_params(self.init_camera_params)
        self.camera_params.set_distort_params(self.init_distort_params)

        t_api = time.time()
        api_init_output = self.api_init_online(frames_dict, frame_height, frame_width, 'tripod_params_checkpoint1.npy')
        new_th = self.white_line_threshold_detector.get_final_th_list()
        for idx, val in enumerate(new_th):
            if np.isnan(val):
                continue
            self.white_line_threshold_list[idx] = val
        logger.info(f'[Init Key Frame Online] white_line_threshold_list={self.white_line_threshold_list}')
        logger.info(f'[Init Key Frame Online] api_init_online stage 1 cost={time.time() - t_api:.2f}s')
        self.update_all_anchor_keyframes(api_init_output)
        wp_frames.save_view_warmup_frames('warmup_frames_dir', 'warmup_frames_view_stage1')
        self.init_key_frames_ready_signal.set()

        while self.kp_match_anchor_init_ready.is_set():
            time.sleep(0.1)
        self.online_init_done.set()

        logger.info(f'[Init Key Frame Online] Init ket frames done. Time cost = {round(time.time() - start, 2)} s')

        time.sleep(2)
        while True:  # 清空buffer直到收到estimate_h传过来的数据
            data_dict = self.to_init_key_frame_online_buffer.get(timeout=0.1)
            if data_dict is None:
                break
            if 'K' in data_dict.keys():
                break
        logger.info(f"[Init Key Frame Online] online init stage 1, ket frame set states : {self.keyframes.get_stats()}")
# ============================================= second online init =================================================#
        start = time.time()
        self.online_init_processing_event2.set()
        start_frame_id = None

        while True:
            data_dict = self.to_init_key_frame_online_buffer.get(timeout=1.0)
            if self.stop_event.is_set():
                break
            if data_dict is None:
                time.sleep(0.002)
                continue

            frame_id = data_dict['frame_id']
            shm_name = data_dict['shm_name']
            pts3d = data_dict['pts3d']
            pts2d = data_dict['pts2d']
            kpidx = data_dict['kpidx']
            bboxes = data_dict['bbox']
            loc_feats = data_dict['loc_feats']
            K = data_dict['K']
            w2c = data_dict['w2c']
            dist_coeffs = data_dict['dist_coeffs']
            clean_frame_shape = data_dict['clean_frame_shape']
            director_frame_shape = data_dict['director_frame_shape']

            shm = shared_memory.SharedMemory(shm_name)
            if not self.config.use_director_video_for_process:
                frame = np.ndarray(clean_frame_shape, dtype=np.uint8, buffer=shm.buf, offset=0).copy()
            else:
                clean_frame_size = clean_frame_shape[0] * clean_frame_shape[1] * clean_frame_shape[2]
                frame = np.ndarray(director_frame_shape, dtype=np.uint8, buffer=shm.buf,
                                   offset=clean_frame_size).copy()

            if start_frame_id is None:
                start_frame_id = frame_id

            if len(pts3d) < 12:
                logger.info(f"[INI FRAME ONLINE] STAGE 2, frame_id = {frame_id}, len(pts3d) = {len(pts3d)} < 12")
                continue

            frame_height, frame_width = director_frame_shape[:2]
            gb_pts2d_reproj = project(pts3d, K, w2c, dist_coeffs)
            reproj_error = np.linalg.norm(gb_pts2d_reproj - pts2d, axis=-1).mean()
            if reproj_error > 20:
                logger.info(f"[INI FRAME ONLINE] STAGE 2, frame_id = {frame_id}, reproj_error = {reproj_error} > 20")
                continue

            # c_x = np.linalg.inv(w2c)[0][2]
            # if -10 < c_x < 10:
            logger.info(f"[INI FRAME ONLINE] STAGE 2, frame_id = {frame_id}, add into dict")
            need_update, to_replace_index, slot_indices = wp_frames.add(K, w2c, dist_coeffs, pts3d, pts2d, kpidx, frame_id, frame_height, loc_feats, bboxes, None, frame)

            if need_update:
                local_features = loc_feats['keypoints'][0].cpu().numpy()
                mask2d, _ = filter_keypoints_from_2d_constraints(frame_height, frame_width, local_features, bboxes)
                mask_all = loc_feats['local_features_mask']
                mask3d, loc_pts3d = filter_keypoints_from_3d_constraints(local_features, K, w2c, dist_coeffs)
                anchor = {
                    'K': K, 'w2c': w2c, 'dist_coeffs': dist_coeffs,
                    'local_features': {k: v.cpu() for k, v in loc_feats.items()},
                    'local_features_mask': mask_all,
                    'local_points3d': loc_pts3d,
                    'local_points3d_mask': mask3d,
                    'invalid_bboxes': bboxes,
                    'slot_indices': slot_indices,
                }
                self.keyframes.anchor(anchor, frame_id, to_replace_index=to_replace_index)

            if wp_frames.get_distribution() > self.config.online_anchor_init_2_ratio:
                break
        logger.info(f"[Init Key Frame Online] online init stage 2, ket frame set states : {self.keyframes.get_stats()}")
        self.online_init_processing_event2.clear()

        frames_dict = wp_frames.get_frames_dict()
        t_api = time.time()
        api_init_output = self.api_init_online(frames_dict, frame_height, frame_width, 'tripod_params_checkpoint2.npy')
        wp_frames.save_view_warmup_frames('warmup_frames_dir', 'warmup_frames_view_stage2')
        logger.info(f'[Init Key Frame Online] api_init_online stage 2 cost={time.time() - t_api:.2f}s')
        self.update_all_anchor_keyframes(api_init_output, replace_all=True)

        while True:  # 清空buffer
            data_dict = self.to_init_key_frame_online_buffer.get(timeout=0.1)
            if data_dict is None:
                break
        self.init_key_frames_ready_signal2.set()
        while not self.kp_match_anchor_init_ready2:
            time.sleep(0.1)
        self.online_init_done2.set()
        logger.info(f'[Init Key Frame Online] Init ket frames wave 2 done. Time cost = {round(time.time() - start, 2)} s')




