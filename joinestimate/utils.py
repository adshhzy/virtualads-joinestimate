import cv2
import os
import sys
import json
import random
import numpy as np
import math
import torch
import torch.nn.functional as F
import functools
import shutil
from scipy.spatial.transform import Rotation as R
from torch.multiprocessing import Manager, Lock, Value
from multiprocessing import shared_memory
from ctypes import c_bool
from loguru import logger
from scipy.optimize import least_squares
import time
import shapely
import pickle
import re
import torch.multiprocessing as mp
from tqdm import tqdm
from .solver.corner_constraints import tripod_prior_residual
from .geometry.pitch_geometry import PENALTY_ARC_LABELS
from .solver.projected_circle import apply_curve_keypoint_normals, normal_pixel_distance, penalty_arc_pixel_residual
from .solver.lower_line_residual import LOWER_MARKINGS, LOWER_MODES, lower_normal_distance, paint_weights


def __getattr__(name):
    """Load optional online-pipeline exports only when explicitly requested."""
    if name == "SharedMemoryPool":
        from ads_common import SharedMemoryPool
        return SharedMemoryPool
    if name == "cudasift":
        import cudasift
        return cudasift
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

CENTER_CIRCLE_RADIUS_M = 9.15
# Neighbouring samples on a short D share image evidence. Half the pixel
# residual reduces their pull on the adjacent penalty-area front.
PENALTY_ARC_RESIDUAL_SCALE = 0.5

keypoint_world_coords_2D = [[0., 0.], [52.5, 0.], [105., 0.], [0., 13.84], [16.5, 13.84], [88.5, 13.84], [105., 13.84],
                            [0., 24.84], [5.5, 24.84], [99.5, 24.84], [105., 24.84], [0., 30.34], [0., 30.34],
                            [105., 30.34], [105., 30.34], [0., 37.66], [0., 37.66], [105., 37.66], [105., 37.66],
                            [0., 43.16], [5.5, 43.16], [99.5, 43.16], [105., 43.16], [0., 54.16], [16.5, 54.16],
                            [88.5, 54.16], [105., 54.16], [0., 68.], [52.5, 68.], [105., 68.], [16.5, 26.68],
                            [52.5, 24.85], [88.5, 26.68], [16.5, 41.31], [52.5, 43.15], [88.5, 41.31], [19.99, 32.29],
                            [43.68, 31.53], [61.31, 31.53], [85., 32.29], [19.99, 35.7], [43.68, 36.46], [61.31, 36.46],
                            [85., 35.7], [11., 34.], [16.5, 34.], [20.15, 34.], [46.03, 27.53], [58.97, 27.53],
                            [43.35, 34.], [52.5, 34.], [52.5 + CENTER_CIRCLE_RADIUS_M, 34.], [46.03, 40.47], [58.97, 40.47], [84.85, 34.],
                            [88.5, 34.], [94., 34.]]  # 57
keypoint_world_coords_2D = [[x - 52.5, y - 34] for x, y in keypoint_world_coords_2D]
line_world_coords_3D = [[[0., 54.16, 0.], [16.5, 54.16, 0.]], [[16.5, 13.84, 0.], [16.5, 54.16, 0.]],
                        [[16.5, 13.84, 0.], [0., 13.84, 0.]], [[88.5, 54.16, 0.], [105., 54.16, 0.]],
                        [[88.5, 13.84, 0.], [88.5, 54.16, 0.]], [[88.5, 13.84, 0.], [105., 13.84, 0.]],
                        [[0., 37.66, -2.44], [0., 30.34, -2.44]], [[0., 37.66, 0.], [0., 37.66, -2.44]],
                        [[0., 30.34, 0.], [0., 30.34, -2.44]], [[105., 37.66, -2.44], [105., 30.34, -2.44]],
                        [[105., 30.34, 0.], [105., 30.34, -2.44]], [[105., 37.66, 0.], [105., 37.66, -2.44]],
                        [[52.5, 0., 0.], [52.5, 68, 0.]], [[0., 68., 0.], [105., 68., 0.]], [[0., 0., 0.], [0., 68., 0.]],
                        [[105., 0., 0.], [105., 68., 0.]], [[0., 0., 0.], [105., 0., 0.]], [[0., 43.16, 0.], [5.5, 43.16, 0.]],
                        [[5.5, 43.16, 0.], [5.5, 24.84, 0.]], [[5.5, 24.84, 0.], [0., 24.84, 0.]],
                        [[99.5, 43.16, 0.], [105., 43.16, 0.]], [[99.5, 43.16, 0.], [99.5, 24.84, 0.]],
                        [[99.5, 24.84, 0.], [105., 24.84, 0.]]]
line_world_coords_3D = [[[x1 - 52.5, y1 - 34, z1], [x2 - 52.5, y2 - 34, z2]] for [[x1, y1, z1], [x2,y2,z2]] in line_world_coords_3D]

line_world_coords_3D_interpolated = []

# 上边线外侧（y正方向）
num_lines = 3   # 加6根
spacing = 2.0   # 间隔0.5米
for i in range(1, num_lines + 1):
    y_offset = -34 - i * spacing  # 从34往上移
    line_world_coords_3D.append([[-52.5, y_offset, 0.], [52.5, y_offset, 0.]])

for line in line_world_coords_3D:
    p1 = np.array(line[0])
    p2 = np.array(line[1])

    # 计算线段长度
    length = np.linalg.norm(p2 - p1)

    # 根据长度决定分段数：每0.5单位长度分一段，最少1段，最多80段
    num_segments = max(1, int(length / 2))
    num_segments = min(num_segments, 30)

    # 生成细分后的线段
    for i in range(num_segments):
        t1 = i / num_segments
        t2 = (i + 1) / num_segments
        pt1 = p1 + t1 * (p2 - p1)
        pt2 = p1 + t2 * (p2 - p1)
        line_world_coords_3D_interpolated.append([pt1.tolist(), pt2.tolist()])

# 添加三个圆弧
r = CENTER_CIRCLE_RADIUS_M

# 圆弧1: 中心在 [0, 0, 0]，角度 0° 到 360°（完整圆）
center1 = np.array([0., 0., 0.])
num_points1 = 30  # 完整圆用100个点
for i in range(num_points1):
    ang1 = np.deg2rad(i * 360 / num_points1)
    ang2 = np.deg2rad((i + 1) * 360 / num_points1)
    pt1 = center1 + np.array([r * np.sin(ang1), r * np.cos(ang1), 0.])
    pt2 = center1 + np.array([r * np.sin(ang2), r * np.cos(ang2), 0.])
    line_world_coords_3D_interpolated.append([pt1.tolist(), pt2.tolist()])

# 圆弧2: 中心在 [11-52.5, 0, 0] = [-41.5, 0, 0]，角度 37° 到 143°
center2 = np.array([11.0 - 52.5, 0., 0.])  # = [-41.5, 0, 0]
num_points2 = 8  # 约106°的弧
for i in range(num_points2):
    ang1 = np.deg2rad(37 + i * (143 - 37) / num_points2)
    ang2 = np.deg2rad(37 + (i + 1) * (143 - 37) / num_points2)
    pt1 = center2 + np.array([r * np.sin(ang1), r * np.cos(ang1), 0.])
    pt2 = center2 + np.array([r * np.sin(ang2), r * np.cos(ang2), 0.])
    line_world_coords_3D_interpolated.append([pt1.tolist(), pt2.tolist()])

# 圆弧3: 中心在 [94-52.5, 0, 0] = [41.5, 0, 0]，角度 217° 到 323°
center3 = np.array([94.0 - 52.5, 0., 0.])  # = [41.5, 0, 0]
num_points3 = 8  # 约106°的弧
for i in range(num_points3):
    ang1 = np.deg2rad(217 + i * (323 - 217) / num_points3)
    ang2 = np.deg2rad(217 + (i + 1) * (323 - 217) / num_points3)
    pt1 = center3 + np.array([r * np.sin(ang1), r * np.cos(ang1), 0.])
    pt2 = center3 + np.array([r * np.sin(ang2), r * np.cos(ang2), 0.])
    line_world_coords_3D_interpolated.append([pt1.tolist(), pt2.tolist()])

loss_weights = np.ones(len(keypoint_world_coords_2D))
for p in [40, 46, 36, 43, 54, 39]: # 削弱半圆弧上点的影响
    loss_weights[p] = 1.0 # 0.3
for p in [33, 45, 30, 44, 34, 50, 31, 35, 55, 32, 56, 24, 4, 25, 5]: # 增加关键角点的影响
    loss_weights[p] = 1.0 # 2.0

middle_circle_points_index_list = [52, 53, 41, 42, 49, 51, 37, 38, 47, 48]
left_circle_points_index_list = [40, 46, 36]
right_circle_points_index_list = [43, 54, 39]


mid_line_3d = []
for i in [1, 28]:
    mid_line_3d.append([keypoint_world_coords_2D[i][0], keypoint_world_coords_2D[i][1], 0.])
mid_line_3d = np.asarray(mid_line_3d)


def correct_legacy_keypoint_51(pts3d, kpidx):
    """Copy warmup anchors and fix ID 51 only at its old template position (9, 0, 0)."""
    world = np.array(pts3d, dtype=np.float64, copy=True)
    if not world.size:
        return world, 0
    # Warmup files may already contain a fitted point elsewhere on the circle.
    at_old_position = np.isclose(world, [9., 0., 0.], atol=1e-6, rtol=0).all(axis=1)
    legacy = (np.asarray(kpidx).reshape(-1) == 51) & at_old_position
    world[legacy, 0] = CENTER_CIRCLE_RADIUS_M
    return world, int(np.count_nonzero(legacy))


def check_if_filed_too_small(K, w2c, th=0.5):
    # 镜头拉的过远时，球场过小，细节丢失，导致全局点不稳定，引起贴图频繁闪烁
    # 根据中线投影长度检测次镜头，用于过滤
    mid_line_3d_proj = project(mid_line_3d, K, w2c, [])
    mid_line_3d_height = abs(mid_line_3d_proj[0][1] - mid_line_3d_proj[1][1])
    if mid_line_3d_height < 1080 *th:
        return True, mid_line_3d_height
    return False, mid_line_3d_height / 1080


def update_pts3d_for_curve_points(pts3d, pts2d, kpidx, K, w2c, dist_coeffs, *, pitch=None):
    """Snap image-derived arc landmarks in place. Pass result.pitch for calibrated geometry."""
    if len(pts2d) == 0:
        return pts3d
    pts3d_unproj, valid_mask = unproject(pts2d, K, w2c, dist_coeffs, grounding=True)
    from .geometry.pitch_result import NOMINAL_CIRCLES

    circles = NOMINAL_CIRCLES if pitch is None else {
        name: pitch.circle(nominal) for name, nominal in NOMINAL_CIRCLES.items()
    }

    for i in range(len(kpidx)):
        pid = kpidx[i]

        # 确定圆心
        if pid in middle_circle_points_index_list:
            name = 'Middle circle'
        elif pid in left_circle_points_index_list:
            name = 'Circle left'
        elif pid in right_circle_points_index_list:
            name = 'Circle right'
        else:
            continue

        center, radius = circles[name]
        center = np.asarray(center)
        pt_3d_unproj = pts3d_unproj[i]
        if pitch is not None and not valid_mask[i]:
            continue

        # 计算从圆心到点的向量
        vec = pt_3d_unproj[:2] - center[:2]  # 只取xy平面
        distance = np.linalg.norm(vec)

        # 计算圆弧上最近的点：沿直线方向，长度为radius
        if distance > 0:
            direction = vec / distance
            if pitch is not None and name != 'Middle circle':
                lo, hi = pitch.arc_angles(NOMINAL_CIRCLES[name])
                mid = .5 * (lo + hi)
                angle = mid + (np.arctan2(direction[1], direction[0]) - mid + np.pi) % (2 * np.pi) - np.pi
                angle = np.clip(angle, lo, hi)
                direction = np.array([np.cos(angle), np.sin(angle)])
            new_xy = center[:2] + radius * direction
        else:
            # 理论上不会执行到这里，但为了数值稳定性保留
            # 使用单位向量 (1, 0) 作为默认方向
            inward = -1. if pitch is not None and name == 'Circle right' else 1.
            new_xy = center[:2] + radius * np.array([inward, 0.0])

        # 构建新的3D点，保持z坐标不变
        new_pts3d = np.array([new_xy[0], new_xy[1], pt_3d_unproj[2]])
        pts3d[i] = new_pts3d

    return pts3d
        


def show_time(func):
    """计时装饰器，支持GPU同步"""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # GPU同步（如果CUDA可用）
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        try:
            result = func(*args, **kwargs)
        finally:
            # 确保GPU操作完成
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            end_time = time.perf_counter()
            elapsed_time = end_time - start_time

            # 打印耗时（根据时间长短自动调整单位）
            if elapsed_time >= 1:
                logger.info(f"[{func.__name__}] 耗时: {elapsed_time:.4f} 秒")
            elif elapsed_time >= 1e-3:
                logger.info(f"[{func.__name__}] 耗时: {elapsed_time * 1000:.2f} 毫秒")
            else:
                logger.info(f"[{func.__name__}] 耗时: {elapsed_time * 1e6:.2f} 微秒")

        return result

    return wrapper

class ExpandableSharedMemoryPool:
    """支持动态扩容的共享内存池，专供 KeyFrameSet 使用。

    与 SharedMemoryPool 的区别：
    - 使用 Manager().dict() 管理槽位状态，支持运行时动态增加 slot
    - 池满时自动创建新的共享内存块，直到达到 max_expand_size 上限
    - max_expand_size=0 表示不限制扩容
    """

    def __init__(self, initial_size, image_shape, task_id, name_prefix='shm', max_expand_size=0):
        self.lock = mp.Lock()
        self.initial_size = initial_size
        self.image_shape = image_shape
        self.task_id = task_id
        self.name_prefix = name_prefix
        self.max_expand_size = max_expand_size  # 0 表示不限制扩容

        # Manager 仅用于创建代理对象，不保存引用，因为 Manager 对象本身不可被 pickle 序列化
        # (spawn 模式下子进程启动需要 pickle 所有参数，Manager 内部持有 weakref 导致序列化失败)
        _manager = mp.Manager()
        self.slot_busy = _manager.dict()  # slot_index -> bool
        self.shm_pool_size = _manager.Value('i', 0)
        self.current_capacity = _manager.Value('i', initial_size)

        for i in range(initial_size):
            self.slot_busy[i] = False

    def _create_shm_slot(self, slot_index, img_num=1):
        """创建指定索引的共享内存块"""
        w, h, c = self.image_shape
        shm_size = w * h * c * img_num
        shm_name = f"{self.name_prefix}_{slot_index}_{self.task_id}"
        try:
            existing_shm = shared_memory.SharedMemory(name=shm_name)
            existing_shm.close()
            existing_shm.unlink()
        except FileNotFoundError:
            pass
        except Exception as e:
            print("error checking shared_memory {}, e:{}".format(shm_name, e))
        try:
            shared_memory.SharedMemory(name=shm_name, create=True, size=shm_size)
        except Exception as e:
            print("create shared_memory failed, shm_name:{}, e:{}".format(shm_name, e))
            return False
        return True

    def init_all_shared_memory(self, img_num=1):
        for i in range(self.initial_size):
            self._create_shm_slot(i, img_num)
        print(f"[ExpandableShareMemoryPool] Init slot, shm_name last = {self.name_prefix}_{self.initial_size - 1}_{self.task_id}")

    def destory_all_shared_memory(self):
        for i in range(self.current_capacity.value):
            shm_name = f"{self.name_prefix}_{i}_{self.task_id}"
            try:
                shm = shared_memory.SharedMemory(shm_name)
                shm.close()
                shm.unlink()
            except Exception as e:
                print("destory shared memory failed, shm name:{}, e:{}".format(shm_name, e))

    def _try_expand(self):
        """尝试扩容：创建新的共享内存 slot 并注册到池中。
        返回新 slot 的索引，无法扩容时返回 -1。
        调用方需已持有 self.lock。
        """
        cap = self.current_capacity.value
        if self.max_expand_size > 0 and cap >= self.max_expand_size:
            print(f"[ExpandableShareMemoryPool] Cannot expand: reached max_expand_size={self.max_expand_size}, current={cap}")
            return -1

        new_index = cap
        # 释放锁期间创建共享内存（IO 操作不应持锁）
        self.lock.release()
        try:
            success = self._create_shm_slot(new_index)
        finally:
            self.lock.acquire()

        if not success:
            return -1

        self.slot_busy[new_index] = False
        self.current_capacity.value = new_index + 1
        logger.info(f"[ExpandableShareMemoryPool] Expanded: new_slot={new_index}, total_capacity={self.current_capacity.value}, max_expand_size={self.max_expand_size}")
        return new_index

    def get_free_slot(self):
        """获取空闲的共享内存槽位索引，池满时自动尝试扩容"""
        with self.lock:
            for i in range(self.current_capacity.value):
                if not self.slot_busy.get(i, False):
                    return i
            return self._try_expand()

    def set_slot_busy(self, index):
        """标记槽位为占用状态"""
        with self.lock:
            self.slot_busy[index] = True
            self.shm_pool_size.value += 1

    def set_slot_free(self, index):
        """标记槽位为空闲状态"""
        with self.lock:
            self.slot_busy[index] = False
            self.shm_pool_size.value -= 1

    def is_shm_pool_full(self):
        """判断共享内存池是否已满（含扩容后的容量）"""
        with self.lock:
            if self.max_expand_size > 0:
                return self.shm_pool_size.value >= self.max_expand_size
            return False

    def get_shm_pool_size(self):
        """获取共享内存池已使用的 size"""
        with self.lock:
            return self.shm_pool_size.value


class KeyFrameSet:
    """
    < 1100000
    {
    'K'                       222
    'w2c'                     278
    'k1'                      21
    'local_features'          1062193
            {
             $"keypoints"                8590
             $"keypoint_scores"          4490
             $"descriptors"              1048989
            }
    'local_features_mask'     1176
    'local_points3d'          24730
    'local_points3d_mask'     1176
    'invalid_bboxes'          348
    }
    """
    def __init__(self, max_items=4, interval=2, shm_size=320, task_id=0, max_expand_size=0):
        self.max_items = max_items
        self.interval = interval

        manager = Manager()

        self.task_id = task_id

        self.key_frame_set_smp_name_prefix = 'key_frame_set'
        self.key_frame_set_smp = ExpandableSharedMemoryPool(shm_size, (1100000, 1, 1), task_id, name_prefix=self.key_frame_set_smp_name_prefix, max_expand_size=max_expand_size)
        self.key_frame_set_smp.init_all_shared_memory(1)

        self.prev_index_pool = manager.list()
        self.anchor_index_pool = manager.list()

        self.update_cnt = Value('i', 0)  # 共享计数器

        self.lock = Lock()

    def put_data_to_smp_with_serialize(self, data, prefix):
        smp = getattr(self, f'{prefix}_smp')
        shm_idx = -1
        while True:
            if not smp.is_shm_pool_full():
                shm_idx = smp.get_free_slot()
            if shm_idx == -1:
                time.sleep(0.002)
                continue
            break

        shm_name = f"{prefix}_{shm_idx}_{self.task_id}"
        serialized_data = pickle.dumps(data)
        shm = shared_memory.SharedMemory(name=shm_name)
        shm.buf[:len(serialized_data)] = serialized_data

        smp.set_slot_busy(shm_idx)

        return shm_name, len(serialized_data)

    def put_data_to_smp_with_replace(self, data, shm_name):
        serialized_data = pickle.dumps(data)
        shm = shared_memory.SharedMemory(name=shm_name)
        shm.buf[:] = b'\x00' * len(shm.buf)
        shm.buf[:len(serialized_data)] = serialized_data

        return shm_name, len(serialized_data)

    def get_w2c_from_shm(self, item):
        w2c_shm_name = item['w2c_shm_name']
        w2c_data_size = item['w2c_data_size']
        shm = shared_memory.SharedMemory(w2c_shm_name)
        w2c = np.ndarray(w2c_data_size, dtype=np.float64, buffer=shm.buf).copy()

        return w2c

    def get_data_from_shm(self, item):
        key_frame_set_shm_name = item['key_frame_set_shm_name']
        key_frame_set_data_size = item['key_frame_set_data_size']
        shm = shared_memory.SharedMemory(key_frame_set_shm_name)
        deserialized_data = bytes(shm.buf[:key_frame_set_data_size])
        key_frame_set = pickle.loads(deserialized_data)

        return key_frame_set

    def update(self, item, frame_index):
        with self.lock:
            key_frame_set_shm_name, key_frame_set_data_size = self.put_data_to_smp_with_serialize(item, 'key_frame_set')

            current_cnt = self.update_cnt.value
            self.update_cnt.value = current_cnt + 1

            current_pool = list(self.prev_index_pool)
            current_pool.append({'frame_index': frame_index,
                                 'key_frame_set_shm_name': key_frame_set_shm_name,
                                 'key_frame_set_data_size': key_frame_set_data_size})

            if len(current_pool) > self.max_items:
                # unset poped smp slot
                dict_to_pop = list(self.prev_index_pool)[0]
                for prefix in ['key_frame_set']:
                    pattern = fr'^{prefix}_(\d+)_\d+$'
                    shm_name_to_pop = dict_to_pop[f'{prefix}_shm_name']
                    match = re.match(pattern, shm_name_to_pop)
                    if match is None:
                        raise ValueError("[KeyFrameSet] Free shm slot with invalid shm name")
                    slot_id = int(match.group(1))
                    smp = getattr(self, f'{prefix}_smp')
                    smp.set_slot_free(slot_id)

                # pop left key frame
                current_pool = current_pool[-self.max_items:]
            self.prev_index_pool[:] = current_pool

    def anchor(self, item, frame_index, to_replace_index=None):
        with self.lock:
            if to_replace_index is not None:
                for i in range(len(self.anchor_index_pool)):
                    anchor = self.anchor_index_pool[i]
                    if anchor['frame_index'] == to_replace_index:
                        shm_name = anchor['key_frame_set_shm_name']
                        key_frame_set_shm_name, key_frame_set_data_size = self.put_data_to_smp_with_replace(item, shm_name)
                        current_pool = list(self.anchor_index_pool)
                        current_pool[i] = {'frame_index': frame_index,
                                           'key_frame_set_shm_name': key_frame_set_shm_name,
                                           'key_frame_set_data_size': key_frame_set_data_size}
                        self.anchor_index_pool[:] = current_pool
                        break
            else:
                key_frame_set_shm_name, key_frame_set_data_size = self.put_data_to_smp_with_serialize(item, 'key_frame_set')

                current_cnt = self.update_cnt.value
                self.update_cnt.value = current_cnt + 1

                current_pool = list(self.anchor_index_pool)
                current_pool.append({'frame_index': frame_index,
                                     'key_frame_set_shm_name': key_frame_set_shm_name,
                                     'key_frame_set_data_size': key_frame_set_data_size})
                self.anchor_index_pool[:] = current_pool

    def __iter__(self):
        for i, item in enumerate(list(self.prev_index_pool)):
            if i % self.interval == 1:
                yield self.get_data_from_shm(item)

    def iter_w2c(self):
        for i, item in enumerate(list(self.prev_index_pool)):
            if i % self.interval == 1:
                yield item

        for item in list(self.anchor_index_pool):
            yield item

    def get_all_anchors(self):
        all_anchors = []
        for item in list(self.anchor_index_pool):
            keyframe = self.get_data_from_shm(item)
            keyframe['frame_index'] = item['frame_index']
            all_anchors.append(keyframe)
        return all_anchors

    def get_all_prev(self, current_frame_indexes, kp_match_frame_id, tolerance=4):
        all_prevs = {}
        prev_index_list = list(self.prev_index_pool)
        for item in prev_index_list:
            if item['frame_index'] in current_frame_indexes:
                continue
            if kp_match_frame_id - item['frame_index'] > tolerance:
                continue
            keyframe = self.get_data_from_shm(item)
            keyframe['frame_index'] = item['frame_index']
            all_prevs[item['frame_index']] = keyframe
        return all_prevs

    def __len__(self):
        with self.lock:
            return len(list(self.anchor_index_pool)) + len(list(self.prev_index_pool))

    def clear(self):
        """清空所有数据的辅助方法"""
        with self.lock:
            self.prev_index_pool[:] = []
            self.anchor_index_pool[:] = []
            self.key_frame_set_smp.destory_all_shared_memory()

    def get_stats(self):
        """获取当前状态的辅助方法"""
        with self.lock:
            return {
                'prev_index_pool size': len(self.prev_index_pool),
                'anchor_index_pool size': len(self.anchor_index_pool),
                'key_frame_smp size': self.key_frame_set_smp.get_shm_pool_size()
            }


class CameraParams:
    def __init__(self):
        manager = Manager()
        self.prev_w2c = manager.list()
        self.prev_K = manager.list()
        self.prev_dist_coeffs = manager.list()
        self.distort_params = manager.list()
        self.tripod_params = manager.list()
        self.camera_params = manager.list()
        self.lock = Lock()
        self.main_cam_flag = manager.Value(c_bool, True)

    def set_main_cam_flag(self, b):
        self.main_cam_flag.value = b
        if not b:
            self.set_prev(np.asarray([]), np.asarray([]), np.asarray([]))

    def get_main_cam_flag(self):
        return self.main_cam_flag.value

    def set_prev(self, prev_K, prev_w2c, prev_dist_coeffs):
        with self.lock:
            self.prev_K[:] = prev_K.tolist()
            self.prev_w2c[:] = prev_w2c.tolist()
            self.prev_dist_coeffs[:] = prev_dist_coeffs.tolist()

    def set_distort_params(self, distort_params):
        if distort_params is not None:
            with self.lock:
                new_list = distort_params.tolist()
                self.distort_params[:] = new_list

    def set_tripod_params(self, tripod_params):
        with self.lock:
            new_list = tripod_params.tolist()
            self.tripod_params[:] = new_list

    def set_camera_params(self, camera_params):
        with self.lock:
            new_list = camera_params.tolist()
            self.camera_params[:] = new_list

    def get_prev(self):
        with self.lock:
            if len(self.prev_K) == 0:
                prev_K = None
            else:
                prev_K = np.asarray(list(self.prev_K))

            if len(self.prev_w2c) == 0:
                prev_w2c = None
            else:
                prev_w2c = np.asarray(list(self.prev_w2c))

            if len(self.prev_dist_coeffs) == 0:
                prev_dist_coeffs = None
            else:
                prev_dist_coeffs = np.asarray(list(self.prev_dist_coeffs))

            return prev_K, prev_w2c, prev_dist_coeffs

    def get_prev_w2c(self):
        with self.lock:
            if len(self.prev_w2c) == 0:
                return None
            prev_w2c = np.asarray(list(self.prev_w2c))
            return prev_w2c

    def get_distort_params(self):
        with self.lock:
            distort_params = np.asarray(list(self.distort_params))
            return distort_params

    def get_tripod_params(self):
        with self.lock:
            tripod_params = np.asarray(list(self.tripod_params))
            return tripod_params

    def get_camera_params(self):
        with self.lock:
            camera_params = np.asarray(list(self.camera_params))
            return camera_params


class CameraParamsDict:
    def __init__(self, max_size=50):
        manager = Manager()
        self.shared_dict = manager.dict()
        self.max_size = max_size
        self.dict_size = manager.Value('i', 0)
        self.lock = Lock()

    def set_prev(self, frame_id, prev_K, prev_w2c, prev_dist_coeffs):
        with self.lock:
            if self.dict_size.value >= self.max_size:
                if self.shared_dict:
                    oldest_key = min(self.shared_dict.keys())
                    del self.shared_dict[oldest_key]
                    self.dict_size.value -= 1

            self.shared_dict[frame_id] = {
                'K': prev_K.tolist(),
                'w2c': prev_w2c.tolist(),
                'dist_coeffs': prev_dist_coeffs.tolist(),
            }
            self.dict_size.value += 1

    def find_nearest_frame(self, frame_id):
        """查找与输入frame_id最接近的frame_id"""
        with self.lock:
            if not self.shared_dict:
                return None

            # 找到与目标frame_id差值最小的key
            nearest_frame = min(self.shared_dict.keys(),
                                key=lambda x: abs(x - frame_id))
            return nearest_frame

    def get_prev(self, frame_id, remove=False):
        with self.lock:
            if frame_id not in self.shared_dict:
                return None, None, None

            data = self.shared_dict[frame_id]
            if remove:
                del self.shared_dict[frame_id]
                self.dict_size.value -= 1

            # 转换为numpy数组并返回
            prev_K = np.asarray(list(data['K'])) if len(data['K']) > 0 else None
            prev_w2c = np.asarray(list(data['w2c'])) if len(data['w2c']) > 0 else None
            prev_dist_coeffs = np.asarray(list(data['dist_coeffs'])) if len(data['dist_coeffs']) > 0 else None
            return prev_K, prev_w2c, prev_dist_coeffs

    def clear_all(self):
        with self.lock:
            self.shared_dict.clear()
            self.dict_size.value = 0

    def get_size(self):
        """获取当前字典大小"""
        with self.lock:
            return self.dict_size.value

    def contains(self, frame_id):
        """检查是否包含某个frame_id"""
        with self.lock:
            return frame_id in self.shared_dict

    def get_all_keys(self):
        """获取所有frame_id列表"""
        with self.lock:
            return list(self.shared_dict.keys())

    def get_max_size(self):
        """获取最大容量"""
        return self.max_size


def filter_keypoints_from_2d_constraints(frame_height, frame_width, keypoints2d, invalid_bboxes,
                                         roi=(0.20, 0.20, 0.80, 0.80)):
    mask = np.zeros(keypoints2d.shape[0], dtype=bool)

    # region-of-interest (ROI)
    x_min = frame_width * roi[0]
    y_min = frame_height * roi[1]
    x_max = frame_width * roi[2]
    y_max = frame_height * roi[3]
    valid_bboxes = [[x_min, y_min, x_max, y_max]]
    points_shapely = shapely.points(keypoints2d)
    valid_region = shapely.STRtree([shapely.box(bbox[0], bbox[1], bbox[2], bbox[3]) for bbox in valid_bboxes])
    query_result = valid_region.query(points_shapely, predicate="within")
    mask[query_result[0]] = True

    # athlete bounding boxes
    offset = 8
    invalid_region = shapely.STRtree([shapely.box(bbox[0] - offset , bbox[1] - offset, bbox[2] + offset, bbox[3] + offset) for bbox in invalid_bboxes])
    query_result = invalid_region.query(points_shapely, predicate="within")
    mask[query_result[0]] = False

    return mask, valid_bboxes


def pan_tilt_roll_to_orientation(pan, tilt, roll):
    """
    Conversion from euler angles to orientation matrix.
    :param pan:
    :param tilt:
    :param roll:
    :return: orientation matrix (c2w)
    """
    Rpan = np.array([
        [np.cos(pan), -np.sin(pan), 0],
        [np.sin(pan), np.cos(pan), 0],
        [0, 0, 1]])
    Rroll = np.array([
        [np.cos(roll), -np.sin(roll), 0],
        [np.sin(roll), np.cos(roll), 0],
        [0, 0, 1]])
    Rtilt = np.array([
        [1, 0, 0],
        [0, np.cos(tilt), -np.sin(tilt)],
        [0, np.sin(tilt), np.cos(tilt)]])
    rotMat = np.dot(Rpan, np.dot(Rtilt, Rroll))
    return rotMat


def get_tripod_camera_w2c(elevation, azimuth, location, roll=0.6, axis_offset=0.0):
    """
    Args:
        elevation: 相机 elevation，弧度
        azimuth:   相机 azimuth，弧度
        location:  相机轴心世界坐标 (3,)（原为相机光心，现语义为轴心）
        roll:      相机绕光轴旋转角度，单位为度
                   正值表示相机逆时针歪头
                   默认 0.6 度
        axis_offset: 光心相对轴心沿 lookat(相机朝向)方向的偏离距离(米)
                   光心位置 = 轴心 + axis_offset * lookat(单位向量)
                   正值表示光心位于轴心前方, 默认 0(此时光心=轴心, 兼容旧行为)

    Returns:
        w2c: (4, 4) 世界坐标到相机坐标的变换矩阵
    """
    roll = np.deg2rad(roll)

    lookat = np.array([
        np.sin(elevation) * np.sin(azimuth + np.pi),
        np.sin(elevation) * np.cos(azimuth + np.pi),
        np.cos(elevation)
    ])
    up = np.array([
        np.cos(elevation) * np.sin(azimuth + np.pi),
        np.cos(elevation) * np.cos(azimuth + np.pi),
        - np.sin(elevation)
    ])
    right = np.cross(lookat, up)
    right = right / np.linalg.norm(right)

    Rc2w = np.stack([right, -up, lookat], axis=-1)

    # Roll: 绕相机局部 Z 轴旋转
    c, s = np.cos(roll), np.sin(roll)

    R_roll = np.array([
        [ c,  s, 0],
        [-s,  c, 0],
        [ 0,  0, 1]
    ])

    Rc2w = Rc2w @ R_roll

    # 光心 = 轴心 + 沿 lookat 方向的偏离(R_roll 不改变 lookat 方向, 即 Rc2w 第三列)
    optical_center = np.asarray(location).reshape(3) + axis_offset * lookat
    tc2w = optical_center.reshape(3, 1)
    c2w = Rt(Rc2w, tc2w)
    w2c = np.linalg.inv(c2w)

    return w2c


def Rt(R, t):
    if isinstance(R, np.ndarray):
        M = np.eye(4)
        M[:3,:3] = R
        M[:3,3:] = t

    else:
        raise NotImplementedError

    return M


def get_pts3d_on_ground(pts2d, K, w2c):
    K_inv       = np.linalg.inv(K)
    c2w         = np.linalg.inv(w2c)
    Rc2w, tc2w  = c2w[:3,:3], c2w[:3,3:]

    # (N,3)
    pts2d   = np.concatenate((pts2d, np.ones((pts2d.shape[0],1))), axis=-1)
    # (3,N)
    dir_cam = K_inv @ pts2d.T
    dir_cam = dir_cam / np.linalg.norm(dir_cam, axis=0, keepdims=True)

    # ray equation for ground (z=0):
    # test code ' (tc2w + t * Rc2w * dir_cam)[2] = 0
    # (3,N)
    dir_world = Rc2w @ dir_cam
    # (N)
    t = - tc2w[2] / dir_world[2]
    # (N,3)
    pts3d = tc2w + t * dir_world
    pts3d = pts3d.T
    # (N)
    valid_mask = (dir_world[2] != 0.0) & (t > 0.0)

    return pts3d, valid_mask


def filter_keypoints_from_3d_constraints(keypoints2d, K, w2c, dist_coeffs):
    # pts3d, valid_mask = get_pts3d_on_ground(keypoints2d, K, w2c)
    pts3d, valid_mask = unproject(keypoints2d, K, w2c, dist_coeffs, grounding=True)

    margin = 1.0
    mask = (np.abs(pts3d[:, 0]) < 105 * 0.5 + margin) & (np.abs(pts3d[:, 1]) < 68 * 0.5 + margin)

    mask = mask & valid_mask
    return mask, pts3d


def api_get_ad_homography(
        K, w2c,
        coord3ds=None,
        image_height=512,  # AD image height, NOT live stream image height
        image_width=512,  # AD image widht, NOT live stream image height 
):
    H_list = []
    for coord3d in coord3ds:
        # paired
        coord3d = np.array(coord3d)  # coord3d: tl, tr, bl, br
        coord3d = np.concatenate((coord3d, np.ones((coord3d.shape[0], 1))), axis=-1)

        dst_pt2d = K @ w2c[:3] @ coord3d.T
        dst_pt2d = dst_pt2d.T
        dst_pt2d = dst_pt2d[:, :-1] / dst_pt2d[:, -1:]

        src_pt2d = np.array([[0, image_height], [0, 0], [image_width, 0], [image_width, image_height]])

        # rendering
        H, _ = cv2.findHomography(src_pt2d, dst_pt2d, cv2.RANSAC, 5.0)
        H_list.append(H)

    return H_list


def project_3d_to_2d(K, w2c, coord3d):
    """
    将3D点投影到2D图像坐标
    """
    coord3d = np.array(coord3d)  # coord3d: tl, tr, bl, br
    coord3d = np.concatenate((coord3d, np.ones((coord3d.shape[0], 1))), axis=-1)

    dst_pt2d = K @ w2c[:3] @ coord3d.T
    dst_pt2d = dst_pt2d.T
    dst_pt2d = dst_pt2d[:, :-1] / dst_pt2d[:, -1:]

    return dst_pt2d


def calculate_homography(advert_size, points_2d):
    """
    计算从广告图像到目标区域的单应矩阵
    """
    # 广告图像的四个角点
    src_points = np.array([
        [0, advert_size[1]],
        [0, 0],
        [advert_size[0], 0],
        [advert_size[0], advert_size[1]]
    ], dtype=np.float32)

    # 目标区域的四个角点
    dst_points = np.array(points_2d, dtype=np.float32)

    # 计算单应矩阵
    M, status = cv2.findHomography(src_points, dst_points)
    return M


def get_bounding_box(points_2d, frame_size):
    """
    计算2D点的包围盒，并检查是否超出边界
    """
    x_coords = [p[0] for p in points_2d]
    y_coords = [p[1] for p in points_2d]

    x_min = int(max(0, min(x_coords)))
    y_min = int(max(0, min(y_coords)))
    x_max = int(min(frame_size[0], max(x_coords)))
    y_max = int(min(frame_size[1], max(y_coords)))

    # 检查是否完全超出边界
    is_completely_out = (max(x_coords) < 0 or min(x_coords) > frame_size[0] or
                         max(y_coords) < 0 or min(y_coords) > frame_size[1])

    # 检查是否有有效区域（宽高是否大于0）
    has_valid_area = (x_max > x_min and y_max > y_min)
    # 计算交集占points_2d的比例
    intersection_ratio = 0.0
    if has_valid_area:
        bbox_area = (x_max - x_min) * (y_max - y_min)
        ad_area = (max(x_coords) - min(x_coords)) * (max(y_coords) - min(y_coords))
        total_points = len(points_2d)
        if total_points > 0:
            intersection_ratio = bbox_area / ad_area

    bbox = [x_min, y_min, x_max, y_max]
    x_center_dis = abs((frame_size[0] - x_min - x_max)/2)
    y_center_dis = abs((frame_size[1] - y_min - y_max)/2)
    # is_center = x_center_dis <= 500 and y_center_dis <= 300
    # space = 30
    # is_center = (x_min >= space and x_max <= frame_size[0] - space and y_min >= space
    #              and y_max <= frame_size[1] - space)
    # is_center = True
    space = -30
    is_center = (min(x_coords) >= space and max(x_coords) <= frame_size[0] - space and min(y_coords) >= space and max(y_coords) <= frame_size[1] - space)
    # is_center = True

    return bbox, is_completely_out, has_valid_area, intersection_ratio, is_center


def adjust_homography_to_bbox_origin(M, bbox):
    """
    调整单应矩阵，使其以bbox的(x1, y1)为原点
    """
    x1, y1, x2, y2 = bbox

    # 创建平移矩阵：将坐标系平移到bbox原点
    T_translate = np.array([
        [1, 0, -x1],
        [0, 1, -y1],
        [0, 0, 1]
    ], dtype=np.float32)

    # 调整单应矩阵：M_adjusted = T_translate × M
    M_adjusted = T_translate @ M

    return M_adjusted


def draw_ad(frame, image, M, bbox, is_completely_out, has_valid_area):
    if is_completely_out or not has_valid_area:
        return frame

    [x1, y1, x2, y2] = bbox

    rendered_frame = frame
    mask = np.ones_like(image) if image.shape[-1] == 3 else np.stack([image[..., -1] / 255.] * 3, axis=-1)
    projected_image = cv2.warpPerspective(image[..., :3], M, (x2 - x1, y2 - y1))
    projected_mask = cv2.warpPerspective(mask, M, (x2 - x1, y2 - y1))

    rendered_frame[y1:y2, x1:x2] = rendered_frame[y1:y2, x1:x2] * (
                1 - projected_mask) + projected_image * projected_mask

    return rendered_frame.astype(np.uint8)


def draw_matches(img1, kp1, img2, kp2, matches, good_matches=None):
    # canvas
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    canvas = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
    canvas[:h1, :w1, :] = img1
    canvas[:h2, w1:w1+w2, :] = img2

    # matches
    for m in matches:
        idx1, idx2 = m
        (x1, y1) = kp1[idx1][:2].astype(int)
        (x2, y2) = kp2[idx2][:2].astype(int)
        if good_matches is None:
            point_color = line_color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        else:
            point_color = (255, 0, 0)
            line_color = (0, 0, 255)
        cv2.circle(canvas, (x1, y1), 3, point_color, -1)
        cv2.circle(canvas, (x2 + w1, y2), 3, point_color, -1)
        cv2.line(canvas, (x1, y1), (x2 + w1, y2), line_color, 1)

    return canvas

def compute_reprojection_error(K_lst, w2c_lst, dist_coeffs_lst, pts3d_lst, pts2d_lst):

    reproj_error_lst = []
    for i, (pts3d, pts2d) in enumerate(zip(pts3d_lst, pts2d_lst)):
        K, w2c, dist_coeffs = K_lst[i], w2c_lst[i], dist_coeffs_lst[i] if dist_coeffs_lst is not None else None

        pts2d_proj = project(pts3d, K, w2c, dist_coeffs)
        reproj_error = np.linalg.norm(pts2d_proj - pts2d, axis=1)
        reproj_error_lst.append(reproj_error)

    err = np.concatenate(reproj_error_lst).mean(axis=0)
    return err


def undistort_2d_points(pts2d, K, dist_coeffs):
    if (dist_coeffs is None) or (len(dist_coeffs) == 0):
        return pts2d
    elif len(dist_coeffs) == 1:
        dist_coeffs = np.array([dist_coeffs[0], 0, 0, 0, 0], dtype=np.float64)
    elif len(dist_coeffs) == 2:
        dist_coeffs = np.array([dist_coeffs[0], dist_coeffs[1], 0, 0, 0], dtype=np.float64)
    elif len(dist_coeffs) == 3:
        dist_coeffs = np.array([dist_coeffs[0], dist_coeffs[1], dist_coeffs[2], 0, 0], dtype=np.float64)
    elif len(dist_coeffs) == 4:
        dist_coeffs = np.array([dist_coeffs[0], dist_coeffs[1], dist_coeffs[2], dist_coeffs[3], 0], dtype=np.float64)
    elif len(dist_coeffs) == 5:
        dist_coeffs = np.array([dist_coeffs[0], dist_coeffs[1], dist_coeffs[2], dist_coeffs[3], dist_coeffs[4]], dtype=np.float64)
    else:
        raise NotImplementedError

    pts2d_undistorted = cv2.undistortPoints(pts2d[:,None,:], K, dist_coeffs, None, K)
    pts2d_undistorted = pts2d_undistorted[:,0,:]
    return pts2d_undistorted


def unproject(pi, K, w2c, dist_coeffs, grounding=False):
    K_inv = np.linalg.inv(K)
    c2w = np.linalg.inv(w2c)
    Rc2w, tc2w = c2w[:3, :3], c2w[:3, 3:]

    # undistort
    pi_undistort = undistort_2d_points(pi, K, dist_coeffs)

    # unproject
    # (N,3)
    pts3d = np.concatenate((pi_undistort, np.ones((pi_undistort.shape[0], 1))), axis=-1)
    # (3,N)
    dir_cam = K_inv @ pts3d.T
    dir_cam = dir_cam / np.linalg.norm(dir_cam, axis=0, keepdims=True)

    # (3,N)
    dir_world = Rc2w @ dir_cam

    if grounding:
        # ray equation for ground (z=0):
        # (tc2w + t * Rc2w * dir_cam)[2] = 0
        # (N)
        t = - tc2w[2] / dir_world[2]
        # (N,3)
        pts3d = tc2w + t * dir_world
        pts3d = pts3d.T
        # (N)
        valid_mask = (dir_world[2] != 0.0) & (t > 0.0)
    else:
        # (N,3)
        pts3d = tc2w + dir_world
        pts3d = pts3d.T
        # (N)
        valid_mask = None

    return pts3d, valid_mask


def project(pw, K, w2c, dist_coeffs=None):
    # world to camera
    Rw2c    = w2c[:3,:3]
    tw2c    = w2c[:3,3:]
    pc      = Rw2c @ pw.T + tw2c
    x       = pc[0] / pc[2]
    y       = pc[1] / pc[2]

    # distort
    if (dist_coeffs is None) or (len(dist_coeffs) == 0):
        k1, k2, p1, p2, k3 = 0., 0., 0., 0., 0.
    elif len(dist_coeffs) == 1:
        k1, k2, p1, p2, k3 = dist_coeffs[0], 0., 0., 0., 0.
    elif len(dist_coeffs) == 2:
        k1, k2, p1, p2, k3 = dist_coeffs[0], dist_coeffs[1], 0., 0., 0. 
    elif len(dist_coeffs) == 3:
        k1, k2, p1, p2, k3 = dist_coeffs[0], dist_coeffs[1], dist_coeffs[2], 0., 0. 
    elif len(dist_coeffs) == 4:
        k1, k2, p1, p2, k3 = dist_coeffs[0], dist_coeffs[1], dist_coeffs[2], dist_coeffs[3], 0. 
    elif len(dist_coeffs) == 5:
        k1, k2, p1, p2, k3 = dist_coeffs[0], dist_coeffs[1], dist_coeffs[2], dist_coeffs[3], dist_coeffs[4] 
    else:
        raise NotImplementedError

    # - radial distort
    r2 = x**2 + y**2
    radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    x_dist = x * radial
    y_dist = y * radial

    # - tangential distort
    x_dist += 2 * p1 * x * y + p2 * (r2 + 2 * x**2)
    y_dist += p1 * (r2 + 2 * y**2) + 2 * p2 * x * y

    # camera to image
    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
    u = fx * x_dist + cx
    v = fy * y_dist + cy

    return np.stack([u,v], axis=-1)

def batch_point_line_distance_3d(p0, p1, points):
    """
    批量计算多个三维点到直线 p0-p1 的距离（向量化实现，高效）
    参数：
        p0: 直线上一点，形如 [x0,y0,z0] 或 (x0,y0,z0)
        p1: 直线上另一点，形如 [x1,y1,z1] 或 (x1,y1,z1)
        points: 待计算的点集，形状为 (N,3)（N 个点，每行一个点）
    返回：
        distances: 每个点到直线的距离，形状为 (N,) 的数组
    """
    # 转换为 numpy 数组（确保类型和维度）
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)  # 形状 (N,3)

    # 预计算直线的固定参数（仅计算一次）
    v = p1 - p0  # 直线方向向量，形状 (3,)
    norm_v = np.linalg.norm(v)  # 方向向量的模长（标量）
    if norm_v < 1e-12:  # 避免 p0 和 p1 重合导致除零错误
        raise ValueError("p0 和 p1 不能是同一点，无法确定直线")

    # 批量计算所有点到 p0 的向量 w (形状 N×3)
    w = points - p0  # 广播运算：(N,3) - (3,) → (N,3)

    # 批量计算叉乘 (形状 N×3)
    cross = np.cross(w, v)  # 沿第1轴（每个点的3个坐标）叉乘

    # 批量计算叉乘的模长（形状 N,），再除以直线方向向量的模长
    norm_cross = np.linalg.norm(cross, axis=1)  # 沿第1轴计算每个叉乘的模长
    distances = norm_cross / norm_v

    return distances



def parse_params(resolution, camera_params, tripod_params, distort_params=None):
    height, width = resolution

    # variables
    assert len(camera_params) >= 3 and len(camera_params) <= 8
    fovy, pan, tilt = camera_params[:3]

    # tripod_params 支持 3/4/5 元: [x,y,z] / [x,y,z,roll] / [x,y,z,roll,axis_offset]
    if len(tripod_params) == 3:
        location = tripod_params
        roll = 0.0
        axis_offset = 0.0
    elif len(tripod_params) == 4:
        location = tripod_params[:3]
        roll = tripod_params[3]
        axis_offset = 0.0
    else:
        location = tripod_params[:3]
        roll = tripod_params[3]
        axis_offset = tripod_params[4]

    # K
    focal = 0.5 * height / np.tan(0.5 * fovy)
    K = np.array([
        [focal, 0., width * 0.5],
        [0., focal, height * 0.5],
        [0., 0., 1.]
    ])
    focal_unit = focal / height
    # w2c
    w2c = get_tripod_camera_w2c(tilt, pan, location, roll, axis_offset)

    # distortion coefficents
    dist_coeffs_mode = 1
    if (distort_params is None) or (len(distort_params) == 0):
        distort_coeffs = camera_params[3:]
    else:
        assert len(distort_params) > 0 and len(distort_params) <= 5
        if dist_coeffs_mode == 0:
            # direct distortion coeffs
            distort_coeffs = distort_params.reshape(-1)
        else:
            # polynomial modeling of distortion and focal/fovy
            distort_coeffs = np.array(
                [np.polyval(p, focal_unit) for p in distort_params]
            )

    return K, w2c, distort_coeffs


class SiftFrameBatch:
    """Fixed pixel indices for an offline fit; rays depend on the current cameras."""

    def __init__(self, sources, destinations, pixels, targets):
        self.targets = targets
        self.frame_groups = []
        for frame in np.unique(sources):
            source_rows = np.flatnonzero(sources == frame)
            destination_rows = np.flatnonzero(destinations == frame)
            unique_pixels, inverse = np.unique(pixels[source_rows], axis=0, return_inverse=True)
            # With a repeated single location keep a multi-point matrix multiply,
            # as in the unbatched edge, rather than switching to a matrix-vector kernel.
            if len(unique_pixels) == 1:
                unique_pixels = pixels[source_rows]
                inverse = np.arange(len(source_rows))
            self.frame_groups.append((frame, source_rows, destination_rows, unique_pixels, inverse.ravel()))

    def residual(self, camera_at):
        world_points = np.empty((len(self.targets), 3), dtype=np.float64)
        for frame, source_rows, _, unique_pixels, inverse in self.frame_groups:
            rays, _ = unproject(unique_pixels, *camera_at(frame), grounding=False)
            world_points[source_rows] = rays[inverse]
        residual = np.empty((len(self.targets), 2), dtype=np.float64)
        for frame, _, destination_rows, _, _ in self.frame_groups:
            projected = project(world_points[destination_rows], *camera_at(frame))
            residual[destination_rows] = projected - self.targets[destination_rows]
        return residual.ravel()


def prepare_sift_batch(matches):
    """Index both transfer directions once, preserving original order and precision.

    A heterogeneous or single-point edge uses the existing per-edge residual.
    Promoting mixed input precision would change OpenCV undistortion results.
    """
    if not matches:
        return None
    source_frames, destination_frames, pixels, targets = [], [], [], []
    dtype = None
    for (i, j), (p, q) in matches.items():
        for source, destination, observed, target in ((i, j, p, q), (j, i, q, p)):
            if (not isinstance(observed, np.ndarray) or observed.ndim != 2
                    or observed.shape[1] != 2 or len(observed) < 2
                    or np.shape(target) != observed.shape
                    or observed.dtype not in (np.float32, np.float64)
                    or (dtype is not None and observed.dtype != dtype)
                    or not np.isfinite(observed).all()):
                return None
            dtype = observed.dtype
            source_frames.append(np.full(len(observed), source, dtype=np.intp))
            destination_frames.append(np.full(len(observed), destination, dtype=np.intp))
            pixels.append(observed)
            targets.append(target)
    return SiftFrameBatch(np.concatenate(source_frames), np.concatenate(destination_frames),
                          np.concatenate(pixels), np.concatenate(targets))


def loss_func_offline(
    params,
    gb_matching_dict,
    loc_matching_dict,
    resolution,
    camera_params_init,
    tripod_params_init,
    distort_params_init,
    update_camera_params=True,
    update_tripod_params=True,
    update_distort_params=True,
    enable_circle_point_correction=False,
    local_points_total_weights=0.5,  #先不用
    global_points_total_weights=1.0,
    paired_lines_lst=None,
    line_points_total_weights=1.0,
    circle_residual='ground',
    lower_residual='ground',
    tripod_prior=None,
    straight_residual='ground',
    sift_batch=None,
    global_curve_geometry=None,
):
    assert len(params) > 0
    assert update_camera_params or update_tripod_params or update_distort_params

    n_cameras = len(camera_params_init)

    # unpack
    index = 0

    # - (n_cameras, *)
    camera_params_lst = camera_params_init 
    if update_camera_params:
        n_camera_params     = camera_params_init.size
        camera_params_lst   = params[index : index + n_camera_params]
        index               += n_camera_params
        camera_params_lst   = camera_params_lst.reshape(camera_params_init.shape)

    # - (n_tripod_params)
    tripod_params = tripod_params_init
    if update_tripod_params:
        n_tripod_params     = tripod_params_init.size
        tripod_params       = params[index : index + n_tripod_params]
        index               += n_tripod_params

    # - (n_distort_coeffs, *)
    distort_params = distort_params_init 
    if update_distort_params:
        assert distort_params_init is not None
        n_distort_params    = distort_params_init.size
        distort_params      = params[index : index + n_distort_params]
        index               += n_distort_params
        distort_params      = distort_params.reshape(distort_params_init.shape)

    # A frame has one camera for this residual evaluation. Global points, SIFT
    # edges and markings reuse it; a new invocation creates a fresh cache for
    # the optimizer's next parameter state.
    parsed_cameras = [None] * n_cameras

    def camera_at(frame_index):
        camera = parsed_cameras[frame_index]
        if camera is None:
            camera = parse_params(resolution, camera_params_lst[frame_index], tripod_params, distort_params)
            parsed_cameras[frame_index] = camera
        return camera

    # Global residuals
    loss_global = []
    if gb_matching_dict is not None:
        gb_pts3d_list, gb_pts2d_list, kpidx_list = gb_matching_dict['pts3d'], gb_matching_dict['pts2d'], gb_matching_dict['kpidx']
        assert len(gb_pts3d_list) == len(gb_pts2d_list)
        observation_weights = gb_matching_dict.get("observation_weights")
        if observation_weights is not None and len(observation_weights) != len(gb_pts3d_list):
            raise ValueError("Expected one global observation weight array per frame")
        for i, (pts3d, pts2d, kpidx, camera_params) in enumerate(zip(
                gb_pts3d_list, gb_pts2d_list, kpidx_list, camera_params_lst)):
            if pts3d.shape[0] == 0: continue

            # camera parameters
            K, w2c, dist_coeffs = camera_at(i)

            # loss
            if enable_circle_point_correction:
                pts3d = update_pts3d_for_curve_points(pts3d, pts2d, kpidx, K, w2c, dist_coeffs)
            pts2d_proj = project(pts3d, K, w2c, dist_coeffs)
            loss = pts2d_proj - pts2d
            if global_curve_geometry is not None:
                apply_curve_keypoint_normals(loss, kpidx, pts2d, global_curve_geometry, K, w2c, dist_coeffs)
            loss = loss * loss_weights[kpidx].reshape(-1, 1)
            if observation_weights is not None:
                weights = np.asarray(observation_weights[i])
                if weights.shape != (len(pts2d),):
                    raise ValueError(f"Global observation weights do not match point count in frame {i}")
                loss *= weights[:, None]
            if "image_normals" in gb_matching_dict:
                directions = gb_matching_dict["image_normals"][i]
                selected = np.any(directions != 0., axis=1)
                loss[selected, 0] = np.sum(loss[selected] * directions[selected], axis=1)
                loss[selected, 1] = 0.
            loss_global.append(loss.flatten())

    # Local residuls
    loss_local = []
    if sift_batch is not None:
        loss_local.append(sift_batch.residual(camera_at))
    elif loc_matching_dict is not None:
        for k, v in loc_matching_dict.items():
            idx1, idx2 = k
            pts1, pts2 = v

            # camera parameters
            K1, w2c1, dist_coeffs1 = camera_at(idx1)
            K2, w2c2, dist_coeffs2 = camera_at(idx2)

            # loss 1->2
            pts3d1, _ = unproject(pts1, K1, w2c1, dist_coeffs1, grounding=False)
            pts2d_proj_1to2 = project(pts3d1, K2, w2c2, dist_coeffs2)
            loss = (pts2d_proj_1to2 - pts2).flatten()
            loss_local.append(loss)

            # loss 2->1
            # 反向匹配的源观测来自第 2 帧，使用该帧的畸变系数去畸变。
            pts3d2, _ = unproject(pts2, K2, w2c2, dist_coeffs2, grounding=False)
            pts2d_proj_2to1 = project(pts3d2, K1, w2c1, dist_coeffs1)
            loss = (pts2d_proj_2to1 - pts1).flatten()
            loss_local.append(loss)

    # Line residuls
    loss_line = []
    if paired_lines_lst is not None:
        assert len(paired_lines_lst) == n_cameras
        for frame_index, (paired_line_dict, camera_params) in enumerate(zip(paired_lines_lst, camera_params_lst)):

            # camera parameters
            K, w2c, dist_coeffs = camera_at(frame_index)

            # each paired line
            for line_name, line_data in paired_line_dict.items():
                # if line_name == 'Middle line':
                #     continue
                if line_name in PENALTY_ARC_LABELS:
                    arc_points, arc = line_data['2d_pts'], line_data['3d_circle']
                    if arc_points is not None and len(arc_points) and arc is not None:
                        offset = penalty_arc_pixel_residual(arc_points, arc, K, w2c, dist_coeffs,
                                                            interval=line_data.get('arc_angle_interval'))
                        loss_line.append(offset.ravel() * PENALTY_ARC_RESIDUAL_SCALE * (line_points_total_weights / 0.25))
                elif 'circle' in line_name:

                    circle_pts2d, circle_3d = line_data['2d_pts'], line_data['3d_circle']
                    if (circle_pts2d is not None) and (len(circle_pts2d) > 0) and (circle_3d is not None):
                        if line_name == 'Middle circle' and circle_residual == 'image_normal':
                            distance = normal_pixel_distance(circle_pts2d, circle_3d, K, w2c, dist_coeffs)
                            # The default line weight .25 gives a unit pixel residual.
                            loss_line.append(distance * (line_points_total_weights / 0.25))
                        else:
                            pts3d, _ = unproject(circle_pts2d, K, w2c, dist_coeffs, grounding=True)
                            distance = np.linalg.norm(circle_3d[0] - pts3d, axis=1) - circle_3d[1]
                            loss_line.append(distance * 16.0 * line_points_total_weights)
                else:
                    line_pts2d, line_3d = line_data['2d_pts'], line_data['3d_line']

                    if (line_pts2d is not None) and (len(line_pts2d) > 0) and (line_3d is not None):
                        if straight_residual == 'first_order_normal':
                            from .solver.straight_line_residual import signed_pixel_normal
                            distance = signed_pixel_normal(line_pts2d, line_3d, K, w2c, dist_coeffs)
                            weights = np.asarray(line_data['straight_weights'])
                            if weights.shape != (len(distance),):
                                raise ValueError('One fixed weight is required per straight-line sample.')
                            loss_line.append(distance * weights * (line_points_total_weights / 0.25))
                            continue
                        if straight_residual != 'ground':
                            raise ValueError(f'Unknown straight residual {straight_residual}')
                        if line_name in LOWER_MARKINGS and lower_residual != 'ground':
                            if lower_residual not in LOWER_MODES:
                                raise ValueError(f"Unknown lower-line residual: {lower_residual}")
                            distance = lower_normal_distance(line_pts2d, line_3d, K, w2c, dist_coeffs)
                            if lower_residual == 'weighted_normal':
                                distance *= paint_weights(line_data)
                            loss_line.append(distance * (line_points_total_weights / 0.25))
                            continue
                        pts3d, _ = unproject(line_pts2d, K, w2c, dist_coeffs, grounding=True)
                        distance = batch_point_line_distance_3d(line_3d[0], line_3d[1], pts3d).flatten() * 8.0 * line_points_total_weights
                        loss_line.append(distance)
                        continue

    # Regularization
    loss_reg = []
    if update_tripod_params:
        # loss = tripod_params[0:1] ** 2 * 1000.
        loss = np.asarray([max(abs(tripod_params[3]) - 1.0, 0)]) * 10.  # roll角度不能大于1度
        loss_reg.append(loss)
        if len(tripod_params) >= 5:
            loss = np.asarray([max(abs(tripod_params[4]) - 0.2, 0)]) * 100.0
            loss_reg.append(loss)
        if tripod_prior is not None:
            loss_reg.append(tripod_prior_residual(tripod_params, tripod_prior))
        # tripod x 约束: 【已屏蔽】x 应接近 0(相机基座位于球场横轴中线附近), 如需启用取消注释
        # loss = np.asarray([abs(tripod_params[0])]) * 500.0
        # loss_reg.append(loss)

    # Total
    total_loss = loss_global + loss_local + loss_line + loss_reg
    total_loss = np.concatenate(total_loss)

    if len(total_loss) == 0:
        raise ValueError("[ESTIMATE] no valid loss to use")

    return total_loss


def loss_func_online(
    params,
    gb_matching_dict,
    loc_matching_dict,
    resolution,
    camera_params_init,
    tripod_params_init,
    distort_params_init,
    update_camera_params=True,
    update_tripod_params=False,
    update_distort_params=False,
    enable_circle_point_correction=False,
    local_points_total_weights=0.5,
    global_points_total_weights=1.0
):
    assert len(params) > 0
    assert update_camera_params or update_tripod_params or update_distort_params

    n_cameras = len(camera_params_init)
    assert n_cameras == 1

    # unpack
    index = 0

    # - (n_cameras, *)
    camera_params_lst = camera_params_init 
    if update_camera_params:
        n_camera_params     = camera_params_init.size
        camera_params_lst   = params[index : index + n_camera_params]
        index               += n_camera_params
        camera_params_lst   = camera_params_lst.reshape(camera_params_init.shape)

    # - (n_tripod_params)
    tripod_params = tripod_params_init
    if update_tripod_params:
        n_tripod_params     = tripod_params_init.size
        tripod_params       = params[index : index + n_tripod_params]
        index               += n_tripod_params

    # - (n_distort_coeffs, *)
    distort_params = distort_params_init 
    if update_distort_params:
        assert distort_params_init is not None
        n_distort_params    = distort_params_init.size
        distort_params      = params[index : index + n_distort_params]
        index               += n_distort_params
        distort_params      = distort_params.reshape(distort_params_init.shape)

    # camera parameters
    camera_params = camera_params_lst[0]
    K, w2c, dist_coeffs = parse_params(resolution, camera_params, tripod_params, distort_params)

    # Global residuals
    loss_global = []
    if gb_matching_dict is not None:
        pts3d, pts2d, kpidx = gb_matching_dict['pts3d'], gb_matching_dict['pts2d'], gb_matching_dict['kpidx']

        if pts3d.shape[0] != 0:
            # loss
            if enable_circle_point_correction:
                pts3d = update_pts3d_for_curve_points(pts3d, pts2d, kpidx, K, w2c, dist_coeffs)
            pts2d_proj = project(pts3d, K, w2c, dist_coeffs)
            loss = ((pts2d_proj - pts2d) * loss_weights[kpidx].reshape(-1, 1)).flatten() * global_points_total_weights
            loss_global.append(loss)

    # Local residuls
    loss_local = []
    if loc_matching_dict is not None:
        loc_pts3d_lst, loc_pts2d_lst = loc_matching_dict['pts3d'], loc_matching_dict['pts2d']
        weights = np.ones(len(loc_pts3d_lst)) if 'weights' not in loc_matching_dict else loc_matching_dict['weights']
        # loss
        for i in range(len(loc_pts3d_lst)):
            pts3d, pts2d, weight = loc_pts3d_lst[i], loc_pts2d_lst[i], weights[i]
        # for pts3d, pts2d in zip(loc_pts3d_lst, loc_pts2d_lst):
            if pts3d.shape[0] == 0: continue

            pts2d_proj = project(pts3d, K, w2c, dist_coeffs)
            loss = (pts2d_proj - pts2d).flatten() * weight * local_points_total_weights
            loss_local.append(loss)

    # Regularization
    loss_reg = []
    # if update_tripod_params:
    #     # loss = tripod_params[0:1] ** 2 * 1000.
    #     loss = np.asarray([max(abs(tripod_params[0]) - 10, 0)]) * 4.
    #     loss_reg.append(loss)

    # Total
    total_loss = loss_global + loss_local + loss_reg
    total_loss = np.concatenate(total_loss)

    if len(total_loss) == 0:
        raise ValueError("[ESTIMATE] no valid loss to use")

    return total_loss


def loss_func_linefit(
        params,
        gb_matching_dict,
        loc_matching_dict,
        paired_lines_lst,
        resolution,
        camera_params_init,
        tripod_params_init,
        distort_params_init,
        update_camera_params=True,
        update_tripod_params=True,
        update_distort_params=True,
        enable_circle_point_correction=False,
        local_points_total_weights=0.5,  # 先不用
        global_points_total_weights=1.0
):
    assert len(params) > 0
    assert update_camera_params or update_tripod_params or update_distort_params

    n_cameras = len(camera_params_init)

    # unpack
    index = 0

    # - (n_cameras, *)
    camera_params_lst = camera_params_init
    if update_camera_params:
        n_camera_params = camera_params_init.size
        camera_params_lst = params[index: index + n_camera_params]
        index += n_camera_params
        camera_params_lst = camera_params_lst.reshape(camera_params_init.shape)

    # - (n_tripod_params)
    tripod_params = tripod_params_init
    if update_tripod_params:
        n_tripod_params = tripod_params_init.size
        tripod_params = params[index: index + n_tripod_params]
        index += n_tripod_params

    # - (n_distort_coeffs, *)
    distort_params = distort_params_init
    if update_distort_params:
        assert distort_params_init is not None
        n_distort_params = distort_params_init.size
        distort_params = params[index: index + n_distort_params]
        index += n_distort_params
        distort_params = distort_params.reshape(distort_params_init.shape)

    # Global residuals
    loss_global = []
    if gb_matching_dict is not None:
        gb_pts3d_list, gb_pts2d_list, kpidx_list = gb_matching_dict['pts3d'], gb_matching_dict['pts2d'], \
        gb_matching_dict['kpidx']
        assert len(gb_pts3d_list) == len(gb_pts2d_list)

        for pts3d, pts2d, kpidx, camera_params in zip(gb_pts3d_list, gb_pts2d_list, kpidx_list, camera_params_lst):
            if pts3d.shape[0] == 0: continue

            # camera parameters
            K, w2c, dist_coeffs = parse_params(resolution, camera_params, tripod_params, distort_params)

            # loss
            if enable_circle_point_correction:
                pts3d = update_pts3d_for_curve_points(pts3d, pts2d, kpidx, K, w2c, dist_coeffs)
            pts2d_proj = project(pts3d, K, w2c, dist_coeffs)
            loss = ((pts2d_proj - pts2d) * loss_weights[kpidx].reshape(-1, 1)).flatten()
            loss_global.append(loss)

    # Local residuls
    loss_local = []
    if loc_matching_dict is not None:
        for k, v in loc_matching_dict.items():
            idx1, idx2 = k
            pts1, pts2 = v

            # camera parameters
            K1, w2c1, dist_coeffs1 = parse_params(resolution, camera_params_lst[idx1], tripod_params, distort_params)
            K2, w2c2, dist_coeffs2 = parse_params(resolution, camera_params_lst[idx2], tripod_params, distort_params)

            # loss 1->2
            pts3d1, _ = unproject(pts1, K1, w2c1, dist_coeffs1, grounding=False)
            pts2d_proj_1to2 = project(pts3d1, K2, w2c2, dist_coeffs2)
            loss = (pts2d_proj_1to2 - pts2).flatten()
            loss_local.append(loss)

            # loss 2->1
            # 反向匹配的源观测来自第 2 帧，使用该帧的畸变系数去畸变。
            pts3d2, _ = unproject(pts2, K2, w2c2, dist_coeffs2, grounding=False)
            pts2d_proj_2to1 = project(pts3d2, K1, w2c1, dist_coeffs1)
            loss = (pts2d_proj_2to1 - pts1).flatten()
            loss_local.append(loss)

    # Line residuls
    loss_line = []
    if paired_lines_lst is not None:
        assert len(paired_lines_lst) == n_cameras
        for paired_line_dict, camera_params in zip(paired_lines_lst, camera_params_lst):

            # camera parameters
            K, w2c, dist_coeffs = parse_params(resolution, camera_params, tripod_params, distort_params)

            # each paired line
            for line_name, line_data in paired_line_dict.items():
                # if line_name == 'Middle line':
                #     continue
                if line_name in PENALTY_ARC_LABELS:
                    arc_points, arc = line_data['2d_pts'], line_data['3d_circle']
                    if arc_points is not None and len(arc_points) and arc is not None:
                        offset = penalty_arc_pixel_residual(arc_points, arc, K, w2c, dist_coeffs,
                                                            interval=line_data.get('arc_angle_interval'))
                        loss_line.append(offset.ravel() * PENALTY_ARC_RESIDUAL_SCALE)
                elif 'circle' in line_name:

                    circle_pts2d, circle_3d = line_data['2d_pts'], line_data['3d_circle']
                    pass
                    if (circle_pts2d is not None) and (circle_3d is not None):
                        pts3d, _ = unproject(circle_pts2d, K, w2c, dist_coeffs, grounding=True)
                        # pts3d, _ = unproject(circle_pts2d, K, w2c, [0.], grounding=True)
                        distance = np.linalg.norm(circle_3d[0] - pts3d, axis=1) - circle_3d[1]
                        loss_line.append(distance * 16.0)
                else:
                    line_pts2d, line_3d = line_data['2d_pts'], line_data['3d_line']

                    if (line_pts2d is not None) and (line_3d is not None):
                        pts3d, _ = unproject(line_pts2d, K, w2c, dist_coeffs, grounding=True)
                        distance = batch_point_line_distance_3d(line_3d[0], line_3d[1], pts3d).flatten() * 8.0
                        loss_line.append(distance)
                        continue

    # Regularization
    loss_reg = []
    if update_tripod_params:
        # loss = tripod_params[0:1] ** 2 * 1000.
        loss = np.asarray([max(abs(tripod_params[3]) - 1.0, 0)]) * 10.  # roll角度不能大于1度
        loss_reg.append(loss)

    # Total
    total_loss = loss_global + loss_local + loss_reg + loss_line
    total_loss = np.concatenate(total_loss)

    if len(total_loss) == 0:
        raise ValueError("[ESTIMATE] no valid loss to use")

    return total_loss


def estimate(
    gb_matching_dict, 
    loc_matching_dict, 
    resolution,
    camera_params_init,
    tripod_params_init,
    distort_params_init,
    update_camera_params=True, 
    update_tripod_params=True,
    update_distort_params=True,
    enable_circle_point_correction=False,
    max_nfev=None,
    verbose=0,
    online=True,
    local_points_total_weights=0.5,
    global_points_total_weights=1.0,
    paired_lines_lst=None,
    line_points_total_weights=1.0,
    circle_residual='ground',
    lower_residual='ground',
    tripod_prior=None,
):
    if tripod_prior is not None and (online or not update_tripod_params):
        raise ValueError("A tripod prior requires an offline fit with a free shared tripod")
    if circle_residual not in ('ground', 'image_normal'):
        raise ValueError(f"Unknown circle residual: {circle_residual}")
    if online and circle_residual != 'ground':
        raise ValueError("image_normal applies to offline joint estimation")
    if lower_residual not in LOWER_MODES or (online and lower_residual != 'ground'):
        raise ValueError(f"Unsupported lower-line residual for this estimator: {lower_residual}")
    if not (update_camera_params or update_tripod_params or update_distort_params):
        raise ValueError('[Estimate] input camera params has none')
    if online:
        if len(camera_params_init) != 1:
            raise ValueError('[Estimate] online estimate input num not equal to 1')

    # initialize parameters
    params_init_lst = [] + \
        ([camera_params_init.reshape(-1)] if update_camera_params else []) + \
        ([tripod_params_init.reshape(-1)] if update_tripod_params else []) + \
        ([distort_params_init.reshape(-1)] if update_distort_params else [])

    params_init = np.concatenate(params_init_lst)

    # optimiation
    loss_args = (
        gb_matching_dict,
        loc_matching_dict,
        resolution,
        camera_params_init,
        tripod_params_init,
        distort_params_init,
        update_camera_params,
        update_tripod_params,
        update_distort_params,
        enable_circle_point_correction,
        local_points_total_weights,
        global_points_total_weights,
    )
    if not online:
        loss_args = loss_args + (paired_lines_lst, line_points_total_weights, circle_residual, lower_residual)
        if tripod_prior is not None:
            loss_args += (tripod_prior,)
    objective = loss_func_online if online else functools.partial(
        loss_func_offline, sift_batch=prepare_sift_batch(loc_matching_dict))
    result = least_squares(
        objective,
        params_init,
        args=loss_args,
        method='lm', # trf, lm
        max_nfev=max_nfev,
        verbose=verbose,
    )

    params_opt = result.x

    # update
    index = 0

    final_camera_params = camera_params_init
    if update_camera_params:
        n_camera_params     = camera_params_init.size
        final_camera_params = params_opt[index : index + n_camera_params]
        index               += n_camera_params
        final_camera_params = final_camera_params.reshape(camera_params_init.shape)

    final_tripod_params = tripod_params_init
    if update_tripod_params:
        n_tripod_params     = tripod_params_init.size
        final_tripod_params = params_opt[index : index + n_tripod_params]
        index += n_tripod_params

    final_distort_params = distort_params_init
    if update_distort_params:
        assert distort_params_init is not None
        n_distort_params    = distort_params_init.size
        final_distort_params= params_opt[index : index + n_distort_params]
        index               += n_distort_params
        final_distort_params= final_distort_params.reshape(distort_params_init.shape)

    # parse
    K_lst, w2c_lst, dist_coeffs_lst = [], [], []
    for cam_params in final_camera_params:
        K, w2c, dist_coeffs = parse_params(resolution, cam_params, final_tripod_params, final_distort_params)
        K_lst.append(K)
        w2c_lst.append(w2c)
        dist_coeffs_lst.append(dist_coeffs)

    return K_lst, w2c_lst, dist_coeffs_lst, final_camera_params, final_tripod_params, final_distort_params


def estimate_bound(
    gb_matching_dict,
    loc_matching_dict,
    paired_lines_lst,
    resolution,
    camera_params_init,
    tripod_params_init,
    distort_params_init,
    update_camera_params=True,
    update_tripod_params=True,
    update_distort_params=True,
    enable_circle_point_correction=False,
    max_nfev=None,
    verbose=0,
    online=True,
    local_points_total_weights=0.5,
    global_points_total_weights=1.0,
    distort_params_bound=None,
):
    if not (update_camera_params or update_tripod_params or update_distort_params):
        raise ValueError('[Estimate] input camera params has none')
    if online:
        if len(camera_params_init) != 1:
            raise ValueError('[Estimate] online estimate input num not equal to 1')

    # initialize parameters
    params_init_lst = [] + \
        ([camera_params_init.reshape(-1)] if update_camera_params else []) + \
        ([tripod_params_init.reshape(-1)] if update_tripod_params else []) + \
        ([distort_params_init.reshape(-1)] if update_distort_params else [])

    params_init = np.concatenate(params_init_lst)

    params_bounds_lower = []
    params_bounds_upper = []

    if update_camera_params:
        n_camera_params = camera_params_init.reshape(-1).shape[0]
        params_bounds_lower += [-np.inf] * n_camera_params
        params_bounds_upper += [np.inf] * n_camera_params

    if update_tripod_params:
        n_tripod_params = tripod_params_init.reshape(-1).shape[0]
        params_bounds_lower += [-np.inf] * n_tripod_params
        params_bounds_upper += [np.inf] * n_tripod_params
        # params_bounds_lower[-3] = -1e-1
        # params_bounds_upper[-3] = 1e-1

    if update_distort_params:
        n_distort_params = distort_params_init.reshape(-1).shape[0]
        if distort_params_bound is not None:
            params_bounds_lower += distort_params_bound[0]
            params_bounds_upper += distort_params_bound[1]
        else:
            params_bounds_lower += [-np.inf] * n_distort_params
            params_bounds_upper += [np.inf] * n_distort_params


    # optimiation
    result = least_squares(
        loss_func_online if online else loss_func_linefit,
        params_init,
        args=(
            gb_matching_dict,
            loc_matching_dict,
            paired_lines_lst,
            resolution,
            camera_params_init,
            tripod_params_init,
            distort_params_init,
            update_camera_params,
            update_tripod_params,
            update_distort_params,
            enable_circle_point_correction,
            local_points_total_weights,
            global_points_total_weights
        ),
        method='trf', # trf, lm
        max_nfev=max_nfev,
        verbose=verbose,
        bounds=(params_bounds_lower, params_bounds_upper),

    )

    params_opt = result.x

    # update
    index = 0

    final_camera_params = camera_params_init
    if update_camera_params:
        n_camera_params     = camera_params_init.size
        final_camera_params = params_opt[index : index + n_camera_params]
        index               += n_camera_params
        final_camera_params = final_camera_params.reshape(camera_params_init.shape)

    final_tripod_params = tripod_params_init
    if update_tripod_params:
        n_tripod_params     = tripod_params_init.size
        final_tripod_params = params_opt[index : index + n_tripod_params]
        index += n_tripod_params

    final_distort_params = distort_params_init
    if update_distort_params:
        assert distort_params_init is not None
        n_distort_params    = distort_params_init.size
        final_distort_params= params_opt[index : index + n_distort_params]
        index               += n_distort_params
        final_distort_params= final_distort_params.reshape(distort_params_init.shape)

    # parse
    K_lst, w2c_lst, dist_coeffs_lst = [], [], []
    for cam_params in final_camera_params:
        K, w2c, dist_coeffs = parse_params(resolution, cam_params, final_tripod_params, final_distort_params)
        K_lst.append(K)
        w2c_lst.append(w2c)
        dist_coeffs_lst.append(dist_coeffs)

    return K_lst, w2c_lst, dist_coeffs_lst, final_camera_params, final_tripod_params, final_distort_params, result


def gen_valid_field_region(K, w2c, corner_3d, frame_shape, H=None):
    h, w, _ = frame_shape
    if H is None:
        if K is None or w2c is None:
            return None
        corner_2d = project(corner_3d, K, w2c)
    else:
        corner_2d = cv2.perspectiveTransform(corner_3d[..., 0:2].reshape((-1, 1, 2)), H)
        corner_2d = np.squeeze(corner_2d)

    field_poly = shapely.Polygon(corner_2d.tolist())
    if not field_poly.exterior.is_ccw:
        img_mask = np.ones((frame_shape[0], frame_shape[1]), np.uint8)
        cv2.fillPoly(img_mask, [corner_2d.astype(int)], (0, 0, 0))
    else:
        img_mask = np.zeros((frame_shape[0], frame_shape[1]), np.uint8)
        cv2.fillPoly(img_mask, [corner_2d.astype(int)], (1, 1, 1))

    return img_mask

def draw_keypoints(image, keypoints, color=(255,0,0), radius=5, thickness=-1):
    for kp in keypoints:
        cv2.circle(image, center=(int(kp[0]), int(kp[1])), radius=radius, color=color, thickness=thickness)
    return image

def draw_field(frame, K, w2c, dist_coeffs, field_lines, color=(255, 0, 0), thickness=3, draw_ellipse=True):
    # (N,2,3)
    field_lines = np.array(field_lines)
    # (N*2,3)
    field_lines = field_lines.reshape(-1,3)
    # (N*2,2)
    uvs         = project(field_lines, K, w2c, dist_coeffs)
    # (N,2,2)
    uvs         = uvs.reshape(-1,2,2)

    uvs_int = np.round(uvs).astype(np.int32)
    frame = cv2.polylines(frame, uvs_int, isClosed=False, color=color, thickness=thickness)

    if not draw_ellipse:
        return frame

    r = 9.15
    pts1, pts2, pts3 = [], [], []
    base_pos = np.array([11-105/2, 68/2-68/2, 0., 0.])
    for ang in np.linspace(37, 143, 50):
        ang = np.deg2rad(ang)
        pos = base_pos + np.array([r*np.sin(ang), r*np.cos(ang), 0., 1.])
        ipos = K @ w2c[:3] @ pos
        ipos /= ipos[-1]
        pts1.append([ipos[0], ipos[1]])

    base_pos = np.array([94-105/2, 68/2-68/2, 0., 0.])
    for ang in np.linspace(217, 323, 200):
        ang = np.deg2rad(ang)
        pos = base_pos + np.array([r*np.sin(ang), r*np.cos(ang), 0., 1.])
        ipos = K @ w2c[:3] @ pos
        ipos /= ipos[-1]
        pts2.append([ipos[0], ipos[1]])

    base_pos = np.array([0, 0, 0., 0.])
    for ang in np.linspace(0, 360, 500):
        ang = np.deg2rad(ang)
        pos = base_pos + np.array([r*np.sin(ang), r*np.cos(ang), 0., 1.])
        ipos = K @ w2c[:3] @ pos
        ipos /= ipos[-1]
        pts3.append([ipos[0], ipos[1]])

    XEllipse1 = np.array(pts1, np.int32)
    XEllipse2 = np.array(pts2, np.int32)
    XEllipse3 = np.array(pts3, np.int32)
    frame = cv2.polylines(frame, [XEllipse1], False, color, thickness)
    frame = cv2.polylines(frame, [XEllipse2], False, color, thickness)
    frame = cv2.polylines(frame, [XEllipse3], False, color, thickness)

    return frame


def save_keyframes(file_path, K_list, w2c_list, dist_coeffs_list, camera_params, tripod_params):
    np.save(file_path, {'K': K_list, 'w2c': w2c_list, 'dist_coeffs': dist_coeffs_list, 'tri': tripod_params, 'cam': camera_params})
    return True


def load_keyframes(file_path):
    if not os.path.exists(file_path):
        return None
    save_datas=np.load(file_path, allow_pickle=True).item()
    K_list, w2c_list, dist_coeffs_list = save_datas['K'], save_datas['w2c'], save_datas['dist_coeffs']
    tripod_params = save_datas['tri']
    camera_params = save_datas['cam']
    return [K_list, w2c_list, dist_coeffs_list, camera_params, tripod_params]


def get_pan_tilt_roll_from_w2c(w2c, degrees=True):
    c2w = np.linalg.inv(w2c)
    euler = R.from_matrix(w2c[...,:3,:3]).as_euler('ZYX', degrees=degrees)
    return euler


def load_json_to_kp_dict_and_line_dict(json_file):
    if not os.path.exists(json_file):
        raise f"No json file:{json_file}"
    with open(json_file, 'r', encoding='utf-8') as file:
        data = json.load(file)
    if 'kb_dict' in data.keys():
        kp_dict = {int(k): v for k, v in data['kb_dict'].items() if k.isdigit()}
    else:
        kp_dict = {int(k): v for k, v in data['kp_dict'].items() if k.isdigit()}
    if 'line_dict' in data.keys():
        lines_dict = {int(k): v for k, v in data['line_dict'].items() if k.isdigit()}
    else:
        lines_dict = {int(k): v for k, v in data['lines_dict'].items() if k.isdigit()}
    return kp_dict, lines_dict


def filter_keypoints_via_camera_parameters(gb_pts3d_lst, gb_pts2d_lst, K_lst, w2c_lst, dist_coeffs_lst=None, thresh=5.):

    gb_pts3d_lst_filtered, gb_pts2d_lst_filtered = [], []
    for i, (gb_pts3d, gb_pts2d) in enumerate(zip(gb_pts3d_lst, gb_pts2d_lst)):

        K, w2c = K_lst[i], w2c_lst[i]
        dist_coeffs = dist_coeffs_lst[i] if dist_coeffs_lst is not None else None

        gb_pts2d_proj = project(gb_pts3d, K, w2c, dist_coeffs)

        mask = np.linalg.norm(gb_pts2d_proj - gb_pts2d, axis=-1) < thresh
        gb_pts3d_lst_filtered.append(gb_pts3d[mask])
        gb_pts2d_lst_filtered.append(gb_pts2d[mask])

    return gb_pts3d_lst_filtered, gb_pts2d_lst_filtered


class GridProgressViewer:
    def __init__(self, x=52, y=4, z=4):
        self.x = x
        self.y = y
        self.z = z
        self.grid = np.full((x, y, z), '·')
        self.filled_count = 0
        self.total_slots = x * y * z

    def display_compact(self, current_item=None):
        """紧凑显示，只显示关键信息"""
        # 构建紧凑显示内容
        progress = f"{self.filled_count}/{self.total_slots} ({self.filled_count / self.total_slots * 100:.1f}%)"
        current_display = current_item[:30] if current_item else "---"

        # 显示每层的填充情况
        layer_status = []
        for layer in range(self.z):
            filled = np.sum(self.grid[:, :, layer] == 'X')
            layer_status.append(f"{filled}/80")

        output = f"filling: {current_display:<20} | progress: {progress} | z_distribution: {' '.join(layer_status)}"
        logger.info(output)

    def show_final_grid(self):
        """横向平铺显示4个层"""
        # 每个层的宽度
        layer_width = 15  # 4个格子 + 边距

        # 打印表头 - 4个层的标题横向排列
        headers = [f"{layer + 1}".center(layer_width) for layer in range(self.z)]
        print("     " + " ".join(headers))

        # 打印列号（每个层都有自己的列号）
        col_numbers = ["   " + " ".join(str(i) for i in range(self.y)) for _ in range(self.z)]
        print("     " + " ".join(col_numbers))

        print("    " + "-" * (layer_width * self.z))

        # 打印每一行（20行）
        for row in range(self.x):
            line_parts = []
            for layer in range(self.z):
                # 获取当前层当前行的数据
                row_data = [str(self.grid[row, col, layer]) for col in range(self.y)]
                row_display = f"{row:2} " + " ".join(row_data)
                line_parts.append(row_display.ljust(layer_width))

            print("    " + " ".join(line_parts))

        # 打印统计信息
        print("\n" + "-" * 80)
        layer_stats = []
        for layer in range(self.z):
            filled = np.sum(self.grid[:, :, layer] == 'X')
            layer_stats.append(f"{layer + 1}: {filled}/80")

        self.display_compact()

    def fill_grid_with_progress(self, frame_idx, i, j, k):
        if self.grid[i, j, k] == '·':
            self.grid[i, j, k] = 'X'
            self.filled_count += 1

        self.display_compact(f'idx={frame_idx:06d} p-t-f={i}-{j}-{k}')


class WarmupFrames:
    def __init__(self, n_pan=50, n_tilt=2, n_fovy=2, pan_range=(-40, 40), tilt_range=(70, 78), fovy_range=(6, 12), save_dir=None, verbose=True):
        self.n_pan = n_pan
        self.n_tilt = n_tilt
        self.n_fovy = n_fovy
        self.pan_range = pan_range
        self.tilt_range = tilt_range
        self.fovy_range = fovy_range
        self.verbose = verbose

        n = 1
        if n_pan > 0:
            n *= (n_pan + 2)
        if n_tilt > 0:
            n *= (n_tilt + 2)
        if n_fovy > 0:
            n *= (n_fovy + 2)

        self.frame_dict = [None for _ in range(n)]

        self.filled_grid_count = 0
        self.total_grid_count = n

        self.viewer = GridProgressViewer(n_pan + 2, n_tilt + 2, n_fovy + 2)

        self.save_dir = save_dir if save_dir is not None else 'warmup_frames_dir'
        os.makedirs(self.save_dir, exist_ok=True)

        self.load_data()

    def load_data(self):
        warmup_frames_file_list = os.listdir(self.save_dir)
        for i in tqdm(range(len(warmup_frames_file_list))):
            warmup_frames_file = warmup_frames_file_list[i]
            if warmup_frames_file.endswith('.npy'):
                warmup_frames_data = np.load(os.path.join(self.save_dir, warmup_frames_file), allow_pickle=True).item()
                # Re-compute index from actual pan/tilt/fovy values using current grid parameters,
                # instead of using the filename index which may be from a previous run with different grid dimensions
                pan_deg = warmup_frames_data.get('pan_deg')
                tilt_deg = warmup_frames_data.get('tilt_deg')
                fovy_deg = warmup_frames_data.get('fovy_deg')
                if pan_deg is None or tilt_deg is None or fovy_deg is None:
                    print(f"Skipping warmup frame {warmup_frames_file}: missing pan_deg/tilt_deg/fovy_deg")
                    continue
                index, pan_index, tilt_index, fovy_index = self.get_index(pan_deg, tilt_deg, fovy_deg)
                # Ensure slot_indices is present (may be missing from older saved data)
                if 'slot_indices' not in warmup_frames_data:
                    warmup_frames_data['slot_indices'] = (pan_index, tilt_index, fovy_index)
                if self.frame_dict[index] is not None:
                    print(f"Skipping warmup frame {warmup_frames_file}: grid position ({pan_index},{tilt_index},{fovy_index}) already filled")
                    continue
                self.frame_dict[index] = warmup_frames_data
                self.viewer.fill_grid_with_progress(index, pan_index, tilt_index, fovy_index)
                self.filled_grid_count += 1
        self.viewer.show_final_grid()
        print(f'reload online warm up data, num = {self.filled_grid_count}')

    def add(self, K, w2c, dist_coeffs, pts3d, pts2d, kpidx, frame_idx, height, loc_feats, bboxes, raw_tripod_params, frame, verbose=True):
        assert K[0, 0] == K[1, 1]
        focal = K[0, 0]
        fovy = np.arctan(height * 0.5 / focal)
        fovy_deg = np.rad2deg(fovy)

        c2w = np.linalg.inv(w2c)
        lookat = c2w[:3, 2]

        pan = np.arctan2(lookat[1], lookat[0])
        pan_deg = np.rad2deg(pan) + 90
        tilt = np.arccos(lookat[2])
        tilt_deg = np.rad2deg(tilt)

        index, pan_idx, tilt_idx, fovy_idx = self.get_index(pan_deg, tilt_deg, fovy_deg)

        update = False
        to_replace_index = None
        slot_indices = (pan_idx, tilt_idx, fovy_idx)
        frame_data = {'index': frame_idx,
                      'pts3d': pts3d,
                      'pts2d': pts2d,
                      'kpidx': kpidx,
                      'loc_feats': loc_feats,
                      'K': K,
                      'w2c': w2c,
                      'dist_coeffs': dist_coeffs,
                      'bboxes': bboxes,
                      'pan_deg': pan_deg,
                      'tilt_deg': tilt_deg,
                      'fovy_deg': fovy_deg,
                      'height': height,
                      'slot_indices': slot_indices,
                      'raw_tripod_params': raw_tripod_params}
        if self.frame_dict[index] is None:
            self.frame_dict[index] = frame_data
            self.filled_grid_count += 1
            update = True
        else:
            if self.frame_dict[index]['pts3d'].shape[0] < pts3d.shape[0]:
                to_replace_index = self.frame_dict[index]['index']
                self.frame_dict[index] = frame_data
                update = True
        if update:

            if self.verbose:
                # print("\n" + "=" * 80)
                # print()
                self.viewer.fill_grid_with_progress(frame_idx, pan_idx, tilt_idx, fovy_idx)
                if verbose:
                    self.viewer.show_final_grid()
                # print("\n" + "=" * 80)
                # print()

            np.save(os.path.join(self.save_dir, f"{index:05d}.npy"), self.frame_dict[index])
            if frame is not None:
                os.makedirs('tmp/warmup_frames', exist_ok=True)
                frame = cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2))
                cv2.imwrite(f'tmp/warmup_frames/{frame_idx:05d}.jpg', frame)
        return update, to_replace_index, slot_indices

    def get_index_inv(self, index):
        tf_ = ((self.n_tilt + 2) * (self.n_fovy + 2))
        f_ = (self.n_fovy + 2)
        pan_index = index // tf_

        tilt_idx = (index - pan_index * tf_) // f_

        fovy_idx = (index - pan_index * tf_ - tilt_idx * f_)

        return pan_index, tilt_idx, fovy_idx

    def get_index(self, pan_deg, tilt_deg, fovy_deg):
        # pan
        pan_idx = self._get_index(pan_deg, self.pan_range, self.n_pan)
        # tilt
        tilt_idx = self._get_index(tilt_deg, self.tilt_range, self.n_tilt)
        # fovy
        fovy_idx = self._get_index(fovy_deg, self.fovy_range, self.n_fovy)

        idx = pan_idx * (self.n_tilt + 2) * (self.n_fovy + 2) + tilt_idx * (self.n_fovy + 2) + fovy_idx

        return idx, pan_idx, tilt_idx, fovy_idx

    def _get_index(self, v, vrange, n):
        if v <= vrange[0]:
            idx = 0
        elif v > vrange[1]:
            idx = n + 1
        else:
            idx = np.ceil((v - vrange[0]) / (vrange[1] - vrange[0]) * n)

        idx = int(idx)
        return idx

    def get_frames_dict(self):
        self.viewer.show_final_grid()
        return [f for f in self.frame_dict if f is not None]

    def get_distribution(self):
        return self.filled_grid_count / self.total_grid_count

    def get_observed_values(self, mask=None):
        pan_vals = []
        tilt_vals = []
        fovy_vals = []
        if mask is None:
            for f in self.frame_dict:
                if f is not None:
                    pan_vals.append(f['pan_deg'])
                    tilt_vals.append(f['tilt_deg'])
                    fovy_vals.append(f['fovy_deg'])
        else:
            frame_dict = [f for f in self.frame_dict if f is not None]
            for i in range(len(frame_dict)):
                f = frame_dict[i]
                if f is not None:
                    pan_vals.append(f['pan_deg'])
                    tilt_vals.append(f['tilt_deg'])
                    fovy_vals.append(f['fovy_deg'])
        return np.array(pan_vals), np.array(tilt_vals), np.array(fovy_vals)
    
    def clear_saved_warmup_frames_images(self):
        warmup_frames_dir_path = 'tmp/warmup_frames'
        if os.path.exists(warmup_frames_dir_path):
            shutil.rmtree(warmup_frames_dir_path)

    @show_time
    def save_view_warmup_frames(self, warmup_frames_dir_path, warmup_frames_dir_view_path):
        if os.path.exists(warmup_frames_dir_view_path):
            return
        os.makedirs(warmup_frames_dir_view_path, exist_ok=True)
        warmup_frames_images_dir = 'tmp/warmup_frames'
        warmup_frames_dir_list = sorted(os.listdir(warmup_frames_dir_path))

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(os.path.join(warmup_frames_dir_view_path, f'{warmup_frames_dir_view_path}.mp4'), fourcc, 25, (960, 540))

        for f in warmup_frames_dir_list:
            f_path = os.path.join(warmup_frames_dir_path, f)
            data = np.load(f_path, allow_pickle=True).item()

            index = data['index']
            pts3d = data['pts3d']
            pts2d = data['pts2d']
            # pidx = data['pidx']
            keypoints = data['loc_feats']['keypoints']
            bboxes = data['bboxes']
            K = data['K']
            w2c = data['w2c']
            dist_coeffs = data['dist_coeffs']
            raw_tripod_params = data['raw_tripod_params']

            frame = cv2.imread(os.path.join(warmup_frames_images_dir, f'{index:05d}.jpg'))
            if frame is not None:
                frame = cv2.resize(frame, (frame.shape[1] * 2, frame.shape[0] * 2))
            else:
                frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

            frame = draw_field(frame, K, w2c, dist_coeffs, line_world_coords_3D_interpolated, color=(255, 0, 0), thickness=3, draw_ellipse=False)

            for kp in keypoints.cpu()[0]:
                frame = cv2.circle(frame, (int(kp[0]), int(kp[1])), 1, (0, 255, 0), 1)

            for bbox in bboxes:
                frame = cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), (0, 0, 0), 1)

            # frame = draw_field(frame, K, w2c, dist_coeffs, line_world_coords_3D, color=(0, 255, 0), thickness=3)

            gb_pts2d_reproj = project(pts3d, K, w2c, dist_coeffs)

            for i in range(len(pts2d)):
                pt = pts2d[i]
                frame = cv2.circle(frame, (int(pt[0]), int(pt[1])), 8, (255, 0, 0), 3)
                # pid = pidx[index]
                pt_proj = gb_pts2d_reproj[i]
                frame = cv2.circle(frame, (int(pt_proj[0]), int(pt_proj[1])), 5, (0, 0, 255), -1)
                frame = cv2.line(frame, (int(pt[0]), int(pt[1])), (int(pt_proj[0]), int(pt_proj[1])), (0, 0, 255), 2)

            y0, dy = 30, 30
            cv2.putText(frame, f'raw_tripod_params={raw_tripod_params}', (10, y0 + dy * 0), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, f'w2c=', (10, y0 + dy * 1), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, f'{w2c[0]}', (10, y0 + dy * 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, f'{w2c[1]}', (10, y0 + dy * 3), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, f'{w2c[2]}', (10, y0 + dy * 4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

            cv2.imwrite(os.path.join(warmup_frames_dir_view_path, f'{index:05d}.png'), frame)

            img_resized = cv2.resize(frame, (960, 540))
            video_writer.write(img_resized)
        video_writer.release()
        logger.info(f"[Init Key Frame Online] Save online init stage result to {warmup_frames_dir_view_path}")
        


def extract_cudasift(frame, num_octaves=3, detection_threshold=0.006667, edge_threshold=8, detect_num=2048):
    import cudasift

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = frame.shape[:2]
    sd = cudasift.PySiftData(detect_num * 2)  # 因为后接筛选，指定的数量最好大于目标数量
 
    cudasift.ExtractKeypoints(frame,
                              sd,
                              numOctaves=num_octaves,
                              initBlur=0.0,
                              thresh=detection_threshold,
                              lowestScale=0,
                              upScale=False)
    if len(sd) == 0:
        sd.__deallocate__()
        return None
 
 
    local_feat = sd.to_lightglue_match_sorted(w, h, edge_threshold)
    sd.__deallocate__()
    return local_feat

# @show_time
def create_distortion_grid(
        H: int,
        W: int,
        K: torch.Tensor,
        dist_coeffs: torch.Tensor,
        device: torch.device = None,
        align_corners: bool = False,
        inverse: bool = False  # False: 去畸变, True: 添加畸变
) -> torch.Tensor:
    """
    生成畸变网格

    Args:
        inverse: False - 去畸变（畸变图像→无畸变）, True - 添加畸变（无畸变→畸变）
    """
    if device is None:
        device = K.device

    xs = torch.linspace(0, W - 1, W, device=device, dtype=torch.float32)
    ys = torch.linspace(0, H - 1, H, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
    pixels = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x_norm = (pixels[:, 0] - cx) / fx
    y_norm = (pixels[:, 1] - cy) / fy

    if len(dist_coeffs) >= 5:
        k1, k2, p1, p2, k3 = dist_coeffs[:5].tolist()
    elif len(dist_coeffs) >= 2:
        k1, k2 = dist_coeffs[:2].tolist()
        p1, p2, k3 = 0.0, 0.0, 0.0
    elif len(dist_coeffs) == 1:
        k1 = dist_coeffs[0]
        k2, p1, p2, k3 = 0.0, 0.0, 0.0, 0.0
    else:
        raise ValueError("dist_coeffs must have at least 1 element [k1]")

    if not inverse:
        # === 去畸变（原来逻辑）===
        # 输出位置是畸变图像中的点，需要找到对应的畸变位置
        r2 = x_norm * x_norm + y_norm * y_norm
        r4 = r2 * r2
        r6 = r4 * r2

        radial_factor = 1 + k1 * r2 + k2 * r4 + k3 * r6
        x_distorted = x_norm * radial_factor
        y_distorted = y_norm * radial_factor

        if p1 != 0 or p2 != 0:
            x_distorted += 2 * p1 * x_norm * y_norm + p2 * (r2 + 2 * x_norm * x_norm)
            y_distorted += p1 * (r2 + 2 * y_norm * y_norm) + 2 * p2 * x_norm * y_norm

        x_src = fx * x_distorted + cx
        y_src = fy * y_distorted + cy

    else:
        # === 添加畸变（反向，迭代求解）===
        # 输出位置是畸变后的点，需要找到对应的无畸变位置
        x = x_norm.clone()
        y = y_norm.clone()

        # 迭代求解逆向畸变
        for _ in range(10):
            r2 = x * x + y * y
            r4 = r2 * r2
            r6 = r4 * r2

            radial = 1 + k1 * r2 + k2 * r4 + k3 * r6

            if p1 != 0 or p2 != 0:
                tx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
                ty = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
                x = (x_norm - tx) / radial
                y = (y_norm - ty) / radial
            else:
                x = x_norm / radial
                y = y_norm / radial

        x_src = fx * x + cx
        y_src = fy * y + cy

    x_grid = 2.0 * x_src / (W - 1) - 1.0
    y_grid = 2.0 * y_src / (H - 1) - 1.0

    grid = torch.stack([x_grid, y_grid], dim=-1)
    grid = grid.reshape(H, W, 2)
    grid = grid.unsqueeze(0)

    return grid


def apply_distortion(
        image: torch.Tensor,
        K: torch.Tensor,
        dist_coeffs: torch.Tensor,
        output_size: tuple = None,
        align_corners: bool = False,
        grid: torch.Tensor = None
) -> torch.Tensor:
    """应用畸变（与原来相同）

    Args:
        grid: 可选，预先生成的畸变网格 (1, H, W, 2)。传入时跳过 create_distortion_grid
    """
    N, C, H, W = image.shape
    if output_size is None:
        out_H, out_W = H, W
    else:
        out_H, out_W = output_size

    if grid is None:
        grid = create_distortion_grid(
            out_H, out_W, K, dist_coeffs,
            device=image.device, align_corners=align_corners, inverse=True
        )
    grid = grid.expand(N, -1, -1, -1)

    distorted = F.grid_sample(
        image, grid,
        mode='bilinear',
        padding_mode='zeros',
        align_corners=align_corners
    )

    return distorted


def create_grid_src_points(out_H, out_W, device):
    xs = torch.linspace(0, out_W - 1, out_W, device=device, dtype=torch.float32)
    ys = torch.linspace(0, out_H - 1, out_H, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')

    # 转为齐次坐标 (out_H, out_W, 3)
    ones = torch.ones_like(grid_x)
    src_points = torch.stack([grid_x, grid_y, ones], dim=-1).to(torch.float32)  # (out_H, out_W, 3)
    return src_points

def create_ad_warp_grid(image: torch.Tensor, inv_matrix: torch.Tensor, size: tuple) -> torch.Tensor:
    if image.dim() == 3:
        image = image.permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)
    elif image.dim() == 4:
        pass  # 已经是 (1, C, H, W)
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")

    N, C, H, W = image.shape
    out_W, out_H = size

    src_points = create_grid_src_points(out_H, out_W, image.device)

    # 应用透视变换
    # 需要求解: dst_points = inv_matrix @ src_points.T
    # 但这里我们反向映射: 从目标坐标到源坐标
    inv_matrix = torch.as_tensor(inv_matrix, device=image.device).to(torch.float32)
    # (3, 3) @ (out_H*out_W, 3).T -> (3, out_H*out_W)
    src_homo = inv_matrix @ src_points.reshape(-1, 3).T
    src_homo = src_homo.T  # (out_H*out_W, 3)

    src_homo = src_homo.to(torch.float32)

    # 归一化
    src_x = src_homo[:, 0] / (src_homo[:, 2] + 1e-8)
    src_y = src_homo[:, 1] / (src_homo[:, 2] + 1e-8)

    # 归一化到 [-1, 1] 用于 grid_sample
    src_x = 2.0 * src_x / (W - 1) - 1.0
    src_y = 2.0 * src_y / (H - 1) - 1.0

    grid = torch.stack([src_x, src_y], dim=-1)  # (out_H*out_W, 2)
    grid = grid.reshape(out_H, out_W, 2)  # (out_H, out_W, 2)
    grid = grid.unsqueeze(0).expand(N, -1, -1, -1)  # (1, out_H, out_W, 2)

    return grid


def warp_perspective_torch(image: torch.Tensor, inv_matrix: torch.Tensor, size: tuple, grid: torch.Tensor=None) -> torch.Tensor:
    """
    使用PyTorch实现透视变换
    Args:
        image: (H, W, C) 或 (1, C, H, W)
        inv_matrix: 3x3 变换矩阵  fp64
        size: (out_W, out_H)
    Returns:
        warped: (1, C, out_H, out_W)
    """
    if image.dim() == 3:
        image = image.permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)
    elif image.dim() == 4:
        pass  # 已经是 (1, C, H, W)
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")

    if grid is None:
        grid = create_ad_warp_grid(image, inv_matrix, size)

    # 应用grid_sample
    warped = F.grid_sample(image, grid, mode='bilinear', padding_mode='zeros', align_corners=False)

    return warped
