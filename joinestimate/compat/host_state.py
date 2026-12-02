"""Shared memory and camera state for the legacy VirtualAds host."""
import functools
import pickle
import re
import time
from ctypes import c_bool
from multiprocessing import shared_memory

import numpy as np
import torch
import torch.multiprocessing as mp
from loguru import logger
from torch.multiprocessing import Lock, Manager, Value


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
