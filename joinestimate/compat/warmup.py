"""Legacy keyframe collection and disk replay for older VirtualAds hosts."""
import os
import shutil

import cv2
import numpy as np
from loguru import logger
from tqdm import tqdm

from ..geometry.projection import project
from ..utils import draw_field, line_world_coords_3D_interpolated
from .host_state import show_time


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
