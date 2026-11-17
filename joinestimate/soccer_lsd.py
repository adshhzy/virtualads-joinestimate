import os
import numpy as np
import cv2
from tqdm import tqdm
import math
from collections import defaultdict

from scipy.spatial import KDTree

from numpy.polynomial import Polynomial

import shapely.geometry
import shapely.affinity

from .detection.center_circle_sampling import visible_circle_samples
from .detection.lower_line_sampling import LOWER_LINES, TOUCHLINE, measured_lower_line
from .geometry.pitch_result import NOMINAL_CIRCLES, arc_angles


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


class RotatedRect:
    def __init__(self, center, size, angle):
        self.cx = center[0]
        self.cy = center[1]
        self.w = size[0]
        self.h = size[1]
        self.angle = angle
        self.shapely_rect = self.build()

    def build(self):
        w = self.w
        h = self.h
        c = shapely.geometry.box(-w/2.0, -h/2.0, w/2.0, h/2.0)
        rc = shapely.affinity.rotate(c, self.angle)
        return shapely.affinity.translate(rc, self.cx, self.cy)

    def intersection(self, other):
        return self.shapely_rect.intersection(other.shapely_rect)


class SoccerLSD:
    """
    足球场线检测
    """
    def __init__(
        self,
        line_extend=60,
        field_hsv_range=[[35, 40, 40], [77, 255, 255]],
        n_pts_per_pix=200/1280,   #200/1280
        max_line_bend_ratio=0.08,      # 非circle线的相对弯曲约束: 拟合曲线 sagitta/线长 超过阈值视为拟合失败排除
        line_sample_density=0.005,     # 按画面内线长均匀采样: 采样点数 = 线长(px) * density
        line_min_points=5,             # 每条线的最少采样点数(保底, 防止透视下短/被遮挡的线点数过少)
        line_sample_points_max=12,     # 每条线采样点数上限(防止过长线点数过多)
        max_line_reproj_dev=9.0,       # 线可信度: 检测点到3D线粗投影的中位垂直偏差(px)上限
        min_line_coverage=0.35,        # 线可信度: 检测点沿投影线方向的有效跨度覆盖率下限(0~1), 遮挡/破损线会低于此
        lower_sampling="coherent",
    ):
        if lower_sampling not in ("coherent", "legacy"):
            raise ValueError("lower_sampling must be coherent or legacy")
        self.lower_sampling = lower_sampling
        # line_names = {
        #     'Side line top',
        #     # 'Side line left',
        #     'Side line bottom',
        #     # 'Side line right',
        #     'Middle line',
        #     'Big rect. left top',
        #     'Big rect. left main',
        #     'Big rect. left bottom',
        #     'Small rect. left top',
        #     'Small rect. left main',
        #     'Small rect. left bottom',
        #     'Big rect. right top',
        #     'Big rect. right main',
        #     'Big rect. right bottom',
        #     'Small rect. right top',
        #     'Small rect. right main',
        #     'Small rect. right bottom',
        # }
        self.step = 32
        self.middle_circle_step = 12
        self.line_extend = line_extend
        self.line_segment_detector = cv2.createLineSegmentDetector(
            refine=cv2.LSD_REFINE_STD, # cv2.LSD_REFINE_ADV, cv2.LSD_REFINE_NONE
            sigma_scale=0.6,
            scale=1.,
        )

        self.lines_dict_3d, self.circle_dict_3d = self._get_soccer_field_lines()
        for label in ("Circle left", "Circle right"):
            center, radius = NOMINAL_CIRCLES[label]
            self.circle_dict_3d[label] = (np.array(center), radius)
        self.line_names, self.effective_line_name_prefix = self.get_line_name()

        # Soccer Field Segmentation
        self.field_lower_hsv = np.array(field_hsv_range[0])
        self.field_upper_hsv = np.array(field_hsv_range[1])

        self.n_pts_per_pix = n_pts_per_pix
        self.sample_num_per_line = 100  # 每条线采样点数
        self.ransac_residual_threshold = 4
        self.poly_deg = 4
        self.frame_border = 2
        self.max_line_bend_ratio = max_line_bend_ratio
        self.line_sample_density = line_sample_density
        self.line_min_points = line_min_points
        self.line_sample_points_max = line_sample_points_max
        self.max_line_reproj_dev = max_line_reproj_dev
        self.min_line_coverage = min_line_coverage

    def get_step_div(self, lname):
        if 'Big' in lname:
            step_div = 4.
        elif 'Small' in lname:
            step_div = 8.
        elif 'Side line left' in lname or 'Side line right' in lname or 'Middle line' in lname:
            step_div = 2.
        else:
            step_div = 1.
        return step_div

    def get_line_name(self):
        line_names = []
        # for i in range(self.step):
        #     line_names.append(f'Side line bottom {i}')
        # for i in range(self.step):
        #     line_names.append(f'Side line top {i}')
        # # line_names.append('Middle line')
        #
        # for i in range(int(self.step / 8)):
        #     line_names.append(f'Big rect. right main {i}')
        #
        # for i in range(int(self.step / 8)):
        #     line_names.append(f'Small rect. right main {i}')
        #
        # for i in range(int(self.step / 4)):
        #     line_names.append(f'Side line right {i}')
        #
        # for i in range(int(self.step / 4)):
        #     line_names.append(f'Side line right {i}')
        # effective_linename_prefix = []
        effective_linename_prefix = [
                                     # 'Side ads top',
                                     'Side line bottom',
                                     'Side line left', 'Side line right', 'Middle line',
                                     # 'Big rect. right main', 'Big rect. right top', 'Big rect. right bottom',
                                     'Big rect. right main', 'Big rect. right bottom',
                                     'Small rect. right main',
                                     # 'Big rect. left main', 'Big rect. left top', 'Big rect. left bottom',
                                     'Big rect. left main',  'Big rect. left bottom',
                                     'Small rect. left main',
                                     ]
        effective_linename_step_div = []
        for lname in effective_linename_prefix:
            effective_linename_step_div.append(self.get_step_div(lname))

        for step_div, line_name in zip(effective_linename_step_div, effective_linename_prefix):
            for i in range(int(self.step / step_div)):
                line_names.append(f'{line_name} {i}')

        for i in range(int(self.middle_circle_step)):
            if i < self.middle_circle_step / 2:
                line_names.append(f'Middle circle upper {i}')
            else:
                line_names.append(f'Middle circle lower {i}')

        # effective_linename_prefix.append('Middle circle upper')
        # effective_linename_prefix.append('Middle circle lower')

        for i in range(int(self.middle_circle_step)):
            if i < self.middle_circle_step / 2:
                line_names.append(f'Middle circle right {i}')
            else:
                line_names.append(f'Middle circle left {i}')

        # effective_linename_prefix.append('Middle circle right')
        # effective_linename_prefix.append('Middle circle left')

        effective_linename_prefix.append('Middle circle')


        return line_names, effective_linename_prefix

    def _get_soccer_field_lines(self):
        
        line_dict = {
            'Side line top':            [[0., 0., 0.], [105., 0., 0.]],          # !!! +6 -6
            'Side line left':           [[0., 0., 0.], [0., 68., 0.]],
            'Side line bottom':         [[0., 68., 0.], [105., 68., 0.]],
            'Side line right':          [[105., 68., 0.], [105., 0., 0.]],
            'Middle line':              [[52.5, 68., 0.], [52.5, 0., 0.]],
            'Big rect. left top':       [[0., 13.84, 0.], [16.5, 13.84, 0.]],
            'Big rect. left main':      [[16.5, 13.84, 0.], [16.5, 54.16, 0.]],
            'Big rect. left bottom':    [[0., 54.16, 0.], [16.5, 54.16, 0.]],
            'Small rect. left top':     [[0., 24.84, 0.], [5.5, 24.84, 0.]],
            'Small rect. left main':    [[5.5, 24.84, 0.], [5.5, 43.16, 0.]],
            'Small rect. left bottom':  [[0., 43.16, 0.], [5.5, 43.16, 0.]],
            'Big rect. right top':      [[88.5, 13.84, 0.], [105., 13.84, 0.]],
            'Big rect. right main':     [[88.5, 13.84, 0.], [88.5, 54.16, 0.]],
            'Big rect. right bottom':   [[88.5, 54.16, 0.], [105, 54.16, 0.]],
            'Small rect. right top':    [[99.5, 24.84, 0.], [105., 24.84, 0.]],
            'Small rect. right main':   [[99.5, 24.84, 0.], [99.5, 43.16, 0.]],
            'Small rect. right bottom': [[99.5, 43.16, 0.], [105., 43.16, 0.]],

            'Middle circle upper': [[9.15 + 52.5, 34., 0], [-9.15 + 52.5, 34., 0]],
            'Middle circle lower': [[-9.15 + 52.5, 34., 0], [9.15 + 52.5, 34., 0]],

            'Middle circle left': [[52.5, 9.15 + 34., 0], [52.5, -9.15 + 34., 0]],
            'Middle circle right': [[52.5, -9.15 + 34., 0], [52.5, 9.15 + 34., 0]],

            'Middle circle': [[9.15 + 52.5, 34., 0], [-9.15 + 52.5, 34., 0]],

            'Side ads top': [[0., 0.-6.8, -1.2], [105., 0.-6.8, -1.2]],
        }

        circle_dict = {
            'Middle circle': [[52.5, 34, 0], 9.15],
        }

        step = self.step
        st = 6.
        sidebt_len = 105. - st * 2
        for i in range(step):
            line_dict[f'Side line bottom {i}'] = [[st + sidebt_len / step * i, 68., 0.], [st + sidebt_len / step * (i+1), 68., 0.]]
            line_dict[f'Side line top {i}'] = [[st + sidebt_len / step * i, 0., 0.], [st + sidebt_len / step * (i + 1), 0., 0.]]
            # line_dict[f'Side ads top {i}'] = [[st + sidebt_len / step * i, -6.8, 0.],
            #                                    [st + sidebt_len / step * (i + 1), -6.8, 0.]]

        # step = int(self.step / 8)
        # st = line_dict['Big rect. right main'][0][1]
        # line_len = line_dict['Big rect. right main'][1][1] - line_dict['Big rect. right main'][0][1]
        # x = line_dict['Big rect. right main'][0][0]
        # for i in range(step):
        #     line_dict[f'Big rect. right main {i}'] = [[x, st + line_len / step * i, 0.], [x, st + line_len / step * (i+1), 0.]]
        #
        # step = int(self.step / 8)
        # st = line_dict['Small rect. right main'][0][1]
        # line_len = line_dict['Small rect. right main'][1][1] - line_dict['Small rect. right main'][0][1]
        # x = line_dict['Small rect. right main'][0][0]
        # for i in range(step):
        #     line_dict[f'Small rect. right main {i}'] = [[x, st + line_len / step * i, 0.], [x, st + line_len / step * (i+1), 0.]]


        for line_name_vertical in ['Middle line', 'Side line left', 'Side line right', 'Big rect. right main', 'Small rect. right main', 'Big rect. left main', 'Small rect. left main',]:
            # line_name_vertical = 'Side line right'
            step_div = self.get_step_div(line_name_vertical)
            step = int(self.step / step_div)
            st = line_dict[line_name_vertical][0][1]
            line_len = line_dict[line_name_vertical][1][1] - line_dict[line_name_vertical][0][1]
            x = line_dict[line_name_vertical][0][0]
            z = line_dict[line_name_vertical][0][2]
            for i in range(step):
                line_dict[f'{line_name_vertical} {i}'] = [[x, st + line_len / step * i, z], [x, st + line_len / step * (i+1), z]]

        for line_name_horizon in ['Big rect. right top', 'Big rect. right bottom', 'Big rect. left top', 'Big rect. left bottom',
                                  'Side ads top']:
            # line_name_horizon = 'Big rect. right top'
            step_div = self.get_step_div(line_name_horizon)
            step = int(self.step / step_div)
            st = line_dict[line_name_horizon][0][0]
            line_len = line_dict[line_name_horizon][1][0] - line_dict[line_name_horizon][0][0]
            y = line_dict[line_name_horizon][0][1]
            z = line_dict[line_name_horizon][0][2]
            for i in range(step):
                line_dict[f'{line_name_horizon} {i}'] = [[st + line_len / step * i, y, z], [st + line_len / step * (i+1), y, z]]

        # step = int(self.step / 4)
        # line_name_horizon = 'Big rect. right bottom'
        # st = line_dict[line_name_horizon][0][0]
        # line_len = line_dict[line_name_horizon][1][0] - line_dict[line_name_horizon][0][0]
        # y = line_dict[line_name_horizon][0][1]
        # for i in range(step):
        #     line_dict[f'{line_name_horizon} {i}'] = [[st + line_len / step * i, y, 0.], [st + line_len / step * (i+1), y, 0.]]

        step = self.middle_circle_step
        radius = 9.15
        center_x, center_y = 52.5, 34.0
        step_angle = 2. * np.pi / step
        st_angle = -np.pi / 16
        for i in range(step):
            end_points = [[center_x + math.cos(step_angle * i + st_angle) * radius, center_y + math.sin(step_angle * i + st_angle) * radius, 0.],
                        [center_x + math.cos(step_angle * i + step_angle + st_angle) * radius, center_y + math.sin(step_angle * i + step_angle + st_angle) * radius, 0.]]
            if i < step / 2:
                line_dict[f'Middle circle upper {i}'] = end_points
            else:
                line_dict[f'Middle circle lower {i}'] = end_points

        for i in range(step):
            end_points = [[center_x + math.sin(step_angle * i + st_angle) * radius, center_y + math.cos(step_angle * i +st_angle) * radius, 0.],
                        [center_x + math.sin(step_angle * i + step_angle + st_angle) * radius, center_y + math.cos(step_angle * i + step_angle + st_angle) * radius, 0.]]
            if i < step / 2:
                line_dict[f'Middle circle right {i}'] = end_points
            else:
                line_dict[f'Middle circle left {i}'] = end_points



        for line_name, line_coords_3D in line_dict.items():
            line_dict[line_name] = np.array([[x - 52.5, y - 34, z] for x, y, z in line_coords_3D])

        for circle_name, circle_info in circle_dict.items():
            circle_dict[circle_name] = (np.array(circle_info[0]) - [52.5, 34, 0], circle_info[1])

        return line_dict, circle_dict

    @classmethod
    def line_clipping(cls, line2d, resolution):
        """ Liang-Barsky Line Clipping Algorithm """
        x1, y1 = line2d[0]
        x2, y2 = line2d[1]

        dx = x2 - x1
        dy = y2 - y1

        height, width = resolution
        p = [-dx, dx, -dy, dy]
        q = [x1 - 0, (width - 1) - x1, y1 - 0, (height - 1) - y1]

        u1 = 0.0
        u2 = 1.0

        for i in range(4):
            if p[i] == 0:
                if q[i] < 0:
                    return None
            else:
                u = q[i] / p[i]
                if p[i] < 0:
                    if u > u1:
                        u1 = u
                else:
                    if u < u2:
                        u2 = u
            if u1 > u2:
                return None

        nx1 = x1 + u1 * dx
        ny1 = y1 + u1 * dy
        nx2 = x1 + u2 * dx
        ny2 = y1 + u2 * dy
        return np.array([[nx1, ny1], [nx2, ny2]])

    @classmethod
    def get_rotated_rect(cls, line2d, extend):
        x1, y1 = line2d[0]
        x2, y2 = line2d[1]

        dx = x2 - x1
        dy = y2 - y1

        length = np.sqrt(dx**2 + dy**2)
        nx = - dy / length * extend / 2
        ny = dx / length * extend / 2

        p1 = (x1 + nx, y1 + ny)
        p2 = (x2 + nx, y2 + ny)
        p3 = (x2 - nx, y2 - ny)
        p4 = (x1 - nx, y1 - ny)

        pts = np.array([p1, p2, p3, p4], dtype=np.float32).reshape(-1, 1, 2)
        rect = cv2.minAreaRect(pts)
        return rect

    @classmethod
    def crop_rotated_rect(cls, image, rect):
        center, size, angle = rect
        width, height = size
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1)
        patch_size = (int(width), int(height))
        if min(patch_size) <= 0:
            # Preserve OpenCV's original handling of invalid rectangle sizes.
            rotated_image = cv2.warpAffine(image, rotation_matrix, image.shape[1::-1],
                                           borderMode=cv2.BORDER_REFLECT)
            cropped_image = cv2.getRectSubPix(rotated_image, patch_size, center)
            return cropped_image, rotation_matrix, center, size

        # Keep both interpolations and their original global coordinates.
        # A translated local warp changes rounding. A shorter row can also
        # change SIMD tail rounding, so retain complete blocks and a guard
        # block, or the full original width for unaligned small images.
        origin = (np.asarray(center, dtype=np.float32)
                  - np.asarray([(patch_size[0]-1)*.5, (patch_size[1]-1)*.5], dtype=np.float32))
        first = np.floor(origin).astype(np.int64)
        image_size = np.asarray(image.shape[1::-1])
        # One bilinear neighbour plus a guard pixel; clipping restores the
        # original full-image border for partly/fully out-of-frame patches.
        end = np.clip(first + patch_size + np.array([2, 2]), 1, image_size)
        if image_size[0] % 128 == 0:
            end[0] = min(image_size[0], ((int(end[0])+127)//128+1)*128)
        else:
            end[0] = image_size[0]
        rotated_patch = cv2.warpAffine(image, rotation_matrix, tuple(map(int, end)),
                                       borderMode=cv2.BORDER_REFLECT)
        cropped_image = cv2.getRectSubPix(rotated_patch, patch_size, center)
        return cropped_image, rotation_matrix, center, size

    @classmethod
    def cluster_line_segments(cls, segments, dist_thresh=2.):
        # segments: shape [N,4]
        segment_info    = []
        all_endpoints   = []
        endpoint2seg    = defaultdict(list)

        for idx, seg in enumerate(segments):
            start, end = seg[0:2], seg[2:4]

            segment_info.append({
                'id': idx,
                'start': start,
                'end': end,
                'used': False
            })

            all_endpoints.append(start)
            all_endpoints.append(end)

            endpoint2seg[tuple(start)].append(idx)
            endpoint2seg[tuple(end)].append(idx)

        kd_tree = KDTree(all_endpoints)

        line_lst = []

        for seg_info in segment_info:
            if seg_info['used']: continue

            current_line = [
                np.concatenate([seg_info['start'].copy(), seg_info['end'].copy()], axis=0)
            ]
            seg_info['used'] = True
            current_end = seg_info['end'].copy()

            while True:
                found = False

                distances, indices = kd_tree.query(current_end, k=10, distance_upper_bound=dist_thresh)

                for dist, idx in zip(distances, indices):
                    if np.isinf(dist) or idx >= len(all_endpoints): continue
                    
                    neighbor_pt = all_endpoints[idx]
                    
                    for seg_id in endpoint2seg.get(tuple(neighbor_pt), []):
                        seg = segment_info[seg_id]
                        if seg['used']: continue
                        
                        if np.linalg.norm(seg['start'] - neighbor_pt) < 1e-6:
                            if np.linalg.norm(current_end - seg['start']) <= dist_thresh:
                                current_line.append(
                                    np.concatenate([seg['start'].copy(), seg['end'].copy()], axis=0)
                                )
                                seg['used'] = True
                                current_end = seg['end'].copy()
                                found = True
                                break
                        
                        elif np.linalg.norm(seg['end'] - neighbor_pt) < 1e-6:
                            if np.linalg.norm(current_end - seg['end']) <= dist_thresh:
                                current_line.append(
                                    np.concatenate([seg['start'].copy(), seg['end'].copy()], axis=0)
                                )
                                seg['used'] = True
                                current_end = seg['start'].copy()
                                found = True
                                break
                    
                    if found:
                        break
                
                if not found:
                    break

            line_lst.append(np.stack(current_line, axis=0))

        # for seg_info in segment_info:
        #     seg_info['used'] = False

        # for seg_info in segment_info:
        #     if seg_info['used']: continue

        #     current_line = [
        #         np.concatenate([seg_info['start'].copy(), seg_info['end'].copy()], axis=0)
        #     ]
        #     seg_info['used'] = True
        #     current_end = seg_info['start'].copy()

        #     while True:
        #         found = False

        #         distances, indices = kd_tree.query(current_end, k=10, distance_upper_bound=dist_thresh)

        #         for dist, idx in zip(distances, indices):
        #             if np.isinf(dist) or idx >= len(all_endpoints): continue
                    
        #             neighbor_pt = all_endpoints[idx]
                    
        #             for seg_id in endpoint2seg.get(tuple(neighbor_pt), []):
        #                 seg = segment_info[seg_id]
        #                 if seg['used']: continue
                        
        #                 if np.linalg.norm(seg['start'] - neighbor_pt) < 1e-6:
        #                     if np.linalg.norm(current_end - seg['start']) <= dist_thresh:
        #                         current_line.append(
        #                             np.concatenate([seg['start'].copy(), seg['end'].copy()], axis=0)
        #                         )
        #                         seg['used'] = True
        #                         current_end = seg['end'].copy()
        #                         found = True
        #                         break
                        
        #                 elif np.linalg.norm(seg['end'] - neighbor_pt) < 1e-6:
        #                     if np.linalg.norm(current_end - seg['end']) <= dist_thresh:
        #                         current_line.append(
        #                             np.concatenate([seg['start'].copy(), seg['end'].copy()], axis=0)
        #                         )
        #                         seg['used'] = True
        #                         current_end = seg['start'].copy()
        #                         found = True
        #                         break
                    
        #             if found:
        #                 break
                
        #         if not found:
        #             break

        #     line_lst.append(np.stack(current_line, axis=0))

        return line_lst

    @classmethod
    def compute_line_distance(cls, lines):
        # (N,4)
        dist = np.sum([np.linalg.norm(l[:2] - l[2:]) for l in lines])
        return dist

    @classmethod
    def inverse_transform(cls, lines2d, rotation_matrix, center, size):
        pts2d = lines2d.reshape(-1, 2)
        transformed_pts2d = pts2d + np.array(center) - np.array(size) * 0.5
        transformed_pts2d = cv2.transform(
            transformed_pts2d[None, ...],
            cv2.invertAffineTransform(rotation_matrix)
        )[0]
        transformed_lines2d = transformed_pts2d.reshape(-1, 4)
        return transformed_lines2d

    @classmethod
    def line_sampling(cls, line, n_pts):
        x1, y1, x2, y2 = line
        
        start = np.array([x1, y1])
        end = np.array([x2, y2])
        
        t = np.linspace(0, 1, n_pts)
        pts = (1- t).reshape(-1, 1) * start + t.reshape(-1, 1) * end
        return pts

    def _line_sampling(self, lines):
        pts = []
        for line in lines:
            x1, y1, x2, y2 = line
            dx = x2 - x1
            dy = y2 - y1
            dist = math.hypot(dx, dy)
            n_pts = self.n_pts_per_pix * dist
            n_pts = max(math.ceil(n_pts), 1)
            pts.append(self.line_sampling(line, n_pts))

        pts = np.concatenate(pts)
        return pts

    def _soccer_field_segmentation(self, image_rgb):
        kernel_size = (9, 9)
        image_rgb = cv2.GaussianBlur(image_rgb, kernel_size, 0)
        image_hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(image_hsv, self.field_lower_hsv, self.field_upper_hsv)

        kernel = np.ones((10,10), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        return mask

    def _lsd_ocv_backend(self, image, line, K, w2c, dist_coeffs, line_name=None, invalid_bbox_lst=None, valid_mask=None, roi_width=None):
        assert isinstance(line, np.ndarray)
        assert line.ndim == 2 and line.shape == (2,3)

        resolution = image.shape[:2]

        # ROI
        circle_segment = line_name is not None and 'circle' in line_name
        native_roi = circle_segment or (self.lower_sampling == 'coherent' and line_name is not None
                                        and line_name.rsplit(' ', 1)[0] in LOWER_LINES)
        if native_roi and np.any((line @ w2c[:3,:3].T + w2c[:3,3])[:,2] <= 1.e-6):
            return None, None, None
        line2d = project(line, K, w2c, dist_coeffs if native_roi else None)
        if native_roi and not np.isfinite(line2d).all():
            return None, None, None
        line2d = self.line_clipping(line2d, resolution)
        if line2d is None or (native_roi and np.linalg.norm(line2d[1] - line2d[0]) < 2):
            return None, None, None
        rect = self.get_rotated_rect(line2d, self.line_extend if roi_width is None else roi_width)

        crop_image_rect = RotatedRect(rect[0], rect[1], rect[2])
        image_rect = RotatedRect((resolution[1]/2, resolution[0]/2), (resolution[1], resolution[0]), 0.)
        effective_area_ratio = crop_image_rect.intersection(image_rect).area / (rect[1][0] * rect[1][1])
        # print('effective_area_ratio:', effective_area_ratio)

        if effective_area_ratio < 0.75:
            return None, None, line2d

        roi, rotation_matrix, center, size = self.crop_rotated_rect(image, rect)

        if roi is None: 
            return None, None, line2d
        field_mask = self._soccer_field_segmentation(roi)

        m2 = roi.copy()
        # roi_rot = cv2.rotate(roi, cv2.ROTATE_90_CLOCKWISE)
        # cv2.imshow('mask', cv2.rotate(field_mask, cv2.ROTATE_90_CLOCKWISE))
        # cv2.imshow('roi', roi_rot)
        # cv2.waitKey(0)
        # LSD
        roi = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        # roi = cv2.GaussianBlur(roi, (3,3), 0)
        lines2d_candidates, a, b, c = self.line_segment_detector.detect(roi)
        if lines2d_candidates is None: 
            return None, None, line2d
        # OpenCV versions return line segments as either (N, 1, 4) or (N, 4).
        lines2d_candidates = lines2d_candidates.reshape(-1, 4)


        # getRectSubPix samples pixel centers at center - (integer_patch_size - 1) / 2.
        inverse_size = np.asarray(roi.shape[1::-1]) - 1 if native_roi else size
        lines2d_candidates_ori = self.inverse_transform(lines2d_candidates, rotation_matrix, center, inverse_size)

        # m2 = self.draw_lines(image.copy(), lines2d_candidates_ori)
        # m2 = self.draw_lines(m2, [np.array(line2d).flatten().tolist()], color=[0, 255, 0])
        # cv2.imshow(line_name, cv2.cvtColor(m2, cv2.COLOR_RGB2BGR))
        # cv2.imshow(f'{line_name}_mask',field_mask)
        # cv2.waitKey(0)

        # filter
        # - out of field
        if not 'ads' in line_name:
            lines2d_candidates_lst = []
            for line2d_cand in lines2d_candidates:
                x1, y1, x2, y2 = line2d_cand

                if y1 > field_mask.shape[0] or y2 > field_mask.shape[0] or x1 > field_mask.shape[1] or x2 > field_mask.shape[1]:
                    # print(f" {x1} {y1} {x2} {y2} {field_mask.shape}")
                    lines2d_candidates_lst.append(line2d_cand)
                    continue
                # is_valid = (field_mask[int(y1), int(x1)] != 0) and (field_mask[int(y2), int(x2)] != 0)
                is_valid = (field_mask[int(y1), int(x1)] != 0) or (field_mask[int(y2), int(x2)] != 0)

                if not is_valid:
                    continue

                lines2d_candidates_lst.append(line2d_cand)
            if len(lines2d_candidates_lst) == 0:
                 return None, lines2d_candidates_ori, line2d
            lines2d_candidates = np.stack(lines2d_candidates_lst)

        #
        # m2 = self.draw_lines(m2, lines2d_candidates)
        # cv2.imshow(line_name, m2)
        # cv2.waitKey(0)

        # convert to original coordinates
        lines2d_candidates = self.inverse_transform(lines2d_candidates, rotation_matrix, center, inverse_size)

        # in frame
        lines2d_candidates_lst = []
        x_border = resolution[1]-self.frame_border
        y_border = resolution[0]-self.frame_border
        for line2d_cand in lines2d_candidates:
            l2_x1, l2_y1, l2_x2, l2_y2 = line2d_cand
            if l2_x1 < 0 or l2_y1 < 0 or l2_x2 > x_border or l2_y2 > y_border:
                continue
            lines2d_candidates_lst.append(line2d_cand)
        lines2d_candidates = lines2d_candidates_lst

        # m2 = self.draw_lines(image, lines2d_candidates)
        # m2 = self.draw_lines(m2, [line2d.reshape(-1)])
        # cv2.imshow(line_name, m2)
        # cv2.waitKey(0)

        # - angle
        l1_x1, l1_y1, l1_x2, l1_y2 = line2d.reshape(-1)
        l1_x, l1_y = l1_x2 - l1_x1, l1_y2 - l1_y1
        l1_norm = math.hypot(l1_x, l1_y)
        if l1_norm == 0: raise ValueError('line length is 0')

        if (line_name is not None) and ('circle' in line_name):
            line_max_angle = 65
        else:
            line_max_angle = 10

        lines2d_candidates_lst = []
        for line2d_cand in lines2d_candidates:
            l2_x1, l2_y1, l2_x2, l2_y2 = line2d_cand
            l2_x, l2_y = l2_x2 - l2_x1, l2_y2 - l2_y1
            l2_norm = math.hypot(l2_x, l2_y)
            if l2_norm == 0:
                print('line length is 0')
                continue

            cos_sim = (l1_x * l2_x + l1_y * l2_y) / (l1_norm * l2_norm)
            angle_rad = np.arccos(np.clip(cos_sim, -1.0, 1.0))

            if not np.any(np.abs(angle_rad - np.array([0., np.pi])) < np.deg2rad(line_max_angle)):
                continue

            lines2d_candidates_lst.append(line2d_cand)
        if len(lines2d_candidates_lst) == 0:
            return None, lines2d_candidates_ori, line2d
        lines2d_candidates = np.stack(lines2d_candidates_lst)

        # m2 = self.draw_lines(image, lines2d_candidates)
        # m2 = self.draw_lines(m2, [line2d.reshape(-1)])
        # cv2.imshow(line_name, m2)
        # cv2.waitKey(0)

        # if line_name in ['Side line bottom']:
        # if 'Side line bottom' in line_name or 'Side line top' in line_name :
        #     # - length
        #     line_lst = self.cluster_line_segments(lines2d_candidates)
        #     # line_lst = lines2d_candidates
        #     # # -- max
        #     # lines2d_candidates = line_lst[0]
        #     # max_length = self.compute_line_distance(line_lst[0])
        #     # for line in line_lst[1:]:
        #     #     if self.compute_line_distance(line) > max_length:
        #     #         max_length = self.compute_line_distance(line)
        #     #         lines2d_candidates = line
        #
        #     # -- threshold
        #     lines2d_candidates_lst = []
        #     length_threshold = size[0] * 0.8
        #     for line in line_lst:
        #         if self.compute_line_distance(line) > length_threshold:  #改为根据截图长度动态调整
        #             lines2d_candidates_lst.append(line)
        #     # print(line_name,  len(lines2d_candidates_lst))
        #
        #     if len(lines2d_candidates_lst) == 0:
        #         return None, lines2d_candidates_ori, line2d
        #     else:
        #         lines2d_candidates = np.concatenate(lines2d_candidates_lst, axis=0)


        # m2 = self.draw_lines(image.copy(), lines2d_candidates)
        # m2 = self.draw_lines(m2, [np.array(line2d).flatten().tolist()], color=[0, 255, 0])
        # cv2.imshow(line_name, cv2.cvtColor(m2, cv2.COLOR_RGB2BGR))
        # cv2.waitKey(0)

        return lines2d_candidates, lines2d_candidates_ori, line2d

    def _robust_poly_fit(self, line_points, ransac_residual_threshold=1, mode=0):
        """鲁棒二次多项式拟合（适配畸变曲线）"""
        if mode == 0:
            x = line_points[:, 0]
            y = line_points[:, 1]
        else:
            x = line_points[:, 1]
            y = line_points[:, 0]

        # 定义二次多项式模型
        def poly_model(params, x):
            return np.polyval(params, x)

        # 误差函数
        def error_func(params, x, y):
            return poly_model(params, x) - y

        # 初始猜测
        # initial_guess = [0.0] * (self.poly_deg + 1)
        # assert len(initial_guess) == self.poly_deg + 1
        # initial_guess[-1] = poly_const
        # initial_guess[-2] = poly_1

        ori_x = x.copy()
        ori_y = y.copy()
        # print(len(x))
        for i in range(1):
            # poly_coeff = np.polyfit(x, y, 1)
            # diff = np.abs(np.polyval(poly_coeff, ori_x) - ori_y)
            poly_coeff = Polynomial.fit(x, y, 1)
            diff = np.abs(poly_coeff(ori_x) - ori_y)
            pick_inlier = diff < ransac_residual_threshold * 3
            x = ori_x[pick_inlier]
            y = ori_y[pick_inlier]
            # print(poly_coeff, len(x))

        for i in range(2):
            # poly_coeff = Polynomial.fit(x, y, self.poly_deg)
            # diff = np.abs(np.polyval(poly_coeff, ori_x) - ori_y)
            poly_coeff = Polynomial.fit(x, y, self.poly_deg)
            diff = np.abs(poly_coeff(ori_x) - ori_y)
            pick_inlier = diff < ransac_residual_threshold
            x = ori_x[pick_inlier]
            y = ori_y[pick_inlier]
            # print(poly_coeff, np.sum(pick_inlier))
            # print(y)
        # poly_coeff = np.polyfit(x, y, self.poly_deg)
        poly_coeff = Polynomial.fit(x, y, self.poly_deg)
        # print(len(y), len(ori_y))
        if mode == 0:
            selected_points = np.vstack([x, y]).transpose()
        else:
            selected_points = np.vstack([y, x]).transpose()
        return poly_coeff, selected_points

        # RANSAC鲁棒拟合
        # try:
        #     ransac = optimize.least_squares(
        #         error_func, initial_guess,
        #         args=(x, y),
        #         loss='l2',
        #         method='lm',
        #         # f_scale=self.ransac_residual_threshold
        #     )
        #     poly_coeff = ransac.x
        #     return poly_coeff
        # except:
        #     # 降级为普通多项式拟合
        #     poly_coeff = np.polyfit(x, y, self.poly_deg)
        #     return poly_coeff

    def _sample_center_points_single_line(self, poly_coeff, line_points, mode=0):
        """单条线的中心点采样"""

        if mode == 0:
            x_min = np.min(line_points[:, 0])
            x_max = np.max(line_points[:, 0])
            sample_num = int((x_max - x_min) * self.n_pts_per_pix)
            sample_x = np.linspace(x_min, x_max, sample_num)
            if type(poly_coeff) is Polynomial:
                sample_y = poly_coeff(sample_x)
            else:
                sample_y = np.polyval(poly_coeff, sample_x)
        else:
            y_min = np.min(line_points[:, 1])
            y_max = np.max(line_points[:, 1])
            sample_num = int((y_max - y_min) * self.n_pts_per_pix)
            sample_y = np.linspace(y_min, y_max, sample_num)
            # sample_x = np.polyval(poly_coeff, sample_y)
            if type(poly_coeff) is Polynomial:
                sample_x = poly_coeff(sample_y)
            else:
                sample_x = np.polyval(poly_coeff, sample_y)
        return np.column_stack((sample_x, sample_y)).astype(np.float32)

    def sample_ellipse_points(self, ellipse, num_points=50):
        """
        输入拟合好的椭圆，返回等间隔采样的点
        :param ellipse: cv2.fitEllipse 输出 (center, axes, angle_deg)
        :param num_points: 采样点数
        :return: Nx2 的采样点数组
        """
        (cx, cy), (w, h), angle_deg = ellipse
        a = w / 2.0  # 长半轴
        b = h / 2.0  # 短半轴
        theta_rad = np.deg2rad(angle_deg)
        angles = np.linspace(0, 2 * np.pi, num_points)

        samples = []
        for ang in angles:
            x = cx + a * np.cos(ang) * np.cos(theta_rad) - b * np.sin(ang) * np.sin(theta_rad)
            y = cy + a * np.cos(ang) * np.sin(theta_rad) + b * np.sin(ang) * np.cos(theta_rad)
            samples.append([x, y])
        return np.array(samples)

    def line_fitting(self, fusion_points):
        x_range = np.max(fusion_points[:, 0]) - np.min(fusion_points[:, 0])
        y_range = np.max(fusion_points[:, 1]) - np.min(fusion_points[:, 1])
        if y_range > x_range:
            mode = 1
            ransac_residual_threshold = self.ransac_residual_threshold * 2
        else:
            mode = 0
            ransac_residual_threshold = self.ransac_residual_threshold
        poly_coeff, select_points = self._robust_poly_fit(fusion_points, ransac_residual_threshold, mode)
        sample_points = self._sample_center_points_single_line(poly_coeff, fusion_points, mode)
        return sample_points, select_points

    def ellipse_fitting(self, points):
        select_points = points.copy()
        for i in range(1):
            ellipse = cv2.fitEllipse(select_points)

            (cx, cy), (major, minor), angle_deg = ellipse
            a = major / 2.0
            b = minor / 2.0
            theta = np.deg2rad(angle_deg)
            ct, st = np.cos(theta), np.sin(theta)

            # 批量平移 + 旋转（一次性算完所有点）
            dx = points[:, 0] - cx
            dy = points[:, 1] - cy
            x_rot = dx * ct + dy * st
            y_rot = -dx * st + dy * ct

            # 批量计算椭圆代数距离（超快！）
            dist = (x_rot ** 2) / (a ** 2) + (y_rot ** 2) / (b ** 2) - 1.0
            inlier_mask = np.abs(dist) < 0.05 # 内点掩码

            select_points = points[inlier_mask]

        ellipse = cv2.fitEllipse(select_points)
        sample_points = self.sample_ellipse_points(ellipse, 200)
        return sample_points, select_points

    def _line_bend_metric(self, sample_points):
        """相对弯曲度: 采样点到两端点连线(主方向直线)的最大垂直距离(sagitta) 除以 弦长,
        消除线长影响, 对长线公平(长线允许更大的绝对 sagitta), 返回值无量纲(比例)"""
        p0, p1 = sample_points[0], sample_points[-1]
        v = p1 - p0
        chord = np.linalg.norm(v)
        if chord < 1e-6:
            return 0.0
        w = sample_points - p0
        dist = np.abs(v[0] * w[:, 1] - v[1] * w[:, 0]) / chord
        return float(dist.max()) / chord

    def _uniform_downsample(self, sample_points):
        """按画面内线长度均匀采样(弧长均匀): 采样点数 = 线长(px) * line_sample_density,
        再 clamp 到 [line_min_points, line_sample_points_max],
        使透视下短/被遮挡的线也有足够点数(观感均匀), 长线不过密"""
        n = len(sample_points)
        if n <= 2:
            return sample_points
        seg = np.linalg.norm(np.diff(sample_points.astype(np.float64), axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total_len = cum[-1]
        target_n = int(round(total_len * self.line_sample_density))
        target_n = int(min(max(target_n, self.line_min_points), self.line_sample_points_max))
        if target_n >= n:
            return sample_points
        targets = np.linspace(0.0, total_len, target_n)
        idx = np.searchsorted(cum, targets)
        idx = np.clip(idx, 0, n - 1).astype(int)
        return sample_points[idx]

    def filter_sample_points(self, points, valid_region):
        x0, y0, x1, y1 = valid_region
        valid_x = np.logical_and(points[:, 0] > x0, points[:, 0] < x1)
        valid_y = np.logical_and(points[:, 1] > y0, points[:, 1] < y1)
        valid_points = points[np.logical_and(valid_x, valid_y)]
        return valid_points

    def _circle_measurements(self, name, line_dict, image, K, w2c, dist_coeffs, boxes, valid_mask):
        segments = [item['2d_line'] for key, item in line_dict.items() if name in key
                    and item.get('2d_pts') is not None and item.get('2d_line') is not None]
        if not segments or image is None:
            empty = np.empty((0, 2), dtype=np.float64)
            return empty, empty
        center, radius = self.circle_dict_3d[name]
        phase = np.linspace(0, 2*np.pi, 720, endpoint=False)
        world = center + radius*np.column_stack((np.cos(phase), np.sin(phase), np.zeros_like(phase)))
        front = ((world @ w2c[:3,:3].T + w2c[:3,3])[:,2] > 1.e-6)
        prior = np.full((len(world),2), np.nan)
        prior[front] = project(world[front], K, w2c, dist_coeffs)
        return visible_circle_samples(image, np.concatenate(segments), prior, boxes, valid_mask,
                                      self.line_sample_density, self.line_min_points,
                                      self.line_sample_points_max, self.line_extend/2)

    def _penalty_arc_measurement(self, label, image, K, w2c, distortion, boxes, valid_mask, marks):
        center, radius = self.circle_dict_3d[label]
        lo, hi = arc_angles(center, radius)
        angle = np.linspace(lo, hi, 241)
        world = center + radius * np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))

        def project_visible(points):
            uv = np.full((len(points), 2), np.nan)
            front = points @ w2c[2, :3] + w2c[2, 3] > 1e-6
            if front.any():
                uv[front] = project(points[front], K, w2c, distortion)
            return uv

        # One native-resolution crop around the visible finite arc. No chords
        # or projected locations are emitted as paint observations.
        prior = project_visible(world)
        height, width = image.shape[:2]
        wh = np.array([width, height])
        band = self.line_extend / 2.
        visible = np.all((prior >= -band) & (prior < wh + band), axis=1)
        if visible.sum() < 2:
            return None
        pad = band + 10.
        x0, y0 = np.clip(np.floor(prior[visible].min(axis=0) - pad), 0, wh).astype(int)
        x1, y1 = np.clip(np.ceil(prior[visible].max(axis=0) + pad + 1), 0, wh).astype(int)
        if min(x1 - x0, y1 - y0) < 24:
            return None
        gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
        segments = self.line_segment_detector.detect(gray)[0]
        if segments is None:
            return None
        segments = segments.reshape(-1, 4) + np.array([x0, y0, x0, y0])

        # Include both the physical box front and, where available, the
        # observed front. This also protects against a biased stage-one camera.
        front_label = f"Big rect. {label.split()[1]} main"
        box_line = self.lines_dict_3d[front_label]
        front_uv = project_visible(np.linspace(box_line[0], box_line[1], 801))
        front_uv = front_uv[np.isfinite(front_uv).all(axis=1)]
        front_mark = marks.get(front_label)
        if front_mark is not None:
            front_uv = np.vstack((front_uv, front_mark["2d_pts_ori"]))
        if len(front_uv) == 0:
            return None
        # The NaN break keeps the shared tangent estimator off the straight
        # chord between the two ends of this open curve.
        points, support = visible_circle_samples(
            image, segments, np.vstack((prior, [np.nan, np.nan])), boxes, valid_mask,
            self.line_sample_density, self.line_min_points, self.line_sample_points_max,
            band, box_front=front_uv,
        )
        if not len(points):
            return None
        return {"2d_pts": points, "selected_points": support, "3d_circle": (center, radius)}

    def fusion_and_fit(self, line_dict, K, w2c, valid_box, dist_coeffs=None,
                       image=None, boxes=None, valid_mask=None):
        fusion_names = self.effective_line_name_prefix
        fusion_points_dict = defaultdict(list)
        for line_name, pdict in line_dict.items():
            if pdict['2d_pts'] is None:
                continue
            for fname in fusion_names:
                if fname in line_name:
                    fusion_points_dict[fname].append(pdict['2d_pts'])

        fusion_dict = {}
        for lname, points in fusion_points_dict.items():
            if self.lower_sampling == 'coherent' and lname in LOWER_LINES:
                continue  # The native stripe measurements for these names are collected below.
            # print(lname)
            fusion_points = np.concatenate(points).astype(np.float32)
            if 'circle' in lname:
                sample_points, select_points = self._circle_measurements(
                    lname, line_dict, image, K, w2c, dist_coeffs, boxes, valid_mask)
                if len(sample_points) < 2:
                    continue
            else:
                try:
                    sample_points, select_points = self.line_fitting(fusion_points)
                    # 直线性约束: 名称不含circle的球场线应近似直线(允许轻微弯曲),
                    # 用相对弯曲度(sagitta/线长)判断, 长线不会因绝对sagitta大而误删
                    if len(sample_points) > 1 and self._line_bend_metric(sample_points) > self.max_line_bend_ratio:
                        continue
                except Exception:
                    # 拟合失败(如点退化/数值异常), 跳过该线, 不提供约束
                    continue
                if len(sample_points) > 1:
                    sample_points = self._uniform_downsample(sample_points)
            line2d = project(self.lines_dict_3d[lname], K, w2c)
            prj_line = [np.array(line2d).flatten().tolist()]

            sample_points = self.filter_sample_points(sample_points, valid_box)
            if len(sample_points) < 2:
                sample_points = None

            fusion_dict[lname] = {
                '2d_pts': sample_points,
                '2d_pts_ori': fusion_points,
                '3d_line':  self.lines_dict_3d[lname],
                'selected_points': select_points,
                'prj_line': prj_line,
            }

            if 'circle' in lname:
                fusion_dict[lname]['3d_circle'] = self.circle_dict_3d[lname]

        if self.lower_sampling == 'coherent' and image is not None:
            for lname in LOWER_LINES:
                measurement = self._lower_measurements(lname, line_dict, image, K, w2c, dist_coeffs, boxes, valid_mask)
                if measurement is not None:
                    fusion_dict[lname] = measurement
        return fusion_dict

    def _lower_measurements(self, lname, line_dict, image, K, w2c, dist_coeffs, boxes, valid_mask):
        world_line = self.lines_dict_3d[lname]
        if np.any((world_line @ w2c[:3,:3].T + w2c[:3,3])[:,2] <= 1.e-6):
            return None
        curve = project(np.linspace(*world_line, 3001), K, w2c, dist_coeffs)
        if not np.isfinite(curve).all():
            return None
        names = [name for name in line_dict if name.startswith(lname + ' ')]
        narrow = self.line_extend
        widths = [narrow]
        # Only reacquire after failure to identify the stripe in the ordinary ROI.
        wide = 160. if lname == TOUCHLINE else 100.
        if narrow < wide:
            widths.append(wide)
        for width in widths:
            segments = []
            for name in names:
                if width == narrow:
                    found = line_dict[name]['2d_line']
                else:
                    found,_,_ = self._lsd_ocv_backend(
                        image,self.lines_dict_3d[name],K,w2c,dist_coeffs,name,boxes,valid_mask,roi_width=width)
                if found is not None:
                    segments.append(found)
            if not segments:
                continue
            measurement = measured_lower_line(image,np.concatenate(segments),curve,boxes,valid_mask,lname,width/2,
                                              self.line_sample_density,self.line_min_points,self.line_sample_points_max)
            if measurement is not None:
                measurement['3d_line'] = world_line
                measurement['prj_line'] = [curve[[0,-1]].ravel().tolist()]
                return measurement
        return None

    def _clip_segment_length(self, p0, p1, W, H, margin=6):
        """Liang-Barsky 裁剪 2D 线段到画面 [margin,W-margin]x[margin,H-margin], 返回画面内可见长度"""
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        t0, t1 = 0.0, 1.0
        for p, q in ((p0[0], -dx), (-(p0[0] - W + margin), dx),
                     (p0[1], -dy), (-(p0[1] - H + margin), dy)):
            if abs(q) < 1e-12:
                if p < 0 or p > (W if 'x' not in '' else H):
                    if p < 0:
                        return 0.0
            r = p / q if abs(q) > 1e-12 else 0.0
            if q < 0:
                if r > t1: return 0.0
                if r > t0: t0 = r
            elif q > 0:
                if r < t0: return 0.0
                if r < t1: t1 = r
        if t1 <= t0:
            return 0.0
        return np.linalg.norm((p0 + (p1 - p0) * t1) - (p0 + (p1 - p0) * t0))

    def _line_reliable(self, lname, line_data, K, w2c, dist_coeffs, W, H):
        """线可信度评估(自动排除受遮挡/破损干扰的低质量线条):
        覆盖率 = 检测点沿投影方向的实际像素跨度 / 该线投影在画面内的可见像素长度。
        分母用"画面内可见投影段"而非整条 3D 线投影: 透视下延伸出画面的线(如底线)不会被误删,
        而被字幕横幅/草地破损遮挡导致的断裂会显著拉低覆盖率从而被剔除。
        (不依赖初值位姿做垂直偏差硬判: 初始估计差时投影线本身不正, 硬删会误伤)"""
        if 'circle' in lname or '3d_circle' in line_data:
            return True
        if lname in LOWER_LINES and 'support_bin_count' in line_data:
            return True  # Coverage and ambiguous parallel branches were checked on measured stations.
        pts = line_data.get('2d_pts')
        line3d = line_data.get('3d_line')
        if pts is None or line3d is None or len(pts) < 5:
            return False
        p0, p1 = project(np.asarray(line3d, dtype=np.float64), K, w2c, dist_coeffs)
        v = (p1 - p0).astype(np.float64)
        L = np.linalg.norm(v)
        if L < 1e-6:
            return False
        w = pts.astype(np.float64) - p0
        t = (w @ v) / (L * L)
        span_px = float(np.percentile(t, 95) - np.percentile(t, 5)) * L
        visible = self._clip_segment_length(p0.astype(np.float64), p1.astype(np.float64), W, H)
        if visible < 30.0:
            return span_px > 15.0
        coverage = min(max(span_px / visible, 0.0), 1.0)
        if coverage < self.min_line_coverage:
            return False
        return True
    def __call__(self, image, K, w2c, dist_coeffs, invalid_bbox_lst=None, valid_mask=None,
                 *, arc_exclusion_mask=None):
        ret_dict = {}
        boxes = None if invalid_bbox_lst is None else np.asarray(invalid_bbox_lst).reshape(-1, 4)

        for lname in self.line_names:
            line3d = self.lines_dict_3d[lname]
            # print(lname)
            line2d, line2d_ori, line2d_proj = self._lsd_ocv_backend(image, line3d, K, w2c, dist_coeffs, lname, invalid_bbox_lst, valid_mask)

            if line2d is not None:
                line2d_pts = self._line_sampling(line2d)

                # filter
                # - invalid region
                if boxes is not None:
                    xy = line2d_pts[:, None, :]
                    inside = ((xy > boxes[:, :2]) & (xy < boxes[:, 2:])).all(axis=2)
                    line2d_pts = line2d_pts[~inside.any(axis=1)]
                    if not len(line2d_pts):
                        line2d_pts = None
            else:
                line2d_pts = None

            ret_dict[lname] = {
                '2d_line_ori': line2d_ori,
                '2d_line': line2d,
                '3d_line': line3d,
                '2d_pts': line2d_pts,
                'prj_line': line2d_proj
            }
        y1, x1 = image.shape[:2]
        fit_dict = self.fusion_and_fit(ret_dict, K, w2c, (0, 0, x1, y1), dist_coeffs,
                                       image=image, boxes=boxes, valid_mask=valid_mask)
        # fit_dict = ret_dict
        # 自动排除受遮挡/破损/初始估计偏差干扰的低可信度线(2d_pts 为空 或 评估不通过)
        fit_dict = {lname: ld for lname, ld in fit_dict.items()
                    if (ld.get('2d_pts') is not None) and self._line_reliable(lname, ld, K, w2c, dist_coeffs, x1, y1)}
        arc_valid = valid_mask
        if arc_exclusion_mask is not None:
            blocked = np.asarray(arc_exclusion_mask)
            if blocked.shape != image.shape[:2]:
                raise ValueError("arc_exclusion_mask must match the original image shape")
            arc_valid = blocked == 0
            if valid_mask is not None:
                valid = np.asarray(valid_mask) > 0
                arc_valid &= np.all(valid, axis=2) if valid.ndim == 3 else valid
        for label in ("Circle left", "Circle right"):
            arc = self._penalty_arc_measurement(label, image, K, w2c, dist_coeffs, boxes, arc_valid, fit_dict)
            if arc is not None:
                fit_dict[label] = arc
        return fit_dict

    def draw_lines(self, image, lines, color=(255,0,0), thickness=1):
        for line in lines:
            x1, y1, x2, y2 = line
            cv2.line(image, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
            cv2.circle(image, (int(x1), int(y1)), radius=2, color=(255,128,128), thickness=-1)
            cv2.circle(image, (int(x2), int(y2)), radius=2, color=(255, 0, 128), thickness=-1)
        return image

    def draw_points(self, image, points, radius=3, color=(255,255,0), thickness=-1):
        for pt in points:
            cv2.circle(image, (int(pt[0]), int(pt[1])), radius, color, thickness)
        return image

    @classmethod
    def image2pointcloud(cls, image, K, w2c, dist_coeffs):
        assert image.ndim == 3 and image.shape[2] == 3
        height, width = image.shape[:2]

        xx, yy = np.meshgrid(np.arange(width), np.arange(height), indexing='xy')
        pts2d = np.stack((xx.reshape(-1),yy.reshape(-1)), axis=1).astype(np.float64)
        pts3d, _ = unproject(pts2d, K, w2c, dist_coeffs, grounding=True)

        pointcloud = pts3d.astype(np.float64)
        color = image.reshape(-1,3).astype(np.float64) / 255.
        return pointcloud, color


def main0():
    # configuration
    video_path      = '../data/suchao/save_20min_1080p_sdr_fps25.mp4'
    data_dict_path  = "./result_data_dict"
    out_video_path  = 'out_lsd.mp4'

    video_time_period = [18, 130]

    # load video
    video_cap = cv2.VideoCapture(video_path)
    fps = video_cap.get(cv2.CAP_PROP_FPS)
    test_video_time_period = [int(video_time_period[0] * fps), int(video_time_period[1] * fps)]

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')     # 文件为 .mp4
    out = cv2.VideoWriter(out_video_path, fourcc, fps, (1920, 1080))

    logo_mask_crop = cv2.imread('../data/suchao/logo_mask_crop.png')/255.
    lmc_h, lmc_w = logo_mask_crop.shape[:2]

    for i in range(test_video_time_period[0]):
        _, _ = video_cap.read()

    # LSD
    soccer_line_detector = SoccerLSD()

    # loop
    os.makedirs('pointcloud', exist_ok=True)
    frame_index = 0
    data_dict_path_list = sorted(os.listdir(data_dict_path))
    for i in tqdm(range(int((video_time_period[1] - video_time_period[0]) * fps))):
        frame_index += 1

        # load frame
        res, frame = video_cap.read()
        if not res: break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        ad_frame = frame.copy()

        # process
        data_dict_name = f'{frame_index:05d}.npy'
        if data_dict_name in data_dict_path_list:
            data_dict = np.load(os.path.join(data_dict_path, data_dict_name), allow_pickle=True).item()

            print(data_dict.keys())
            print(type(data_dict['mask_coor_list']))
            print(type(data_dict['channel_logo_mask']))
            # print(data_dict['mask_coor_list'][0])

            if 'K' in data_dict.keys():
                K, w2c, dist_coeffs = data_dict['K'], data_dict['w2c'], data_dict['dist_coeffs']

                # pointcloud, color = SoccerLSD.image2pointcloud(ad_frame, K, w2c, dist_coeffs)
                # trimesh.PointCloud(vertices=pointcloud, colors=color).export(f'pointcloud/{data_dict_name}.ply')

                paired_lines_dict = soccer_line_detector(ad_frame, K, w2c, dist_coeffs)
                for line_name, line_dict in paired_lines_dict.items():

                    if line_dict['2d_pts'] is not None:
                        # ad_frame = soccer_line_detector.draw_lines(ad_frame, line_dict['2d_line_ori'], color=(0,0,255))
                        #
                        # ad_frame = soccer_line_detector.draw_lines(ad_frame, line_dict['2d_line'])

                        # ad_frame = soccer_line_detector.draw_points(ad_frame, line_dict['2d_pts'], radius=2)
                        ad_frame = soccer_line_detector.draw_points(ad_frame, line_dict['2d_pts_ori'], color=(0,0,255), radius=2)


                cv2.imshow('LSD Results', cv2.cvtColor(ad_frame, cv2.COLOR_RGB2BGR))
                cv2.waitKey(10)

        out.write(ad_frame.astype(np.uint8))

    video_cap.release()
    out.release()


def main1():
    soccer_line_detector = SoccerLSD()
    folder_path = r'E:\Xftp_copy\clean6'
    frame_name = '00132_3027.png' # 00065_1563   00147_6068  00118_5751  00100_5676  00046_1861 00150_2917  00094_2698  00127_5871  00004_5108  00111_4632  00104_2632 00139_5915  00109_5732 00063_2112
    frame = cv2.imread(os.path.join(folder_path, 'warmup_frames_ori', frame_name))  # 00065_1563   00147_6068  00118_5751  00100_5676  00046_1861 00150_2917
    data_dict = np.load(os.path.join(folder_path, 'warmup_frames_dir_ransac', f'{frame_name[0:5]}.npy'), allow_pickle=True).item()

    # folder_path = 'E:\Xftp_copy\direct6'
    # frame = cv2.imread(os.path.join(folder_path, 'warmup_frames_ori', '00110_2929.png'))  # 00065_1563   00147_6068
    # data_dict = np.load(os.path.join(folder_path, 'warmup_frames_dir', f'00110.npy'), allow_pickle=True).item()

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    K, w2c, dist_coeffs = data_dict['K'], data_dict['w2c'], data_dict['dist_coeffs']

    paired_lines_dict = soccer_line_detector(frame, K, w2c, dist_coeffs)
    for line_name, line_dict in paired_lines_dict.items():
        # line2d_lst = line_dict['2d_line']
        # line2d_pts_lst = line_dict['2d_pts']

        if line_dict['2d_pts'] is not None:
            # ad_frame = soccer_line_detector.draw_lines(frame, line_dict['2d_line_ori'], color=(0, 0, 255))

            # ad_frame = soccer_line_detector.draw_lines(frame, line_dict['2d_pts'])

            ad_frame = soccer_line_detector.draw_points(frame, line_dict['2d_pts'], radius=2)
            ad_frame = soccer_line_detector.draw_points(ad_frame, line_dict['2d_pts_ori'], color=(0, 0, 255), radius=2)
            ad_frame = soccer_line_detector.draw_points(ad_frame, line_dict['selected_points'], color=(0, 255, 0), radius=1)
            #
            # ad_frame = soccer_line_detector.draw_lines(ad_frame, line_dict['prj_line'], color=(0, 255, 0))

    cv2.imshow('LSD Results', cv2.cvtColor(ad_frame, cv2.COLOR_RGB2BGR))
    cv2.waitKey(0)


if __name__=='__main__':
    main1()
