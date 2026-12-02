"""Calibration geometry and residuals, with lazy access to older host utilities."""
import functools
import json
import os

import cv2
import numpy as np
import shapely
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from . import compat as _compat
from .geometry.projection import project, undistort_2d_points, unproject
from .solver.corner_constraints import tripod_prior_residual
from .geometry.pitch_geometry import PENALTY_ARC_LABELS
from .geometry.paint_observations import float64_paint_frames
from .geometry.distortion_curve import validate_distortion_variable
from .solver.projected_circle import apply_curve_keypoint_normals, normal_pixel_distance, penalty_arc_pixel_residual
from .solver.lower_line_residual import LOWER_MARKINGS, LOWER_MODES, lower_normal_distance, paint_weights


def __getattr__(name):
    """Load optional online-pipeline exports only when explicitly requested."""
    if name in _compat.__all__:
        value = getattr(_compat, name)
        globals()[name] = value
        return value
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


def compute_reprojection_error(K_lst, w2c_lst, dist_coeffs_lst, pts3d_lst, pts2d_lst):

    reproj_error_lst = []
    for i, (pts3d, pts2d) in enumerate(zip(pts3d_lst, pts2d_lst)):
        K, w2c, dist_coeffs = K_lst[i], w2c_lst[i], dist_coeffs_lst[i] if dist_coeffs_lst is not None else None

        pts2d_proj = project(pts3d, K, w2c, dist_coeffs)
        reproj_error = np.linalg.norm(pts2d_proj - pts2d, axis=1)
        reproj_error_lst.append(reproj_error)

    err = np.concatenate(reproj_error_lst).mean(axis=0)
    return err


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


def parse_params(resolution, camera_params, tripod_params, distort_params=None, *,
                 distortion_variable="focal_over_height"):
    validate_distortion_variable(distortion_variable)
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

    # All frames share one polynomial per coefficient. Each frame supplies its zoom.
    if (distort_params is None) or (len(distort_params) == 0):
        distort_coeffs = camera_params[3:]
    else:
        assert len(distort_params) > 0 and len(distort_params) <= 5
        zoom = focal_unit if distortion_variable == "focal_over_height" else fovy
        distort_coeffs = np.array([np.polyval(curve, zoom) for curve in distort_params])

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
    distortion_variable="focal_over_height",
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
            camera = parse_params(resolution, camera_params_lst[frame_index], tripod_params, distort_params,
                                  distortion_variable=distortion_variable)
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
    global_points_total_weights=1.0,
    distortion_variable="focal_over_height",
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
    K, w2c, dist_coeffs = parse_params(resolution, camera_params, tripod_params, distort_params,
                                      distortion_variable=distortion_variable)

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
        global_points_total_weights=1.0,
        distortion_variable="focal_over_height",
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
            K, w2c, dist_coeffs = parse_params(resolution, camera_params, tripod_params, distort_params,
                                              distortion_variable=distortion_variable)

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
            K1, w2c1, dist_coeffs1 = parse_params(resolution, camera_params_lst[idx1], tripod_params, distort_params,
                                               distortion_variable=distortion_variable)
            K2, w2c2, dist_coeffs2 = parse_params(resolution, camera_params_lst[idx2], tripod_params, distort_params,
                                               distortion_variable=distortion_variable)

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
            K, w2c, dist_coeffs = parse_params(resolution, camera_params, tripod_params, distort_params,
                                              distortion_variable=distortion_variable)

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
    distortion_variable="focal_over_height",
):
    validate_distortion_variable(distortion_variable)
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
        paired_lines_lst = float64_paint_frames(paired_lines_lst)
        loss_args = loss_args + (paired_lines_lst, line_points_total_weights, circle_residual, lower_residual)
        if tripod_prior is not None:
            loss_args += (tripod_prior,)
    objective = (functools.partial(loss_func_online, distortion_variable=distortion_variable) if online
                 else functools.partial(loss_func_offline, sift_batch=prepare_sift_batch(loc_matching_dict),
                                        distortion_variable=distortion_variable))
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
        K, w2c, dist_coeffs = parse_params(resolution, cam_params, final_tripod_params, final_distort_params,
                                          distortion_variable=distortion_variable)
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
    distortion_variable="focal_over_height",
):
    validate_distortion_variable(distortion_variable)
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
    if not online:
        paired_lines_lst = float64_paint_frames(paired_lines_lst)
    result = least_squares(
        functools.partial(loss_func_online if online else loss_func_linefit,
                          distortion_variable=distortion_variable),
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
        K, w2c, dist_coeffs = parse_params(resolution, cam_params, final_tripod_params, final_distort_params,
                                          distortion_variable=distortion_variable)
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


# Keep star imports from the historical utility module working for host scripts.
__all__ = [name for name in globals() if not name.startswith("_")] + list(_compat.__all__)
