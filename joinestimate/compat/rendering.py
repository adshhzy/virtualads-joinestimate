"""OpenCV compositing and Torch image warps used by legacy advertising clients."""
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F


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
