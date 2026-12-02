"""Frame-indexed SIFT observations and PTZ initialization shared by both entry points."""
import numpy as np
from loguru import logger

from ..geometry.projection import project, unproject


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
