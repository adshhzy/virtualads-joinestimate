"""Synthetic PTZ frame pair with known pixel matches and occlusions."""
import numpy as np

from joinestimate.utils import keypoint_world_coords_2D, parse_params, project, unproject


def make_inputs():
    resolution = (240, 480)
    tripod = np.array([0., 92., -19., 0.])
    ids = np.array([0, 1, 2, 4, 5, 24, 25, 27, 28, 29])
    world = np.column_stack((np.asarray(keypoint_world_coords_2D)[ids], np.zeros(len(ids))))
    frames = []
    for fid, ptz in ((91000, [.60, .02, 1.37]), (71, [.62, -.01, 1.36])):
        K, pose, dc = parse_params(resolution, ptz, tripod, np.zeros((1, 1)))
        frames.append(dict(frame_id=fid, K=K, w2c=pose, dist_coeffs=dc, kpidx=ids,
                           gbpts_3d=world, gbpts_2d=project(world, K, pose, dc),
                           image_bgr=np.zeros((*resolution, 3), dtype=np.uint8)))
    p = np.column_stack((np.arange(14) * 15. + 100., np.full(14, 120.)))
    a, b = frames
    world_rays, _ = unproject(p, a["K"], a["w2c"], a["dist_coeffs"])
    q = project(world_rays, b["K"], b["w2c"], b["dist_coeffs"])
    a["bbox"] = [99, 119, 101, 121]
    b["sift_mask"] = np.zeros(resolution, np.uint8)
    x, y = np.rint(q[1]).astype(int)
    b["sift_mask"][y, x] = 255
    match = dict(frame_id_i=91000, frame_id_j=71, pts_cur=p, pts_nb=q,
                 residual_weights=np.arange(1, 15) / 14.)
    return frames, tripod, match
