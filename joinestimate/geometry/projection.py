"""OpenCV pixel coordinates and world rays for a world-to-camera PTZ transform."""
import cv2
import numpy as np


def _opencv_coefficients(dist_coeffs):
    """Fill omitted OpenCV coefficients in k1, k2, p1, p2, k3 order."""
    values = () if dist_coeffs is None else tuple(dist_coeffs)
    if len(values) > 5:
        raise NotImplementedError("Expected at most five OpenCV distortion coefficients")
    return values + (0.,) * (5 - len(values))


def undistort_2d_points(pts2d, K, dist_coeffs):
    """Return ideal pixel coordinates in K, preserving the identity case."""
    if dist_coeffs is None or len(dist_coeffs) == 0:
        return pts2d
    coefficients = np.asarray(_opencv_coefficients(dist_coeffs), dtype=np.float64)
    return cv2.undistortPoints(pts2d[:, None, :], K, coefficients, None, K)[:, 0, :]


def unproject(pi, K, w2c, dist_coeffs, grounding=False):
    """Return world points one unit along each ray, or intersections with z=0 and their validity."""
    c2w = np.linalg.inv(w2c)
    center = c2w[:3, 3:]
    pixels = undistort_2d_points(pi, K, dist_coeffs)
    homogeneous = np.concatenate((pixels, np.ones((len(pixels), 1))), axis=-1)
    camera_rays = np.linalg.inv(K) @ homogeneous.T
    camera_rays = camera_rays / np.linalg.norm(camera_rays, axis=0, keepdims=True)
    world_rays = c2w[:3, :3] @ camera_rays
    if not grounding:
        return (center + world_rays).T, None

    # A ground measurement requires a forward intersection with the plane z=0.
    distance = -center[2] / world_rays[2]
    valid = (world_rays[2] != 0.0) & (distance > 0.0)
    return (center + distance * world_rays).T, valid


def project(pw, K, w2c, dist_coeffs=None):
    """Project world-space XYZ to distorted native pixels (no visibility clipping)."""
    pc = w2c[:3, :3] @ pw.T + w2c[:3, 3:]
    x = pc[0] / pc[2]
    y = pc[1] / pc[2]
    k1, k2, p1, p2, k3 = _opencv_coefficients(dist_coeffs)
    r2 = x**2 + y**2
    radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    x_dist = x * radial
    y_dist = y * radial
    x_dist += 2 * p1 * x * y + p2 * (r2 + 2 * x**2)
    y_dist += p1 * (r2 + 2 * y**2) + 2 * p2 * x * y
    return np.stack([K[0, 0] * x_dist + K[0, 2], K[1, 1] * y_dist + K[1, 2]], axis=-1)
