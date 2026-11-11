"""Signed normal distance in original, distorted pixels to a physical pitch circle."""
import cv2
import numpy as np
from scipy.optimize import minimize_scalar


_STEP = 2 * np.pi / 128
_GRID = np.arange(128) * _STEP
_ZERO = np.zeros(3)
_DIFFERENCE = 1e-4  # radians, for derivatives of the projected curve (all in float64)


def normal_pixel_distance(observed, geometry, K, w2c, dist_coeffs):
    """One signed pixel residual per center. Positive points lie outward of the curve.

    Parameterize the actual 3D circle continuously. A grid selects a local basin
    for each closest point, then a bounded Newton iteration refines its angle.
    Rows with no front-facing curve incur a finite out-of-view penalty.
    """
    observed = np.asarray(observed, np.float64).reshape(-1, 2)
    if not len(observed):
        return np.empty(0)
    center, radius = geometry
    camera_center = w2c[:3, :3] @ center + w2c[:3, 3]
    axes = radius * w2c[:3, :2].T
    lens = np.zeros(5)
    if dist_coeffs is not None:
        lens[:len(dist_coeffs)] = dist_coeffs

    def evaluate(angle, radial_scale=1.0):
        phase = np.column_stack((np.cos(angle), np.sin(angle)))
        xyz = camera_center + radial_scale * (phase @ axes)
        pixels = cv2.projectPoints(xyz, _ZERO, _ZERO, K, lens)[0].reshape(-1, 2)
        return pixels, (xyz[:, 2] > 1e-6) & np.isfinite(pixels).all(axis=1)

    def stencil(angle):
        pixels, front = evaluate(np.concatenate((angle - _DIFFERENCE, angle, angle + _DIFFERENCE)))
        low, mid, high = np.split(pixels, 3)
        tangent = (high - low) / (2 * _DIFFERENCE)
        curvature = (high - 2 * mid + low) / _DIFFERENCE**2
        return mid, tangent, curvature, front.reshape(3, -1).all(axis=0)

    pixels, visible = evaluate(_GRID)
    if not visible.any():
        # There is no valid image distance in this trial state. Keep its cost high,
        # with a gradient towards positive depth for a circle wholly behind camera.
        max_depth = camera_center[2] + np.linalg.norm(axes[:, 2])
        return np.full(len(observed), 4 * np.hypot(K[0, 2], K[1, 2]) + max(-max_depth, 0))
    delta = observed[:, None, :] - pixels[visible]
    seed = _GRID[visible][np.argmin(np.einsum('ijk,ijk->ij', delta, delta), axis=1)]
    angle = seed.copy()
    for _ in range(5):
        mid, tangent, curvature, front = stencil(angle)
        error = mid - observed
        gradient = np.einsum('ij,ij->i', error, tangent)
        hessian = np.einsum('ij,ij->i', tangent, tangent) + np.einsum('ij,ij->i', error, curvature)
        step = np.divide(gradient, hessian, out=np.zeros_like(gradient), where=(hessian > 0) & front)
        angle = np.clip(angle - np.clip(step, -_STEP, _STEP), seed - 2 * _STEP, seed + 2 * _STEP)
        if np.max(np.abs(step)) < 1e-9:
            break
    mid, tangent, _, front = stencil(angle)
    speed = np.maximum(np.linalg.norm(tangent, axis=1), 1e-12)
    tangential_error = np.einsum('ij,ij->i', observed - mid, tangent) / speed
    # Very eccentric curves or a trial crossing the camera plane may require
    # safeguarded scalar refinement. Ordinary inlier arcs take the vector path.
    fallback = np.flatnonzero((np.abs(tangential_error) > 1e-4) | ~front)
    for i in fallback:
        def squared(a):
            q, valid = evaluate([a])
            return np.sum((q[0] - observed[i])**2) if valid[0] else np.inf

        theta = minimize_scalar(squared, method="bounded", bounds=(seed[i] - 2 * _STEP, seed[i] + 2 * _STEP),
                                options={"xatol": 1e-12}).x
        angle[i] = theta if squared(theta) <= squared(seed[i]) else seed[i]
    if fallback.size:
        mid, tangent, _, _ = stencil(angle)
        speed = np.maximum(np.linalg.norm(tangent, axis=1), 1e-12)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0])) / speed[:, None]
    outside, _ = evaluate(angle, 1 + 1e-5)
    normal[np.einsum('ij,ij->i', outside - mid, normal) < 0] *= -1
    return np.einsum('ij,ij->i', observed - mid, normal)
