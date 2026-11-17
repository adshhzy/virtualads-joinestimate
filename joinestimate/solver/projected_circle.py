"""Signed normal distance in original, distorted pixels to a physical pitch circle."""
import cv2
import numpy as np
from scipy.optimize import minimize_scalar

from ..geometry.pitch_geometry import PENALTY_ARC_KEYPOINT_IDS, PENALTY_ARC_LABELS, arc_angles

_STEP = 2 * np.pi / 128
_GRID = np.arange(128) * _STEP
_ZERO = np.zeros(3)
_DIFFERENCE = 1e-4  # radians, for derivatives of the projected curve (all in float64)

CURVE_KEYPOINT_IDS = dict(zip(
    ("Middle circle", *PENALTY_ARC_LABELS),
    ((37, 38, 41, 42, 47, 48, 49, 51, 52, 53), *PENALTY_ARC_KEYPOINT_IDS),
    strict=True,
))
_CURVE_GROUP = np.full(57, -1, dtype=np.intp)
for _index, _ids in enumerate(CURVE_KEYPOINT_IDS.values()):
    _CURVE_GROUP[list(_ids)] = _index


def normal_pixel_distance(observed, geometry, K, w2c, dist_coeffs, *, interval=None):
    """Signed outward-normal displacement at the nearest point on a circle or finite arc."""
    return _curve_residual(observed, geometry, K, w2c, dist_coeffs, interval, normal_only=True)


def apply_curve_keypoint_normals(residual, ids, observed, curves, K, w2c, dist_coeffs):
    """Overwrite the two original pixel rows with (signed normal px, zero)."""
    groups = _CURVE_GROUP[np.asarray(ids).reshape(-1)]
    for index, name in enumerate(CURVE_KEYPOINT_IDS):
        selected = groups == index
        if selected.any():
            geometry, interval = curves[name]
            residual[selected, 0] = normal_pixel_distance(
                observed[selected], geometry, K, w2c, dist_coeffs, interval=interval)
            residual[selected, 1] = 0.


def penalty_arc_pixel_residual(observed, geometry, K, w2c, dist_coeffs, *, interval=None):
    """Native pixel displacements from the closest points on the finite painted arc.

    Inside the interval this vector lies along the projected arc normal. At an end
    it also retains the along-curve displacement beyond the painted endpoint.
    Its squared norm is one squared pixel distance per paint measurement.
    """
    if interval is None:
        interval = arc_angles(*geometry)
    return _curve_residual(observed, geometry, K, w2c, dist_coeffs, interval, normal_only=False)


def _curve_residual(observed, geometry, K, w2c, dist_coeffs, interval, *, normal_only):
    observed = np.asarray(observed, np.float64).reshape(-1, 2)
    if not len(observed):
        return np.empty(0) if normal_only else np.empty((0, 2))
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

    grid = _GRID
    if interval is not None:
        lo, hi = interval
        grid = np.linspace(lo, hi, int(np.ceil((hi - lo) / _STEP)) + 1)
    pixels, visible = evaluate(grid)
    if not visible.any():
        # There is no valid image distance in this trial state. Keep its cost high,
        # with a gradient towards positive depth for a circle wholly behind camera.
        max_depth = camera_center[2] + np.linalg.norm(axes[:, 2])
        if interval is not None:
            max_depth = camera_center[2] + np.max(axes[0, 2] * np.cos(grid) + axes[1, 2] * np.sin(grid))
        penalty = np.full(len(observed), 4 * np.hypot(K[0, 2], K[1, 2]) + max(-max_depth, 0))
        return penalty if normal_only else np.column_stack((penalty, np.zeros_like(penalty)))
    delta = observed[:, None, :] - pixels[visible]
    seed = grid[visible][np.argmin(np.einsum('ijk,ijk->ij', delta, delta), axis=1)]
    lower, upper = seed - 2 * _STEP, seed + 2 * _STEP
    if interval is not None:
        lower = np.maximum(lower, lo)
        upper = np.minimum(upper, hi)
    angle = seed.copy()
    for _ in range(5):
        mid, tangent, curvature, front = stencil(angle)
        error = mid - observed
        gradient = np.einsum('ij,ij->i', error, tangent)
        hessian = np.einsum('ij,ij->i', tangent, tangent) + np.einsum('ij,ij->i', error, curvature)
        step = np.divide(gradient, hessian, out=np.zeros_like(gradient), where=(hessian > 0) & front)
        updated = np.clip(angle - np.clip(step, -_STEP, _STEP), lower, upper)
        converged = np.max(np.abs(step if interval is None else updated - angle)) < 1e-9
        angle = updated
        if converged:
            break
    mid, tangent, _, front = stencil(angle)
    speed = np.maximum(np.linalg.norm(tangent, axis=1), 1e-12)
    tangential_error = np.einsum('ij,ij->i', observed - mid, tangent) / speed
    # Very eccentric curves or a trial crossing the camera plane may require
    # safeguarded scalar refinement. Ordinary inlier arcs take the vector path.
    needs_refinement = np.abs(tangential_error) > 1e-4
    if interval is not None:
        # At a physical endpoint only the inward direction is available.
        needs_refinement &= ~(((angle == lo) & (tangential_error <= 0)) |
                              ((angle == hi) & (tangential_error >= 0)))
    fallback = np.flatnonzero(needs_refinement | ~front)
    for i in fallback:
        def squared(a):
            q, valid = evaluate([a])
            return np.sum((q[0] - observed[i])**2) if valid[0] else np.inf

        theta = minimize_scalar(squared, method="bounded", bounds=(lower[i], upper[i]),
                                options={"xatol": 1e-12}).x
        angle[i] = theta if squared(theta) <= squared(seed[i]) else seed[i]
    if fallback.size:
        mid, tangent, _, _ = stencil(angle)
        speed = np.maximum(np.linalg.norm(tangent, axis=1), 1e-12)
    if not normal_only:
        return observed - mid
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0])) / speed[:, None]
    outside, _ = evaluate(angle, 1 + 1e-5)
    normal[np.einsum('ij,ij->i', outside - mid, normal) < 0] *= -1
    return np.einsum('ij,ij->i', observed - mid, normal)
