"""First-order signed normal distances in the native distorted image."""
import cv2
import numpy as np


def distortion_jacobian(q, coeffs):
    x, y = q.T
    k1, k2, p1, p2, k3 = coeffs
    r2 = x*x + y*y
    radial = 1 + r2*(k1 + r2*(k2 + r2*k3))
    slope = k1 + r2*(2*k2 + 3*k3*r2)
    mapped = np.column_stack((x*radial+2*p1*x*y+p2*(r2+2*x*x),
                              y*radial+p1*(r2+2*y*y)+2*p2*x*y))
    jxx = radial + 2*x*x*slope + 2*p1*y + 6*p2*x
    jxy = 2*x*y*slope + 2*p1*x + 2*p2*y
    jyy = radial + 2*y*y*slope + 6*p1*y + 2*p2*x
    return mapped, jxx, jxy, jyy


def signed_pixel_normal(points, endpoints, K, w2c, distortion):
    """Linearize the implicit projected line in native pixels, including lens distortion."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not len(points):
        return np.empty(0)
    xyz = np.asarray(endpoints) @ w2c[:3, :3].T + w2c[:3, 3]
    line = np.cross(xyz[0], xyz[1])
    norm = np.linalg.norm(line[:2])
    if norm < 1.e-12:
        return np.full(len(points), 4*np.hypot(*K[:2, 2]))
    line /= norm
    coeffs = np.zeros(5)
    if distortion is not None:
        coeffs[:len(distortion)] = distortion
    target = (points-K[:2, 2])/np.diag(K)[:2]
    q = cv2.undistortPoints(points[:, None, :], K, coeffs).reshape(-1, 2)
    for _ in range(6):
        mapped, jxx, jxy, jyy = distortion_jacobian(q, coeffs)
        delta = mapped-target
        determinant = jxx*jyy-jxy*jxy
        safe = np.where(abs(determinant) > 1.e-10, determinant, 1.)
        step = np.column_stack(((jyy*delta[:, 0]-jxy*delta[:, 1])/safe,
                                (jxx*delta[:, 1]-jxy*delta[:, 0])/safe))
        q -= step
        if np.max(abs(step)) < 1.e-12:
            break
    mapped, jxx, jxy, jyy = distortion_jacobian(q, coeffs)
    determinant = jxx*jyy - jxy*jxy
    valid = (np.abs(determinant) > 1.e-10) & (np.max(abs(mapped-target), axis=1) < 1.e-8)
    determinant = np.where(valid, determinant, 1.)
    gx = (line[0]*jyy - line[1]*jxy) / (determinant*K[0, 0])
    gy = (line[1]*jxx - line[0]*jxy) / (determinant*K[1, 1])
    distance = (q @ line[:2] + line[2]) / np.maximum(np.hypot(gx, gy), 1.e-10)
    return np.where(valid & np.isfinite(distance), distance, 4*np.hypot(*K[:2, 2]))


def support_weights(sigma, span):
    """Fixed localization uncertainty and at most four independent samples per frame/line."""
    sigma, span = np.asarray(sigma, dtype=float), np.asarray(span, dtype=float)
    if sigma.shape != span.shape or not np.isfinite(sigma).all() or not np.isfinite(span).all():
        raise ValueError("Invalid straight-line uncertainty or support.")
    if np.any(sigma <= 0) or np.any(span < 0):
        raise ValueError("Straight-line sigma must be positive and support nonnegative.")
    mass = np.clip(span / 60., 0., 1.)
    mass *= min(1., 4. / max(float(mass.sum()), 1.e-12))
    return np.sqrt(mass) / np.hypot(1.5, sigma)
