"""Detect real paint along a lens-distorted, finite straight marking."""

import cv2
import numpy as np
from functools import partial
from scipy.signal import find_peaks

from .center_circle_sampling import _NORMAL, visible_circle_samples
from .lower_line_sampling import _curve_coordinates


def _clip_parameter(first, second, lower, upper):
    """Clip a normalized image segment before applying the lens model."""
    start, stop = 0., 1.
    for a, b, lo, hi in zip(first, second, lower, upper, strict=True):
        if abs(b - a) < 1.e-12:
            if not lo <= a <= hi:
                return None
            continue
        enter, leave = sorted(((lo - a) / (b - a), (hi - a) / (b - a)))
        start, stop = max(start, enter), min(stop, leave)
    return (start, stop) if stop > start else None


def distorted_visible_curves(line, K, w2c, dist_coeffs, image_shape, half_width):
    """Project a finite world segment and return its locally visible image curves."""
    xyz = np.asarray(line, dtype=np.float64) @ w2c[:3, :3].T + w2c[:3, 3]
    depth = xyz[:, 2]
    if not np.isfinite(xyz).all() or depth.max() <= 1.e-6:
        return []
    if depth.min() <= 1.e-6:
        near, front = int(depth.argmin()), int(depth.argmax())
        xyz[near] += (xyz[front] - xyz[near]) * ((1.e-6 - depth[near]) / (depth[front] - depth[near]))
        xyz[near, 2] = 1.e-6
    rays = xyz[:, :2] / xyz[:, 2, None]
    h, w = image_shape
    pad = half_width + 2.
    upper_pixel = np.array([w - 1., h - 1.]) + pad
    focal = np.diag(K)[:2]
    center = K[:2, 2]
    # Bound the input rays generously before dense sampling. The native pixel
    # bounds below make the actual inclusion decision.
    lower = (-pad - center) / focal
    upper = (upper_pixel - center) / focal
    bound = 2.5 * np.maximum(np.abs(lower), np.abs(upper))
    interval = _clip_parameter(*rays, -bound, bound)
    if interval is None:
        return []
    a, b = interval
    start = rays[0] + a * (rays[1] - rays[0])
    stop = rays[0] + b * (rays[1] - rays[0])
    n = max(80, min(8193, int(np.ceil(np.linalg.norm((stop - start) * focal) * 2.)) + 1))
    uv = np.linspace(start, stop, n)
    coeff = np.zeros(5)
    if dist_coeffs is not None:
        values = np.asarray(dist_coeffs, dtype=np.float64).ravel()
        coeff[:len(values)] = values
    points = cv2.projectPoints(np.c_[uv, np.ones(n)], np.zeros(3), np.zeros(3), K, coeff)[0][:, 0]
    visible = np.isfinite(points).all(axis=1) & ((points >= -pad) & (points <= upper_pixel)).all(axis=1)
    # An off-screen folded radial branch can project back into the image.
    # Restrict this search to the branch connected to the principal point.
    k1, k2, _, _, k3 = coeff
    if k1 or k2 or k3:
        roots = np.roots([7*k3, 5*k2, 3*k1, 1.])
        turns = [float(r.real) for r in roots if abs(r.imag) < 1.e-10 and r.real > 0.]
        if turns:
            visible &= np.sum(uv * uv, axis=1) < min(turns)
    indices = np.flatnonzero(visible)
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    curves = []
    for run in runs:
        if len(run) < 2:
            continue
        curve = points[run]
        s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
        keep = np.r_[True, np.diff(s) > 1.e-9]
        if s[-1] >= 20.:
            target = np.linspace(0., s[-1], int(np.ceil(s[-1])) + 1)
            curves.append(np.column_stack([np.interp(target, s[keep], curve[keep, i]) for i in range(2)]))
    return curves


def _ribbon_segments(gray, curve, detector, half_width):
    """Run LSD inside the curved corridor and map its fragments to native pixels."""
    tangent = np.gradient(curve, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normals = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    offsets = np.arange(-int(np.ceil(half_width)), int(np.ceil(half_width)) + 1)
    native = curve[None] + offsets[:, None, None] * normals[None]
    ribbon = cv2.remap(gray, native.astype(np.float32), None, cv2.INTER_LINEAR)
    detected = detector.detect(ribbon)[0]
    if detected is None:
        return np.empty((0, 4))
    ribbon_segments = detected.reshape(-1, 2, 2)
    difference = np.diff(ribbon_segments, axis=1)[:, 0]
    good = ((np.abs(difference[:, 0]) >= 18.)
            & (np.abs(difference[:, 1]) <= np.tan(np.deg2rad(25.)) * np.abs(difference[:, 0])))
    segments = []
    columns = np.arange(len(curve))
    for segment in ribbon_segments[good]:
        length = abs(segment[1, 0] - segment[0, 0])
        knots = np.linspace(*segment, int(np.ceil(length / 68.)) + 1)
        x, y = knots.T
        normal = np.column_stack([np.interp(x, columns, normals[:, i]) for i in range(2)])
        points = np.column_stack([np.interp(x, columns, curve[:, i]) for i in range(2)])
        points += (y + offsets[0])[:, None] * normal
        segments.extend(np.column_stack((points[:-1], points[1:])))
    return np.asarray(segments, dtype=np.float64).reshape(-1, 4)


def _paint_branch(points, curve, half_width):
    """Choose a spatially supported stripe; reject a comparably supported competitor."""
    s, offset, _ = _curve_coordinates(points, curve)
    use = np.flatnonzero(np.abs(offset) <= half_width)
    if len(use) < 2:
        return None
    s, offset = s[use], offset[use]
    i, j = np.triu_indices(len(use), k=1)
    span = s[j] - s[i]
    valid = np.abs(span) >= 18.
    i, j, span = i[valid], j[valid], span[valid]
    slopes = (offset[j] - offset[i]) / span
    # Real paint may be translated or rotated relative to the stage-one camera.
    # Do not link separate ridges into an oblique branch across the corridor.
    valid = np.abs(slopes) <= .085
    i, j, slopes = i[valid], j[valid], slopes[valid]
    intercept = offset[i] - slopes * s[i]
    # Quantized duplicate hypotheses need only one score. Dispersed native paint
    # across the line matters more than many reads of the same small patch.
    if not len(intercept):
        return None
    _, first = np.unique(np.rint(np.c_[intercept / .75, slopes / .002]), axis=0, return_index=True)
    slopes, intercept = slopes[first], intercept[first]
    bins = np.floor(s / 32).astype(int)
    support = np.abs(offset[None] - intercept[:, None] - slopes[:, None] * s[None]) <= 3.
    candidates = []
    for mask in support:
        if mask.sum() < 2 or np.ptp(s[mask]) < 18.:
            continue
        score = (len(np.unique(bins[mask])), int(mask.sum()), -float(np.median(np.abs(offset[mask]))))
        candidates.append((score, mask))
    if not candidates:
        return None
    candidates.sort(key=lambda p: p[0], reverse=True)
    (bin_count, count, _), best = candidates[0]
    # Two locations alone are weak evidence for a stripe near the edge of
    # the search band. Keep larger corrections when more native paint agrees.
    if count < 3 and np.median(np.abs(offset[best])) > .5 * half_width:
        return None
    for (other_bins, other_count, _), other in candidates[1:]:
        if other_bins < .85 * bin_count:
            break
        if other_count >= .8 * count and np.count_nonzero(best & other) < .25 * min(count, other_count):
            # Similar, disjoint physical paint is ambiguous inside this corridor.
            return None
    order = np.argsort(s[best])
    return points[use[best]][order], s[best][order]


def _ordinary_paint_peak(rgb, *, boundary):
    """Confirm a local bright ridge; field perimeter paint can border the track."""
    white = rgb.min(axis=1)
    red, green, blue = rgb.T
    grass = (green - (red + blue) / 2 >= 4.) & (green - blue >= 4.)
    peaks, _ = find_peaks(white, prominence=7.)
    candidates = []
    for i in peaks[np.abs(_NORMAL[peaks]) <= 8.]:
        shoulders = [slice(i - 23, i - 9), slice(i + 10, i + 24)]
        grass_fractions = [float(grass[flank].mean()) for flank in shoulders]
        if max(grass_fractions) < .6 or (not boundary and min(grass_fractions) < .55):
            continue
        baseline = max(float(np.median(white[flank])) for flank in shoulders)
        contrast = float(white[i]) - baseline
        if contrast < max(8., .085 * baseline):
            continue
        half = baseline + contrast / 2.
        left = right = i
        while left and white[left] > half:
            left -= 1
        while right < len(white) - 1 and white[right] > half:
            right += 1
        if left == 0 or right == len(white) - 1:
            continue
        x0 = np.interp(half, white[left:left + 2], _NORMAL[left:left + 2])
        x1 = np.interp(half, white[right - 1:right + 1][::-1], _NORMAL[right - 1:right + 1][::-1])
        width, center = x1 - x0, (x0 + x1) / 2.
        if not (.65 <= width <= 14. and abs(center) <= 8.):
            continue
        if width > 5. and contrast < max(14., .13 * baseline):
            continue
        if boundary:
            # The larger flank can include the running track, but locally the
            # bright paint must be bordered by turf. A turf/track color edge or
            # an advertising stripe must not masquerade as the goal line.
            near_left = (_NORMAL >= x0 - 5.) & (_NORMAL <= x0 - 1.25)
            near_right = (_NORMAL >= x1 + 1.25) & (_NORMAL <= x1 + 5.)
            if min(grass[near_left].mean(), grass[near_right].mean()) < .60:
                continue
        candidates.append((contrast, float(center)))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    contrast, center = candidates[0]
    if any(c > .7 * contrast and abs(x - center) > 2. for c, x in candidates[1:]):
        return None
    return center, contrast


def measure_visible_line(image, gray, curves, detector, boxes, allowed, half_width, density,
                         minimum, maximum, *, boundary=False):
    """Return verified original-image stripe centers, with no interpolation across gaps."""
    candidates, anchors = [], []
    total_visible, total_support = 0., 0.
    for curve in curves:
        segments = _ribbon_segments(gray, curve, detector, half_width)
        prior = np.vstack((curve, [np.nan, np.nan]))
        peak = partial(_ordinary_paint_peak, boundary=boundary)

        def measure(probe_segments):
            measurements, _ = visible_circle_samples(
                image, probe_segments, prior, boxes, allowed, 1. / 20., 5, 120,
                half_width, paint_peak=peak)
            return _paint_branch(measurements, curve, half_width)

        branch = measure(segments)
        if branch is None and boundary:
            # Faint subpixel perimeter paint can be visible in the native
            # image but split into very short LSD fragments in the ribbon.
            # Search raw profiles there. These lanes are probe seeds only.
            tangent = np.gradient(curve, axis=0)
            tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
            normals = np.column_stack((-tangent[:, 1], tangent[:, 0]))
            knots = np.r_[np.arange(0, len(curve) - 1, 56), len(curve) - 1]
            lanes = curve[knots][None] + (half_width * np.linspace(-.74, .74, 5))[:, None, None] * normals[knots][None]
            probes = np.concatenate((lanes[:, :-1], lanes[:, 1:]), axis=2).reshape(-1, 4)
            branch = measure(probes)
        if branch is None:
            continue
        points, s = branch
        candidates.extend(points)
        anchors.append(curve[::max(1, len(curve) // 48)])
        total_visible += len(curve) - 1
        # Sum only supported neighborhoods, without spanning occlusions.
        total_support += 14. + np.minimum(np.diff(s), 14.).sum()
    if len(candidates) < 2:
        return None
    points = np.asarray(candidates, dtype=np.float64)
    n = min(len(points), int(np.clip(round(total_support * density), minimum, maximum)))
    # Farthest-point selection covers the observed fragments without putting
    # samples in columns of the corridor where paint is missing or covered.
    chosen = [0]
    separation = np.linalg.norm(points - points[0], axis=1)
    while len(chosen) < n:
        i = int(np.argmax(separation))
        if separation[i] < 12.:
            break
        chosen.append(i)
        separation = np.minimum(separation, np.linalg.norm(points - points[i], axis=1))
    if len(chosen) < 2:
        return None
    return {
        "2d_pts": points[sorted(chosen)], "2d_pts_ori": points, "selected_points": points,
        "prj_line": [np.r_[curve[0], curve[-1]].tolist() for curve in curves],
        "projection_curves": anchors, "ordinary_visible_support_px": float(total_support),
        "ordinary_visible_curve_px": float(total_visible),
    }
