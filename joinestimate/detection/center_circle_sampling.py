"""Native RGB measurements of visible center-circle paint on detected line segments."""

import cv2
import numpy as np
from scipy.signal import find_peaks
from scipy.spatial import cKDTree


# The search starts on a measured LSD edge of the stripe, not on a predicted ellipse.
_NORMAL = np.arange(-24.0, 24.25, 0.5)
_TANGENT = np.array([-9.0, -8.0, -7.0, -1.0, 0.0, 1.0, 7.0, 8.0, 9.0])


def _valid_pixels(image_shape, valid_mask, boxes):
    h, w = image_shape
    allowed = None
    if valid_mask is not None:
        mask = np.asarray(valid_mask)
        if mask.shape[:2] != (h, w) or mask.ndim not in (2, 3):
            raise ValueError("valid_mask must be in original image coordinates")
        allowed = np.isfinite(mask) & (mask > 0)
        if allowed.ndim == 3:
            allowed = np.all(allowed, axis=2)
        allowed = allowed.astype(np.float32)
    if boxes is not None and len(boxes):
        if allowed is None:
            allowed = np.ones((h, w), np.float32)
        for box in np.asarray(boxes).reshape(-1, 4):
            if not np.isfinite(box).all():
                continue
            x0, y0 = np.clip(np.floor(box[:2]), [0, 0], [w, h]).astype(int)
            x1, y1 = np.clip(np.floor(box[2:]) + 1, [0, 0], [w, h]).astype(int)
            allowed[y0:y1, x0:x1] = 0
    return allowed


def _paint_peak(rgb):
    """Return the center and bilateral contrast of one unambiguous white-on-grass ridge."""
    white = rgb.min(axis=1)
    red, green, blue = rgb.T
    # Bright cyan broadcast panels can pass excess-green alone even though blue dominates.
    grass = (green - (red + blue) / 2 >= 5.0) & (green - blue >= 5.0)
    peaks, _ = find_peaks(white, prominence=5.0)
    candidates = []
    for i in peaks[np.abs(_NORMAL[peaks]) <= 8.0]:
        left_flank, right_flank = slice(i - 30, i - 17), slice(i + 18, i + 31)
        if min(grass[left_flank].mean(), grass[right_flank].mean()) < 0.8:
            continue
        flank_left = np.median(rgb[left_flank], axis=0)
        flank_right = np.median(rgb[right_flank], axis=0)
        baseline = max(flank_left.min(), flank_right.min())
        contrast = white[i] - baseline
        # Small brightness fluctuations on sunlit turf should not count as paint.
        if contrast < max(18.0, 0.20 * baseline):
            continue
        half = baseline + contrast / 2
        left, right = i, i
        while left and white[left] >= half:
            left -= 1
        while right < len(white) - 1 and white[right] >= half:
            right += 1
        if white[left] >= half or white[right] >= half:
            continue
        x0 = np.interp(half, white[left : left + 2], _NORMAL[left : left + 2])
        x1 = np.interp(
            half,
            white[right - 1 : right + 1][::-1],
            _NORMAL[right - 1 : right + 1][::-1],
        )
        center = (x0 + x1) / 2
        if 1.0 <= x1 - x0 <= 14.0 and abs(center) <= 8.0:
            candidates.append((float(contrast), center))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    contrast, center = candidates[0]
    if any(c > 0.70 * contrast and abs(x - center) > 3.0 for c, x in candidates[1:]):
        return None
    return center, contrast


def _edge_probes(segments):
    probes, tangents = [], []
    for p0, p1 in segments.reshape(-1, 2, 2):
        vector = p1 - p0
        length = np.linalg.norm(vector)
        if not np.isfinite(length) or length < 20:
            continue
        tangent = vector / length
        # All three profile stations stay inside the actual segment.
        count = max(1, int(np.ceil((length - 18) / 16)))
        along = (
            np.array([length / 2]) if count == 1 else np.linspace(9, length - 9, count)
        )
        probes.extend(p0 + along[:, None] * tangent)
        tangents.extend([tangent] * count)
    return np.asarray(probes).reshape(-1, 2), np.asarray(tangents).reshape(-1, 2)


def visible_circle_samples(
    image, segments, prior, boxes, valid_mask, density, minimum, maximum, search_width,
    *, box_front=None, paint_peak=_paint_peak,
):
    """Measure stripe centers on locally verified segments. The camera prior only gates identity."""
    empty = np.empty((0, 2), dtype=np.float64)
    probes, tangents = _edge_probes(segments)
    if not len(probes) or maximum < 2:
        return empty, empty

    # The supplied curve is cyclic. A zero/negative-depth sample is marked NaN by the caller.
    chords = np.roll(prior, -1, axis=0) - np.roll(prior, 1, axis=0)
    chord_length = np.linalg.norm(chords, axis=1)
    valid = (
        np.isfinite(prior).all(axis=1)
        & np.isfinite(chord_length)
        & (chord_length > 1.0e-6)
    )
    if not np.any(valid):
        return empty, empty
    curve_tree = cKDTree(prior[valid])
    dist, nearest = curve_tree.query(probes)
    directions = chords[valid][nearest] / chord_length[valid][nearest, None]
    keep = (dist <= search_width) & (
        np.abs((directions * tangents).sum(axis=1)) >= np.cos(np.deg2rad(25))
    )
    probes, tangents = probes[keep], tangents[keep]
    phases = np.flatnonzero(valid)[nearest[keep]]
    allowed = _valid_pixels(image.shape[:2], valid_mask, boxes)
    h, w = image.shape[:2]
    centers, scores, angles, inliers = [], [], [], []
    for start in range(0, len(probes), 96):
        points, tangent = probes[start : start + 96], tangents[start : start + 96]
        normals = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        xy = (
            points[:, None, None, :]
            + _TANGENT[None, :, None, None] * tangent[:, None, None, :]
            + _NORMAL[None, None, :, None] * normals[:, None, None, :]
        )
        inside = np.all((xy >= 0) & (xy <= [w - 1, h - 1]), axis=(1, 2, 3))
        if not np.any(inside):
            continue
        coords = xy[inside].reshape(-1, len(_NORMAL), 2).astype(np.float32)
        scans = (
            cv2.remap(image, coords, None, cv2.INTER_LINEAR)
            .reshape(-1, len(_TANGENT), len(_NORMAL), 3)
            .astype(np.float32)
        )
        clear = np.ones(len(scans), dtype=bool)
        if allowed is not None:
            # Require each interpolated sample to draw solely on valid pixels.
            support = cv2.remap(allowed, coords, None, cv2.INTER_LINEAR)
            clear = np.all(support.reshape(len(scans), -1) >= 1.0 - 1.0e-6, axis=1)
        for scan, valid_patch, j in zip(scans, clear, np.flatnonzero(inside)):
            if not valid_patch:
                continue
            profiles = np.median(scan.reshape(3, 3, len(_NORMAL), 3), axis=1)
            peaks = [paint_peak(profile) for profile in profiles]
            if any(peak is None for peak in peaks):
                continue
            offsets, contrast = np.asarray(peaks).T
            if np.ptp(offsets) > 2.0:
                continue
            # Keep the center station in native coordinates; the two others only verify continuity.
            centers.append(points[j] + normals[j] * offsets[1])
            scores.append(float(contrast.min()))
            angles.append(phases[start + j])
            inliers.extend(points[j] + np.array([-7.0, 0.0, 7.0])[:, None] * tangent[j])
    if len(centers) < 2:
        return empty, empty
    centers = np.asarray(centers)
    if box_front is not None:
        # A near-tangent straight penalty-box front can pass the angle/paint
        # gates at the ends of the D. Compare the measured *stripe centers*
        # to both markings before selecting spatially diverse samples.
        front_dist = cKDTree(box_front).query(centers)[0]
        arc_dist, index = curve_tree.query(centers)
        interior = (index > 0) & (index < len(curve_tree.data) - 1)
        separate = interior & (arc_dist <= search_width) & (front_dist > np.maximum(12., arc_dist + 8.))
        if separate.sum() < 2:
            return empty, empty
        centers = centers[separate]
        scores = np.asarray(scores)[separate]
        angles = np.asarray(angles)[separate]
        inliers = np.asarray(inliers).reshape(-1, 3, 2)[separate].reshape(-1, 2)
    # Farthest-point thinning selects among observed pixels only, including across separate visible arcs.
    selected = [int(np.argmax(scores))]
    separation = np.linalg.norm(centers - centers[selected[0]], axis=1)
    spacing = 1.0 / density if density > 0 else np.inf
    while len(selected) < maximum:
        j = int(np.argmax(separation))
        if separation[j] < 18 or (len(selected) >= minimum and separation[j] < spacing):
            break
        selected.append(j)
        separation = np.minimum(
            separation, np.linalg.norm(centers - centers[j], axis=1)
        )
    if len(selected) < 2:
        return empty, empty
    selected.sort(key=lambda j: angles[j])
    return centers[selected].astype(np.float64), np.asarray(inliers, dtype=np.float32)
