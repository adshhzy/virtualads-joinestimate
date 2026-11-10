"""Measure the near touchline and penalty lower edges directly on visible native paint."""
import cv2
import numpy as np
from scipy.spatial import cKDTree

if __package__:
    from .center_circle_sampling import _NORMAL, _paint_peak, visible_circle_samples
else:
    from center_circle_sampling import _NORMAL, _paint_peak, visible_circle_samples


TOUCHLINE = "Side line bottom"
LOWER_LINES = (TOUCHLINE, "Big rect. left bottom", "Big rect. right bottom")


def _curve_coordinates(points, curve):
    """Map native points to approximate arclength and signed normal offset on the lens-aware prior."""
    chords = np.diff(curve, axis=0)
    lengths = np.linalg.norm(chords, axis=1)
    valid = lengths > 1e-6
    if not valid.any():
        return None
    starts = curve[:-1][valid]
    tangents = chords[valid] / lengths[valid, None]
    centers = starts + chords[valid] / 2
    _, idx = cKDTree(centers).query(points)
    displacement = points - starts[idx]
    normals = np.column_stack((-tangents[idx, 1], tangents[idx, 0]))
    coordinate = np.r_[0., np.cumsum(lengths)][:-1][valid][idx]
    coordinate += (displacement*tangents[idx]).sum(axis=1)
    return coordinate, (displacement*normals).sum(axis=1), tangents[idx]


def _branch(s, offsets, native_s, native_offsets, touchline):
    """Rank stripe hypotheses by the number of independent longitudinal bins they cover."""
    bin_size, min_span, min_bins = (80., 120., 3) if touchline else (32., 45., 2)
    # A set starting just on a bin boundary should not receive an extra bin for negligible support.
    bins = np.floor((s - s.min()) / bin_size).astype(int)
    candidates = {}
    for i in range(len(s)):
        js = np.flatnonzero(s[i+1:] - s[i] >= min_span) + i + 1
        for j in js:
            slope = (offsets[j] - offsets[i]) / (s[j] - s[i])
            if abs(slope) > .14:
                continue
            residual = abs(offsets - offsets[i] - slope*(s - s[i]))
            mask = residual <= 4.
            n = int(mask.sum())
            nbins = len(np.unique(bins[mask]))
            if nbins < min_bins or n < (4 if touchline else 3):
                continue
            key = np.packbits(mask).tobytes()
            if key not in candidates:
                # Use the original three profile stations on every accepted LSD segment;
                # measuring run lengths on the thinned candidate centers introduces artificial gaps.
                supported = abs(native_offsets - offsets[i] - slope*(native_s - s[i])) <= 8.
                positions = np.sort(native_s[supported])
                if not len(positions):
                    continue
                runs = np.split(positions,np.flatnonzero(np.diff(positions)>24.)+1)
                longest = max(run[-1]-run[0] for run in runs)
                # Several short, widely separated technical-area dashes can span the whole picture.
                # Require at least one sustained run as well as the total longitudinal coverage.
                if touchline and longest < 72.:
                    continue
                candidates[key] = ((nbins, n, -np.median(residual[mask])), longest, mask)
    if not candidates:
        return None
    ranked = sorted(candidates.values(), key=lambda item:item[0], reverse=True)
    (nbins, count, _), run, best = ranked[0]
    # A second similarly long and similarly well-supported parallel stripe has ambiguous identity.
    for (other_bins, other_count, _), other_run, other in ranked[1:]:
        if other_bins < .8*nbins:
            break
        if (other_count >= .8*count and other_run >= .65*run
                and np.count_nonzero(best & other) < .25*min(count,other_count)):
            return None
    return best, nbins


def _quality(image, points, tangents):
    """Estimate localization uncertainty from stripe center spread and limiting bilateral contrast."""
    normals = np.column_stack((-tangents[:,1], tangents[:,0]))
    xy = (points[:,None,None,:] + np.array([-7.,0.,7.])[None,:,None,None]*tangents[:,None,None,:]
          + _NORMAL[None,None,:,None]*normals[:,None,None,:])
    h,w = image.shape[:2]
    inside = ((xy >= 0) & (xy <= [w-1,h-1])).all(axis=(1,2,3))
    scans = cv2.remap(image, xy.reshape(-1,len(_NORMAL),2).astype(np.float32), None, cv2.INTER_LINEAR)
    scans = scans.astype(float).reshape(len(points),3,len(_NORMAL),3)
    sigma, contrast = np.full(len(points),np.inf), np.zeros(len(points))
    for i in np.flatnonzero(inside):
        peaks = [_paint_peak(scan) for scan in scans[i]]
        if any(peak is None for peak in peaks):
            continue
        centers, contrasts = np.array(peaks).T
        spread = np.ptp(centers)
        if spread > 2 or abs(centers[1])>1.5:
            continue
        contrast[i] = contrasts.min()
        # Heuristic pixel scale, not an estimated ground-truth variance.
        sigma[i] = np.clip(np.hypot(.55 + 12./contrast[i], spread/2), .65, 2.5)
    return sigma, contrast


def _observed_spans(s, chosen):
    """Partition the union of measured 14 px neighborhoods among retained observations."""
    cuts = np.r_[-np.inf, (s[chosen][1:]+s[chosen][:-1])/2, np.inf]
    starts, ends = s-7., s+7.
    starts[1:] = np.maximum(starts[1:], ends[:-1])
    return np.array([np.maximum(0., np.minimum(ends,b)-np.maximum(starts,a)).sum()
                     for a,b in zip(cuts[:-1],cuts[1:])])


def measured_lower_line(image, segments, curve, boxes, valid_mask, label, half_width, density, minimum, maximum):
    if not len(segments) or not np.isfinite(curve).all() or maximum < 2:
        return None
    # A NaN after the last vertex prevents the cyclic tangent estimator from joining the ends.
    candidates,native = visible_circle_samples(image, segments, np.vstack((curve, [np.nan,np.nan])), boxes,
                                               valid_mask, 1./18, 5, 180, half_width)
    if len(candidates) < 3:
        return None
    coordinates = _curve_coordinates(candidates, curve)
    if coordinates is None:
        return None
    s, offsets, tangents = coordinates
    sigma, contrast = _quality(image, candidates, tangents)
    order = np.argsort(s)
    order = order[np.isfinite(sigma[order])]
    if len(order) < 3:
        return None
    native_s,native_offsets,_ = _curve_coordinates(native,curve)
    result = _branch(s[order], offsets[order], native_s, native_offsets, label == TOUCHLINE)
    if result is None:
        return None
    winner, bins = result
    ids = order[winner]
    s = s[ids]
    points = candidates[ids]
    chosen = [int(np.argmin(sigma[ids]))]
    separation = np.linalg.norm(points-points[chosen[0]],axis=1)
    spacing = 1./density if density > 0 else np.inf
    while len(chosen)<maximum:
        j = int(np.argmax(separation))
        if separation[j]<18 or (len(chosen)>=minimum and separation[j]<spacing):
            break
        chosen.append(j)
        separation = np.minimum(separation,np.linalg.norm(points-points[j],axis=1))
    if len(chosen)<2:
        return None
    chosen.sort()
    keep = ids[chosen]
    return {"2d_pts": candidates[keep], "selected_points": points.copy(), "2d_pts_ori": candidates,
            "support_bin_count": bins, "independent_span_px": _observed_spans(s, chosen),
            "paint_sigma_px": sigma[keep], "paint_contrast": contrast[keep], "search_halfwidth_px":half_width}
