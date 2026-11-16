"""Freeze point weights for the second PTZ fit from the first fit's image consensus."""
import numpy as np

from ..geometry.pitch_geometry import global_world
from ..utils import project, undistort_2d_points, unproject, update_pts3d_for_curve_points


GLOBAL_THRESHOLD_1080P = 8.
SIFT_THRESHOLD_1080P = 16.
GLOBAL_REJECT_1080P = 65.

# Fixed ground intersections in the detector's PnL ordering. Goalposts, spots,
# arc points and virtual tangent landmarks cannot be tested as straight corners.
_CORNER_LINES = {
    0: ("Side line top", "Side line left"), 1: ("Side line top", "Middle line"),
    2: ("Side line top", "Side line right"),
    3: ("Side line left", "Big rect. left top"), 4: ("Big rect. left main", "Big rect. left top"),
    5: ("Big rect. right main", "Big rect. right top"), 6: ("Side line right", "Big rect. right top"),
    7: ("Side line left", "Small rect. left top"), 8: ("Small rect. left main", "Small rect. left top"),
    9: ("Small rect. right main", "Small rect. right top"), 10: ("Side line right", "Small rect. right top"),
    19: ("Side line left", "Small rect. left bottom"), 20: ("Small rect. left main", "Small rect. left bottom"),
    21: ("Small rect. right main", "Small rect. right bottom"), 22: ("Side line right", "Small rect. right bottom"),
    23: ("Side line left", "Big rect. left bottom"), 24: ("Big rect. left main", "Big rect. left bottom"),
    25: ("Big rect. right main", "Big rect. right bottom"), 26: ("Side line right", "Big rect. right bottom"),
    27: ("Side line bottom", "Side line left"), 28: ("Side line bottom", "Middle line"),
    29: ("Side line bottom", "Side line right"),
}


def _visible_pixels(points, resolution, mask):
    height, width = resolution
    inside = np.isfinite(points).all(axis=1) & ((points >= 0) & (points < [width, height])).all(axis=1)
    if mask is not None:
        u, v = np.rint(points[inside]).astype(int).T
        inside[inside] = ~mask[v.clip(0, int(height)-1), u.clip(0, int(width)-1)].astype(bool)
    return inside


def _line_evidence(measurement, query, camera, resolution, mask, scale):
    """Measure normal distances to an incident stripe over its sampled image extent."""
    xy = np.asarray(measurement["2d_pts"], dtype=float).reshape(-1, 2)
    xy = np.unique(xy[_visible_pixels(xy, resolution, mask)], axis=0)
    if len(xy) < 3:
        return None
    pixels = undistort_2d_points(xy, camera[0], camera[2]).reshape(-1, 2)
    if not np.isfinite(pixels).all():
        return None
    center = np.mean(pixels, axis=0)
    _, _, (along, normal) = np.linalg.svd(pixels - center, full_matrices=False)
    ordered = np.sort((pixels - center) @ along)
    # Three separated transects and tight normal agreement in the undistorted
    # image protect against duplicate samples, a short blob or an uncertain fit.
    middle = np.max(np.minimum(ordered - ordered[0], ordered[-1] - ordered))
    if (np.ptp(ordered) < 40.*scale or middle < 12.*scale
            or np.max(abs((pixels - center) @ normal)) > 4.*scale):
        return None
    native, predicted = query - center
    along_xy = native @ along
    if (along_xy < ordered[0]-12.*scale or along_xy > ordered[-1]+12.*scale
            or np.min(abs(ordered-along_xy)) > 160.*scale):
        return None
    return dict(observed_normal_px=float(abs(native @ normal)),
                predicted_normal_px=float(abs(predicted @ normal)), visible_samples=len(xy))


def _corner_evidence(kid, xy, projected, camera, resolution, mask, marks, scale):
    labels = _CORNER_LINES.get(kid)
    if labels is None:
        return "not_straight_intersection", {}
    if not _visible_pixels(xy[None], resolution, mask)[0]:
        return "masked_or_outside", {}
    query = undistort_2d_points(np.stack((xy, projected)), camera[0], camera[2]).reshape(2, 2)
    evidence = {}
    for label in labels:
        mark = marks.get(label)
        if mark is not None and mark.get("2d_pts") is not None:
            line = _line_evidence(mark, query, camera, resolution, mask, scale)
            if line is not None:
                evidence[label] = line
    for line in evidence.values():
        # A real straight corner must lie on BOTH incident stripes. Agreement
        # with one stripe cannot override a clear contradiction with the other.
        measured = line["observed_normal_px"]
        expected = line["predicted_normal_px"]
        if expected <= 12.*scale and measured >= max(18.*scale, expected + 10.*scale):
            return "paint_conflict", evidence
    if len(evidence) == 2 and all(e["observed_normal_px"] <= 12.*scale for e in evidence.values()):
        return "paint_supported", evidence
    return "inconclusive", evidence


def _projection_error(world, observed, camera):
    K, pose, distortion = camera
    # The camera model can project a point behind the camera onto a finite pixel.
    # Such a point is geometrically inconsistent even if that pixel fits the target.
    depth = world @ pose[2, :3] + pose[2, 3]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        delta = project(world, K, pose, distortion) - observed
        error = np.hypot(delta[:, 0], delta[:, 1])
    if not np.isfinite(error).all():
        # A zero residual multiplier cannot suppress NaN in the subsequent least
        # squares objective. A completed stage-one fit should always be finite.
        raise ValueError("Non-finite stage-one point projection while computing consensus weights")
    return np.where(depth > 0., error, np.inf)


def _soft_weights(errors, original, threshold):
    weights = np.array(original, dtype=float, copy=True)
    if weights.shape != errors.shape or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Expected one finite nonnegative prior residual multiplier per observation")
    outside = errors > threshold
    weights[outside] *= np.sqrt(threshold / errors[outside])
    return weights


def _summary(error_rows, priors, adjusted, threshold):
    errors = np.concatenate(error_rows) if error_rows else np.empty(0)
    old = np.concatenate(priors) if priors else np.empty(0)
    new = np.concatenate(adjusted) if adjusted else np.empty(0)
    finite_active = errors[(old > 0) & np.isfinite(errors)]
    return dict(threshold_px=float(threshold), total=len(errors),
                active_before=int(np.count_nonzero(old)), active_after=int(np.count_nonzero(new)),
                downweighted=int(np.count_nonzero(new < old)),
                behind_camera=int(np.count_nonzero(~np.isfinite(errors) & (old > 0))),
                median_px=float(np.median(finite_active)) if len(finite_active) else None,
                p90_px=float(np.percentile(finite_active, 90)) if len(finite_active) else None,
                mass_before=float(old @ old), mass_after=float(new @ new))


def reweight_stage1_observations(saved, first, stage1, *, global_threshold_px=GLOBAL_THRESHOLD_1080P,
                                 sift_threshold_px=SIFT_THRESHOLD_1080P, global_reject_px=GLOBAL_REJECT_1080P,
                                 paint_marks=None, reviewed_corners=(), occlusion_masks=None):
    """Return a solver input with new point multipliers and a JSON-friendly audit.

    Thresholds are expressed at 1080 image rows. For a finite residual r > t the
    multiplier is sqrt(t/r), applied once to the original residual multiplier.
    Positions, point order, edge order and the first-stage weights are preserved.
    Both optical-neighbor and pitch-overlap matches use the same distorted,
    bidirectional unit-ray transfer as loss_func_offline; their original priors
    distinguish their contributions. No residual from the second fit is used.
    If freshly detected paint is supplied, fixed intersections above the hard
    threshold can receive zero weight when a visible incident stripe contradicts
    the detected pixel. Missing paint is inconclusive. Pass None for the hard
    threshold to retain soft weights only. Mask keys are source frame IDs.
    """
    kw = saved["estimate_kwargs"]
    thresholds = np.asarray([global_threshold_px, sift_threshold_px], dtype=float)
    if thresholds.shape != (2,) or not np.isfinite(thresholds).all() or np.any(thresholds <= 0):
        raise ValueError("Global and SIFT consensus thresholds must be finite and positive")
    resolution = kw["resolution"]
    scale = resolution[0] / 1080.
    global_cut, sift_cut = thresholds * scale
    if global_reject_px is not None and (
            not np.isfinite(global_reject_px) or global_reject_px < global_threshold_px):
        raise ValueError("Global rejection threshold must be finite and at least the global soft threshold")
    reject_cut = None if global_reject_px is None else float(global_reject_px * scale)
    cameras = list(zip(*first[:3], strict=True))
    if paint_marks is not None and len(paint_marks) != len(cameras):
        raise ValueError("Expected one set of detected paint markings per camera")
    reviewed = {(int(row["frame"]), int(row["key_id"])) for row in reviewed_corners}
    candidates = []
    gb = kw["gb_matching_dict"]
    global_errors, global_priors, global_weights = [], [], []
    weights = gb.get("observation_weights")
    if weights is not None and len(weights) != len(cameras):
        raise ValueError("Expected one global observation weight array per camera")
    for i, (nominal, ids, xy, camera) in enumerate(zip(gb["pts3d"], gb["kpidx"], gb["pts2d"],
                                                       cameras, strict=True)):
        world = global_world(nominal, ids, stage1["width_m"], stage1["length_m"])
        if len(world) and kw.get("enable_circle_point_correction", False):
            world = update_pts3d_for_curve_points(world, xy, ids, *camera)
        errors = _projection_error(world, xy, camera) if len(world) else np.empty(0)
        original = np.ones(len(errors)) if weights is None else np.asarray(weights[i])
        global_priors.append(original)
        global_errors.append(errors)
        effective = _soft_weights(errors, original, global_cut)
        if reject_cut is not None and paint_marks is not None:
            extreme = np.flatnonzero((original > 0) & np.isfinite(errors) & (errors > reject_cut))
            if len(extreme):
                fid = int(saved["frame_ids"][i])
                mask = None if occlusion_masks is None else occlusion_masks[fid]
                if mask is not None and np.shape(mask) != tuple(resolution):
                    raise ValueError(f"Occlusion mask shape differs from the resolution in frame {fid}")
                predicted = project(world[extreme], *camera)
                for row, uv in zip(extreme, predicted, strict=True):
                    kid = int(np.asarray(ids).reshape(-1)[row])
                    if (fid, kid) in reviewed:
                        reason, evidence = "reviewed", {}
                    elif not np.isclose(world[row, 2], 0., rtol=0., atol=1.e-6):
                        reason, evidence = "not_ground_intersection", {}
                    else:
                        reason, evidence = _corner_evidence(kid, np.asarray(xy[row]), uv, camera, resolution,
                                                           mask, paint_marks[i], scale)
                    if reason == "paint_conflict":
                        effective[row] = 0.
                    candidates.append(dict(frame_id=fid, row=int(row), key_id=kid, error_px=float(errors[row]),
                                           xy=np.asarray(xy[row]).tolist(), projected_xy=uv.tolist(),
                                           reason=reason, lines=evidence))
        global_weights.append(effective)

    graph = kw.get("loc_matching_dict") or {}
    weights = saved.get("loc_residual_weights")
    if weights is not None and weights.keys() != graph.keys():
        raise ValueError("Expected SIFT priors for exactly the installed edges")
    sift_errors, sift_priors, sift_weights = [], [], {}
    for edge, (p, q) in graph.items():
        i, j = edge
        if len(p) != len(q):
            raise ValueError(f"Unaligned SIFT observations on edge {edge}")
        errors = np.empty(0)
        if len(p):
            from_i, _ = unproject(p, *cameras[i], grounding=False)
            from_j, _ = unproject(q, *cameras[j], grounding=False)
            forward = _projection_error(from_i, q, cameras[j])
            reverse = _projection_error(from_j, p, cameras[i])
            errors = np.hypot(forward, reverse) / np.sqrt(2.)
        original = np.ones(len(errors)) if weights is None else np.asarray(weights[edge])
        sift_priors.append(original)
        sift_errors.append(errors)
        sift_weights[edge] = _soft_weights(errors, original, sift_cut)

    updated_kw = dict(kw, gb_matching_dict=dict(gb, observation_weights=global_weights))
    updated = dict(saved, estimate_kwargs=updated_kw, loc_residual_weights=sift_weights)
    report = {"global": _summary(global_errors, global_priors, global_weights, global_cut),
              "sift": _summary(sift_errors, sift_priors, list(sift_weights.values()), sift_cut)}
    report["global"].update(reject_threshold_px=reject_cut,
                            hard_rejected=sum(c["reason"] == "paint_conflict" for c in candidates),
                            candidates=candidates)
    return updated, report
