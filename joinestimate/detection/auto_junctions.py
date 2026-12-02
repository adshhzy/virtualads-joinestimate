"""Classify visible ground T/L junctions using native distorted image pixels."""

from dataclasses import dataclass

import cv2
import numpy as np

from ..geometry.pitch_geometry import STRAIGHT_JUNCTION_LINES
from ..geometry.projection import project


@dataclass
class _Arm:
    anchor: np.ndarray
    normal: np.ndarray
    tangent: np.ndarray
    points: np.ndarray
    strength: float
    span: float
    split: float

    def describe(self):
        return dict(
            inlier_count=len(self.points),
            median_contrast=self.strength,
            span_px=self.span,
            split_offset_px=self.split,
        )


def _profiles(rgb, blocked, centers, normal, search, scale):
    """Bilateral paint prominence and a subpixel centre on each transect."""
    offsets = np.arange(-search - 8, search + 8.25, 0.5) * scale
    xy = (centers[:, None, :] + offsets[None, :, None] * normal).astype(np.float32)
    colors = cv2.remap(rgb, xy, None, cv2.INTER_LINEAR).astype(np.float32)
    blank = cv2.remap(
        blocked,
        xy,
        None,
        cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=1,
    )
    white = cv2.GaussianBlur(colors.min(axis=2), (5, 1), 1.0)
    # Six pixels in the 1080p reference image encompasses a broadcast stripe
    # and still reads both grass flanks for a one- or two-pixel distant stripe.
    i = np.arange(16, len(offsets) - 16)
    lower, upper = i - 12, i + 12
    contrast = white[:, i] - np.maximum(white[:, lower], white[:, upper])
    grass = np.minimum(
        colors[:, :, 1] - colors[:, :, 0], colors[:, :, 1] - colors[:, :, 2]
    )
    valid = (
        (blank[:, i] == 0)
        & (blank[:, lower] == 0)
        & (blank[:, upper] == 0)
        & (grass[:, lower] >= 2.0)
        & (grass[:, upper] >= 2.0)
    )
    # A step at the grass edge cannot supply two locally darker grass sides.
    peaks = (white[:, i] >= white[:, i - 1]) & (white[:, i] > white[:, i + 1])
    rows, cols = np.where(valid & peaks & (contrast >= 8.0))
    center_i = i[cols]
    # Intensity-weighted centroid of the central 2.5 px. Avoid preferentially
    # choosing one side of a broad, flat-topped painted stripe.
    window = np.arange(-5, 6)
    values = white[rows[:, None], center_i[:, None] + window]
    base = np.maximum(white[rows, lower[cols]], white[rows, upper[cols]])
    weights = np.maximum(0.0, values - base[:, None])
    delta = (weights @ window) / np.maximum(weights.sum(axis=1), 1e-8)
    return rows, offsets[center_i] + 0.5 * scale * delta, contrast[rows, cols]


def _fit(rgb, blocked, seed, tangent, distances, scale, search):
    normal = np.array([-tangent[1], tangent[0]])
    rows, y, quality = _profiles(
        rgb, blocked, seed + distances[:, None] * tangent, normal, search, scale
    )
    if len(rows) < 6:
        return None
    x = distances[rows]
    # Coarse direction prior limits the vote to the semantic marking. Count
    # independent stations, capping the influence of very bright fragments.
    slopes = np.linspace(-0.12, 0.12, 9)
    bins = np.arange(-search - 5, search + 5, 1.5) * scale
    # Centre the accumulator on the *visible* stations. Especially for a
    # guide outside the field of view, slopes of the same physical stripe
    # otherwise have distant intercepts at the invisible guide.
    pivot = float(np.median(distances[np.unique(rows)]))
    intercepts = y[None, :] - slopes[:, None] * (x - pivot)
    votes = np.zeros((len(slopes), len(bins)))
    for j, offset in enumerate(intercepts):
        index = np.rint((offset - bins[0]) / (1.5 * scale)).astype(int)
        valid = (index >= 0) & (index < len(bins))
        station_votes = np.zeros((len(distances), len(bins)))
        np.maximum.at(
            station_votes,
            (rows[valid], index[valid]),
            np.minimum(quality[valid], 35.0) / 35.0 + 1.0,
        )
        votes[j] = station_votes.sum(axis=0)
    votes = cv2.GaussianBlur(votes, (3, 1), 0.75)
    j, k = np.unravel_index(votes.argmax(), votes.shape)
    slope, intercept = slopes[j], bins[k] - slopes[j] * pivot
    for width in (2.6, 1.7, 1.35):
        err = abs(y - (slope * x + intercept))
        chosen = np.flatnonzero(err < width * scale)
        if len(chosen) < 6:
            return None
        # At most one ridge from each transect.
        order = chosen[np.argsort(err[chosen])]
        picks = np.sort(order[np.unique(rows[order], return_index=True)[1]])
        if len(picks) < 6 or np.ptp(x[picks]) < 28 * scale:
            return None
        slope, intercept = np.polyfit(x[picks], y[picks], 1)
    ordered = picks[np.argsort(x[picks])]
    split = abs(
        np.polyfit(x[ordered[::2]], y[ordered[::2]], 1)[1]
        - np.polyfit(x[ordered[1::2]], y[ordered[1::2]], 1)[1]
    )
    strength = float(np.median(quality[picks]))
    if abs(slope) > 0.14 or split > 2.2 * scale or strength < 13:
        return None
    direction = tangent + slope * normal
    direction /= np.linalg.norm(direction)
    fitted_normal = np.array([-direction[1], direction[0]])
    points = seed + x[picks, None] * tangent + y[picks, None] * normal
    # For competing offset lines with similar support the local pixels cannot
    # identify the intended branch unambiguously.
    away = abs(bins - (intercept + slope * pivot)) > 7.0 * scale
    far_votes = np.max(votes, axis=0)[away]
    if len(far_votes) and far_votes.max() > 0.90 * votes.max():
        return None
    return _Arm(
        seed + intercept * normal,
        fitted_normal,
        direction,
        points,
        strength,
        float(np.ptp(x[picks])),
        float(split),
    )


def _junction_arms(labels, world, camera):
    world = np.asarray(world, dtype=float)
    loc = np.vstack([world, world + [0.5, 0, 0], world + [0, 0.5, 0]])
    pose = np.asarray(camera[1])
    depths = loc @ pose[2, :3] + pose[2, 3]
    if not np.isfinite(depths).all() or (depths <= 1e-6).any():
        return None
    uv = project(loc, *camera)
    tangents = uv[1:] - uv[0]
    sizes = np.linalg.norm(tangents, axis=1)
    if not np.isfinite(uv).all() or np.min(sizes) < 1e-5:
        return None
    horizontal = next(l for l in labels if l.endswith((" top", " bottom")))
    vertical = next(l for l in labels if l != horizontal)
    goal = vertical in ("Side line left", "Side line right")
    perimeter = horizontal.startswith("Side line")
    x = int(np.sign(world[0]))
    y = int(np.sign(world[1]))
    # Signs of physical rays point away from the corner and along actual paint.
    # Empty sign means this is the through-stripe of a T and both rays exist.
    sx = 0 if vertical == "Middle line" else -x if goal else x
    sy = 0 if (goal and not perimeter) else -y
    return uv[0], (
        (horizontal, tangents[0] / sizes[0], sx),
        (vertical, tangents[1] / sizes[1], sy),
    )


def _ray_reading(rgb, blocked, crossing, direction, normal, scale):
    """Check paint immediately inside/outside the inferred endpoint."""
    d = np.array([7.0, 10.0, 13.0, 16.0, 20.0]) * scale
    centers = crossing + d[:, None] * direction
    rows, y, q = _profiles(rgb, blocked, centers, normal, 4, scale)
    evidence = np.zeros(len(d))
    good = abs(y) <= 2.0 * scale
    np.maximum.at(evidence, rows[good], q[good])
    return evidence


def _topology(rgb, blocked, q, arms, specs, scale):
    stats = {}
    for arm, (label, _, sign) in zip(arms, specs):
        ray = arm.tangent * (sign or 1)
        inside = _ray_reading(rgb, blocked, q, ray, arm.normal, scale)
        outside = _ray_reading(rgb, blocked, q, -ray, arm.normal, scale)
        before = float(np.median(outside))
        after = float(np.median(inside))
        close = float(np.min(np.linalg.norm(arm.points - q, axis=1)))
        stats[label] = dict(
            inside_contrast=after,
            reverse_contrast=before,
            nearest_support_px=close,
            terminating=bool(sign),
        )
        if arm.strength < 17.0 or close > 42.0 * scale or after < 12.0:
            return False, "weak_junction_branch", stats
        if not sign and before < 12.0:
            return False, "through_stripe_unconfirmed", stats
        if sign:
            # Verify the supposed continuation on unmasked *visible* pixels.
            # Occlusion cannot prove that this stripe terminates.
            outward = q - np.array([7.0, 10.0, 13.0, 16.0, 20.0])[:, None] * scale * ray
            ix = np.rint(outward).astype(int)
            h, w = blocked.shape
            ok = (ix[:, 0] >= 0) & (ix[:, 0] < w) & (ix[:, 1] >= 0) & (ix[:, 1] < h)
            ok[ok] = blocked[ix[ok, 1], ix[ok, 0]] == 0
            if ok.sum() < 4:
                return False, "endpoint_occluded", stats
            if (
                before >= max(10.0, 0.53 * after)
                or sum(outside >= 0.65 * max(12.0, after)) >= 3
            ):
                return False, "stripe_continues_past_candidate", stats
    return True, "two_verified_branches", stats


def _cross(arms):
    normals = np.array([a.normal for a in arms])
    if abs(np.linalg.det(normals)) < 0.24:
        return None
    return np.linalg.solve(normals, [a.normal @ a.anchor for a in arms])


def _outside_distance(q, w, h):
    return float(max(0.0, -q[0], q[0] - (w - 1), -q[1], q[1] - (h - 1)))


def _near_edge_drop(rgb, blocked, model, xy, specs, scale):
    h, w = blocked.shape
    outside = _outside_distance(model, w, h)
    if outside < 8 * scale or outside > 160 * scale:
        return None
    if np.min([xy[0], xy[1], w - 1 - xy[0], h - 1 - xy[1]]) > 40 * scale:
        return None
    arms = []
    for _, direction, sign in specs:
        # The guide may be outside. Measure only actual in-image paint, far
        # enough from the crop boundary to see independent grass flanks.
        d = np.arange(8, 350, 4.0) * scale
        distances = d * sign if sign else np.r_[-d[::-1], d]
        arm = _fit(rgb, blocked, model, direction, distances, scale, 22)
        if arm is None or arm.span < 85 * scale or arm.strength < 15.0:
            return None
        arms.append(arm)
    q = _cross(arms)
    if q is None or not (12 * scale < _outside_distance(q, w, h) < 165 * scale):
        return None
    if np.linalg.norm(q - model) > 60 * scale:
        return None
    axis = int(np.argmax([max(-q[0], q[0] - w + 1), max(-q[1], q[1] - h + 1)]))
    edge = 0 if q[axis] < 0 else (w - 1, h - 1)[axis]
    if 0 <= model[axis] < (w, h)[axis]:
        return None
    border_values = []
    nearby = []
    for arm in arms:
        if abs(arm.tangent[axis]) < 0.22:
            return None
        endpoint = (
            arm.anchor + (edge - arm.anchor[axis]) / arm.tangent[axis] * arm.tangent
        )
        if not (3 * scale < endpoint[1 - axis] < (h, w)[axis] - 1 - 3 * scale):
            return None
        d = np.linalg.norm(arm.points - endpoint, axis=1)
        if d.min() > 27 * scale:
            return None
        border_values.append(endpoint[1 - axis])
        pts = arm.points[np.argsort(d)[: max(6, len(d) // 2)]]
        if np.ptp(pts[:, axis]) < 35 * scale:
            return None
        line = cv2.fitLine(pts.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        n = np.array([-line[1], line[0]])
        nearby.append(_Arm(line[2:], n, line[:2], pts, 0, 0, 0))
    short_q = _cross(nearby)
    separation = float(abs(border_values[1] - border_values[0]))
    if (
        short_q is None
        or np.linalg.norm(short_q - q) > 12 * scale
        or separation < 10 * scale
    ):
        return None
    return arms, dict(
        crossing_xy=q.tolist(),
        edge_separation_px=separation,
        short_span_crossing_xy=short_q.tolist(),
    )


def _measure(rgb, blocked, kid, xy, world, camera, scale):
    labels = STRAIGHT_JUNCTION_LINES[kid]
    row = dict(
        kid=kid,
        action="keep",
        reason="no_reliable_arm",
        u=None,
        v=None,
        nx=None,
        ny=None,
        line="|".join(labels),
        support={},
        evidence={},
    )
    h, w = blocked.shape
    if not np.isfinite(xy).all() or not (0 <= xy[0] < w and 0 <= xy[1] < h):
        row["reason"] = "network_outside"
        return row
    geo = _junction_arms(labels, world, camera)
    if geo is None:
        row["reason"] = "degenerate_projection"
        return row
    model, specs = geo
    row["evidence"]["stage1_xy"] = model.tolist()
    if blocked[min(h - 1, round(xy[1])), min(w - 1, round(xy[0]))]:
        row["reason"] = "network_masked"
        return row
    edge_result = _near_edge_drop(rgb, blocked, model, xy, specs, scale)
    if edge_result is not None:
        arms, evidence = edge_result
        row.update(action="drop", reason="two_paints_diverge_at_border")
        row["evidence"].update(evidence)
        row["support"] = {s[0]: a.points.round(3).tolist() for s, a in zip(specs, arms)}
        return row
    seeds = [xy]
    discrepancy = np.linalg.norm(model - xy)
    if 10 * scale < discrepancy < 150 * scale:
        seeds.append(model)
    singles = []
    double_candidates = []
    failure = None
    for seed in seeds:
        arms = []
        for label, tangent, sign in specs:
            d = np.arange(8.0, 107.0, 4.5) * scale
            offsets = sign * d if sign else np.r_[-d[::-1], d]
            arm = _fit(rgb, blocked, seed, tangent, offsets, scale, 20)
            arms.append(arm)
            if arm is not None:
                signed = float((xy - arm.anchor) @ arm.normal)
                # Require reasonable extrapolation to the tangent coordinate
                # of the network point for the local distorted-line model.
                foot = xy - signed * arm.normal
                dist = float(np.min(np.linalg.norm(arm.points - foot, axis=1)))
                if abs(signed) < 40 * scale and dist < 75 * scale:
                    singles.append(
                        (
                            arm.strength
                            * min(1.0, arm.span / (70 * scale))
                            / (
                                1.0 + 0.003 * abs(signed) / scale + 0.004 * dist / scale
                            ),
                            label,
                            arm,
                            foot,
                        )
                    )
        if any(a is None for a in arms):
            continue
        q = _cross(arms)
        if (
            q is None
            or np.linalg.norm(q - seed) > 48 * scale
            or _outside_distance(q, w, h) > 0
        ):
            continue
        ix = np.rint(q).astype(int)
        if blocked[ix[1], ix[0]]:
            continue
        good, reason, stats = _topology(rgb, blocked, q, arms, specs, scale)
        if good:
            double_candidates.append((q, arms, stats))
        else:
            failure = dict(reason=reason, crossing_xy=q.tolist(), topology=stats)
    if double_candidates:
        q, arms, stats = double_candidates[0]
        if all(
            np.linalg.norm(other - q) < 4 * scale
            for other, _, _ in double_candidates[1:]
        ):
            row.update(
                action="intersection",
                reason="two_verified_branches",
                u=float(q[0]),
                v=float(q[1]),
            )
            row["support"] = {
                s[0]: a.points.round(3).tolist() for s, a in zip(specs, arms)
            }
            row["evidence"].update(
                topology=stats, arms={s[0]: a.describe() for s, a in zip(specs, arms)}
            )
            return row
        failure = dict(reason="competing_intersections")
    if failure:
        row["evidence"]["rejected_intersection"] = failure
    if singles:
        _, label, arm, foot = max(singles, key=lambda s: s[0])
        row.update(
            action="normal",
            reason="verified_single_direction",
            line=label,
            u=float(foot[0]),
            v=float(foot[1]),
            nx=float(arm.normal[0]),
            ny=float(arm.normal[1]),
        )
        row["support"] = {label: arm.points.round(3).tolist()}
        row["evidence"]["arms"] = {label: arm.describe()}
    return row


def detect_junctions(rgb, mask, ids, observed_xy, world_xyz, camera):
    """Classify straight ground keypoints from one native RGB frame in memory.

    World coordinates and K/w2c/distortion are from the same stage-one solution.
    Results follow input order. Other landmarks never enter the classifier.
    A normal is measured in distorted pixel coordinates; only its component
    may enter stage two. All nonzero mask values exclude foreground and labels.
    """
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected a native uint8 RGB frame")
    ids = np.asarray(ids).reshape(-1)
    points = np.asarray(observed_xy, dtype=float).reshape(-1, 2)
    world = np.asarray(world_xyz, dtype=float).reshape(-1, 3)
    if not len(ids) == len(points) == len(world):
        raise ValueError("Expected one pixel and one world point per keypoint ID")
    scale = rgb.shape[0] / 1080.0
    if mask is not None and np.shape(mask) != rgb.shape[:2]:
        raise ValueError("Expected a native-resolution occlusion mask")
    if mask is None:
        blocked = np.zeros(rgb.shape[:2], np.uint8)
    else:
        margin = max(1, round(8 * scale))
        kernel = np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)
        blocked = cv2.dilate((np.asarray(mask) != 0).astype(np.uint8), kernel)
    return [
        dict(row=i, **_measure(rgb, blocked, int(k), p, w, camera, scale))
        for i, (k, p, w) in enumerate(zip(ids, points, world, strict=True))
        if int(k) in STRAIGHT_JUNCTION_LINES
    ]
