"""Match distributed SIFT on visible pitch areas, including partially overlapping PTZ views."""
from itertools import combinations
from math import isqrt

import cv2
import networkx as nx
import numpy as np
import torch
from tqdm import tqdm

from ..geometry.projection import project, undistort_2d_points, unproject
from .match_frames import camera_gate, camera_neighbor_pairs, feature_type, saved_features, warp_error
from .sift_occlusions import clean_match_records, occlusion_mask, valid_points


GRID = np.array([8, 6])


def sift_to_rootsift(descriptors, eps=1e-6):
    """Use LightGlue's L1, square-root and L2 normalization on raw SIFT histograms."""
    normalized = torch.nn.functional.normalize(descriptors, p=1, dim=-1, eps=eps)
    return torch.nn.functional.normalize(normalized.clamp_min(eps).sqrt(), p=2, dim=-1, eps=eps)


def cells(points, size):
    ij = np.clip((points / size * GRID).astype(int), 0, GRID - 1)
    return ij[:, 0] + GRID[0] * ij[:, 1]


def image_size(frame):
    stored = frame.get("loc_feats", frame.get("loc_feat"))
    return torch.as_tensor(stored["image_size"], device="cpu").numpy().reshape(2)


def visible_pitch_mask(frame, shape, *, length_m=105., width_m=68.):
    """Rasterize the field of play with the same camera and grid as keypoint filtering."""
    h, w = shape
    x, y = np.meshgrid(np.arange(0, w, 8) + 3.5, np.arange(0, h, 8) + 3.5)
    xy = np.stack([x.ravel(), y.ravel()], axis=1)
    world, front = unproject(xy, frame["K"], frame["w2c"], frame["dist_coeffs"], grounding=True)
    inside = front & (np.abs(world[:, :2]) <= [length_m / 2, width_m / 2]).all(axis=1)
    return cv2.resize(inside.reshape(x.shape).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)


def _pitch_pixel_centers(points, frame, half_size):
    ground, front = unproject(points, frame["K"], frame["w2c"], frame["dist_coeffs"], grounding=True)
    return front & (np.abs(ground[:, :2]) <= half_size).all(axis=1)


def _inverse_pitch_mask(frame, shape, half_size):
    """Evaluate native pixel centers directly when the forward polygon is ambiguous."""
    height, width = shape
    mask = np.empty(shape, dtype=bool)
    x = np.arange(width, dtype=np.float32)
    for top in range(0, height, 64):
        bottom = min(top + 64, height)
        y = np.arange(top, bottom, dtype=np.float32)
        points = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
        mask[top:bottom] = _pitch_pixel_centers(points, frame, half_size).reshape(-1, width)
    return mask


def _pitch_camera(frame, length_m, width_m):
    half_size = .5 * np.asarray([length_m, width_m], dtype=np.float64)
    if not np.isfinite(half_size).all() or np.min(half_size) <= 0:
        raise ValueError("Pitch length and width must be finite and positive")
    K = np.asarray(frame["K"], dtype=np.float64)
    pose = np.asarray(frame["w2c"], dtype=np.float64)
    coeffs = frame["dist_coeffs"]
    if coeffs is not None:
        coeffs = np.asarray(coeffs, dtype=np.float64)
        if coeffs.ndim != 1 or len(coeffs) > 5 or not np.isfinite(coeffs).all():
            raise ValueError("Expected up to five finite OpenCV distortion coefficients")
    if (K.shape != (3, 3) or pose.shape != (4, 4) or not np.isfinite(K).all()
            or not np.isfinite(pose).all() or min(K[0, 0], K[1, 1]) <= 0):
        raise ValueError("Expected finite K, w2c and up to five OpenCV distortion coefficients")
    return dict(K=K, w2c=pose, dist_coeffs=coeffs), half_size


def _pitch_corners(low, high):
    return np.array([low, [high[0], low[1]], high, [low[0], high[1]]])


def _projected_pitch_path(frame, shape, corners, *, chord_px, center_probes):
    """Clip in the ideal image and return a checked distorted contour, or None on ambiguity."""
    height, width = shape
    K, pose, coeffs = frame["K"], frame["w2c"], frame["dist_coeffs"]
    camera = corners @ pose[:3, :2].T + pose[:3, 3]
    if camera[:, 2].max() <= 0:
        return np.empty((0, 2), dtype=np.int32), None
    if camera[:, 2].min() <= 1e-6:
        return None, None
    # Work in the ideal image first. This avoids projecting very distant parts of
    # a sideline through a lens polynomial outside its calibrated field of view.
    plane = camera[:, :2] / camera[:, 2, None]
    ideal_ends = plane * np.array([K[0, 0], K[1, 1]]) + K[:2, 2]
    grid = np.stack(np.meshgrid(np.linspace(0, width - 1, 17), np.linspace(0, height - 1, 17)), axis=-1)
    pixels = grid.reshape(-1, 2)
    if center_probes:
        pixels = np.rint(pixels)
    ideal_grid = undistort_2d_points(pixels, K, coeffs)
    focal = np.array([K[0, 0], K[1, 1]])

    def distort(ideal):
        rays = np.column_stack(((ideal - K[:2, 2]) / focal, np.ones(len(ideal))))
        return project(rays, K, np.eye(4), coeffs)

    roundtrip = distort(ideal_grid)
    if not np.isfinite(roundtrip).all() or np.max(np.abs(roundtrip - pixels)) > .5:
        return None, None
    lo = ideal_grid.min(axis=0) - 16
    hi = ideal_grid.max(axis=0) + 16
    view_box = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]], dtype=np.float32)
    area, clip = cv2.intersectConvexConvex(ideal_ends.astype(np.float32), view_box)
    if clip is None or area <= 0:
        return None, None
    vertices = clip.reshape(-1, 2).astype(np.float64)
    if not np.isfinite(vertices).all() or (vertices < lo - .5).any() or (vertices > hi + .5).any():
        return None, None
    # Straight lines in the ideal image are curves in the original frame.
    # Keep each chord short before radial/tangential distortion.
    edges = np.roll(vertices, -1, axis=0) - vertices
    steps = np.maximum(1, np.ceil(np.linalg.norm(edges, axis=1) / chord_px).astype(int))
    samples = np.concatenate([v + e * (np.arange(n) / n)[:, None] for v, e, n in zip(vertices, edges, steps)])
    projected = distort(samples)
    if not np.isfinite(projected).all() or np.max(np.abs(projected)) > 1.e6:
        return None, None
    on_guard = (np.isclose(samples, lo, atol=1e-3, rtol=0) |
                np.isclose(samples, hi, atol=1e-3, rtol=0)).any(axis=1)
    near_image = ((projected >= -2.) & (projected <= [width + 1, height + 1])).all(axis=1)
    if (on_guard & near_image).any():
        return None, None
    if near_image.any():
        back = undistort_2d_points(projected[near_image], K, coeffs)
        if not np.isfinite(back).all() or np.max(np.abs(back - samples[near_image])) > .75:
            return None, None
    return np.rint(projected * 16).astype(np.int32), pixels


def projected_pitch_mask(frame, shape, *, length_m=105.0, width_m=68.0):
    """Rasterize the visible distorted pitch; True means the native pixel center is in play."""
    frame, half_size = _pitch_camera(frame, length_m, width_m)
    path, pixels = _projected_pitch_path(frame, shape, _pitch_corners(-half_size, half_size),
                                         chord_px=8, center_probes=True)
    if path is None:
        return _inverse_pitch_mask(frame, shape, half_size)
    if not len(path):
        return np.zeros(shape, dtype=bool)
    result = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(result, [path], 1, shift=4)
    # OpenCV fill includes polygon boundary pixels. Re-evaluate their centers
    # with the same inverse lens model used for native feature validity.
    rim = np.zeros_like(result)
    cv2.polylines(rim, [path], True, 1, thickness=5, shift=4)
    boundary = cv2.findNonZero(rim)
    if boundary is not None:
        points = boundary.reshape(-1, 2)
        result[points[:, 1], points[:, 0]] = _pitch_pixel_centers(points.astype(np.float32), frame, half_size)
    probes = pixels.astype(np.int32)
    if not np.array_equal(result[probes[:, 1], probes[:, 0]], _pitch_pixel_centers(pixels, frame, half_size)):
        return _inverse_pitch_mask(frame, shape, half_size)
    return result.view(bool)


def _pitch_edge_padding(frame, shape, half_size, radius):
    """Convert a native image-normal step to metres separately on each visible side."""
    height, width = shape
    count = 96
    side = np.repeat(np.arange(4), count)
    axis = side // 2                      # xmin, xmax, ymin, ymax
    sign = 2 * (side % 2) - 1
    idx = np.arange(len(side))
    t = 2 * (np.arange(count) + .5) / count - 1
    world = np.zeros((len(side), 3))
    world[idx, axis] = sign * half_size[axis]
    world[idx, 1-axis] = np.tile(t, 4) * half_size[1-axis]
    pose = frame["w2c"]
    # A pitch crossing the camera plane needs a clipped ground-intersection test.
    corners = _pitch_corners(-half_size, half_size)
    if (corners @ pose[2, :2] + pose[2, 3] <= 1e-6).any():
        return None
    image = project(world, **frame)
    native = ((image >= 0) & (image <= [width-1, height-1])).all(axis=1)
    if not native.any():
        return None
    world, image, side = world[native], image[native], side[native]
    axis, sign = axis[native], sign[native]
    idx = np.arange(len(side))
    ground, front = unproject(image, **frame, grounding=True)
    if not (front & (np.linalg.norm(ground[:, :2] - world[:, :2], axis=1) < .05)).all():
        # An extrapolated distortion polynomial can fold an invisible field edge into the image.
        return None
    step = np.zeros_like(world)
    step[idx, 1-axis] = .01
    tangent = project(world+step, **frame) - project(world-step, **frame)
    normals = tangent[:, [1, 0]] * [-1., 1.]
    norms = np.linalg.norm(normals, axis=1)
    if not np.all(norms > 1e-10):
        return None
    normals /= norms[:, None]
    step[:] = 0
    step[idx, axis] = .01 * sign
    outward = project(world+step, **frame) - image
    normals *= np.sign(np.sum(normals*outward, axis=1))[:, None]

    # Distinguish a real, at least one-pixel-wide piece of boundary from a field
    # that only intersects the continuous image, outside every native pixel center.
    limit = [width-1, height-1]
    witness = np.clip(np.rint(image - 2*normals), 0, limit)
    if not _pitch_pixel_centers(witness[::max(1, len(witness)//16)], frame, half_size).any():
        return None
    target = image + radius*normals
    ground, front = unproject(target, **frame, grounding=True)
    offsets = (ground[idx, axis] - world[idx, axis]) * sign
    if not (front & np.isfinite(offsets) & (offsets > 0) & (offsets < 2 * max(half_size))).all():
        return None
    common = np.median(offsets)
    return np.array([np.median(offsets[side==i]) if np.any(side==i) else common for i in range(4)])


def projected_pitch_context_mask(frame, shape, *, length_m=105.0, width_m=68.0, margin_px=32):
    """Approximate a native-pixel texture margin by projecting an enlarged ground template.

    True retains input texture. Feature eligibility uses the original pitch dimensions.
    A missing visible boundary or an ambiguous lens projection uses exact pixel padding.
    """
    radius = _pitch_margin_radius(margin_px)
    if len(shape) != 2 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
                              or v <= 0 for v in shape):
        raise ValueError("Expected a positive native (height, width) shape")
    frame, half_size = _pitch_camera(frame, length_m, width_m)
    if 2 < radius < max(shape):
        padding = _pitch_edge_padding(frame, shape, half_size, radius)
        if padding is not None:
            corners = _pitch_corners(-half_size-padding[::2], half_size+padding[1::2])
            path, _ = _projected_pitch_path(frame, shape, corners, chord_px=16, center_probes=False)
            if path is not None and len(path):
                context = np.zeros(shape, dtype=np.uint8)
                cv2.fillPoly(context, [path], 1, shift=4)
                return context.view(bool)
    field = projected_pitch_mask(frame, shape, length_m=length_m, width_m=width_m)
    return pitch_context_mask(field, radius)


def _expand_pitch_scanlines(field, radius):
    """Expand connected single-span rows by a Euclidean disk, or defer on other shapes."""
    height, width = field.shape
    left = np.argmax(field, axis=1)
    right = width - 1 - np.argmax(field[:, ::-1], axis=1)
    occupied = np.flatnonzero(field[np.arange(height), left])
    top, bottom = occupied[0], occupied[-1]  # pitch_context_mask handles empty masks
    # All contributing intervals must touch in adjacent rows to take their union
    # using only its outer endpoints. Reject holes and disconnected patches.
    if (bottom - top + 1 != len(occupied) or
            (right[occupied] - left[occupied] + 1).sum() != cv2.countNonZero(field.view(np.uint8)) or
            np.any(left[top+1:bottom+1] > right[top:bottom] + 1) or
            np.any(right[top+1:bottom+1] + 1 < left[top:bottom])):
        return None
    left[:top] = left[bottom+1:] = width + radius
    right[:top] = right[bottom+1:] = -radius - 1
    lo, hi = left - radius, right + radius
    for dy in range(1, min(radius + 1, height)):
        dx = isqrt(radius * radius - dy * dy)
        a, b = left - dx, right + dx
        np.minimum(lo[dy:], a[:-dy], out=lo[dy:])
        np.minimum(lo[:-dy], a[dy:], out=lo[:-dy])
        np.maximum(hi[dy:], b[:-dy], out=hi[dy:])
        np.maximum(hi[:-dy], b[dy:], out=hi[:-dy])
    result = np.zeros_like(field)
    for row, start, stop in zip(result, lo.clip(0, width).tolist(), (hi + 1).clip(0, width).tolist()):
        row[start:stop] = True
    return result


def _pitch_margin_radius(margin_px):
    if isinstance(margin_px, (bool, np.bool_)) or not isinstance(margin_px, (int, np.integer)) or margin_px < 0:
        raise ValueError("pitch_margin_px must be a nonnegative integer in native pixels")
    return int(margin_px)


def pitch_context_mask(field, margin_px):
    """Keep original texture up to margin_px from a visible pitch pixel for extraction."""
    radius = _pitch_margin_radius(margin_px)
    if radius == 0 or not field.any() or field.all():
        return field
    h, w = field.shape
    if radius * radius >= (h - 1) ** 2 + (w - 1) ** 2:
        return np.ones_like(field)
    if radius <= 64:
        result = _expand_pitch_scanlines(field, radius)
        if result is not None:
            return result
        result = _expand_pitch_scanlines(np.ascontiguousarray(field.T), radius)
        if result is not None:
            return np.ascontiguousarray(result.T)
    # Irregular high-resolution rasters or wide margins are cheaper in one pass.
    distance = cv2.distanceTransform((~field).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return distance <= radius


def stroked_pitch_context_mask(field, margin_px):
    """Approximate a native-pixel texture margin around the already visible pitch raster."""
    radius = _pitch_margin_radius(margin_px)
    # Wide strokes are expensive and OpenCV limits line thickness. The exact
    # distance implementation also handles radii larger than the image diagonal.
    if radius > 64:
        return pitch_context_mask(field, radius)
    raster = field.view(np.uint8)
    if radius == 0 or cv2.countNonZero(raster) in (0, field.size):
        return field
    # RETR_LIST includes interior holes and all disconnected pitch fragments.
    # LINE_8 keeps the result binary. OpenCV rounds diagonal strokes to pixels.
    contours, _ = cv2.findContours(raster, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    result = raster.copy()
    cv2.drawContours(result, contours, -1, 1, thickness=2 * radius, lineType=cv2.LINE_8)
    return result.view(bool)


def grass_or_white_support(image):
    """Original-photo color and neighborhood checks for accepting keypoint centers."""
    b, g, r = cv2.split(image)
    # Each threshold uses the nonnegative side of a uint8 saturating subtraction.
    grass = (cv2.subtract(g, b) >= 12) & (cv2.subtract(r, g) <= 3) & (cv2.subtract(r, b) >= 5)
    darkest = cv2.min(cv2.min(b, g), r)
    brightest = cv2.max(cv2.max(b, g), r)
    white = (darkest >= 110) & (brightest - darkest < 35)
    # 625 is ceil(.65 * 31**2). Count the same reflected-border neighborhood.
    neighbors = cv2.boxFilter(grass.view(np.uint8), cv2.CV_16U, (31, 31), normalize=False)
    return (neighbors >= 625) & (grass | white)


def pitch_mask(frame, image, blocked=None):
    """Ground intersection, grass neighborhood, player boxes and broadcast graphics."""
    eligible = visible_pitch_mask(frame, image.shape[:2]) & grass_or_white_support(image)
    if blocked is None:
        blocked = occlusion_mask(frame)
    if blocked.shape != image.shape[:2]:
        raise ValueError("SIFT occlusion mask must match the native frame.")
    return (eligible & ~blocked).astype(np.uint8)


def feature_pool(frame, image, device, quota=30, blocked=None, *, supplement=True, eligible_mask=None):
    """Re-evaluate original peripheral descriptors and fill only underpopulated pitch cells."""
    mask = pitch_mask(frame, image, blocked) if eligible_mask is None else eligible_mask
    h, w = mask.shape
    size = np.array([w, h])
    stored = frame.get("loc_feats", frame.get("loc_feat"))
    # The saved mask includes a central crop. All recovered descriptors must pass
    # normal validity checks and the new photographic and field-of-play mask.
    full = {k: v for k, v in stored.items() if k != "local_features_mask"}
    full = saved_features({**frame, "loc_feats": full}, "cpu")
    if not np.array_equal(full["image_size"][0].numpy(), size):
        raise ValueError(f"Frame {frame['index']}: PNG size differs from cached keypoints")
    cache = {k: v[0].numpy() for k, v in full.items() if k != "image_size"}
    xy = cache["keypoints"]
    ix, iy = np.clip(np.rint(xy).astype(int), 0, size - 1).T
    cache_valid = mask[iy, ix] != 0
    cache = {k: v[cache_valid] for k, v in cache.items()}
    # Some exports hold the integer-scale OpenCV histogram (L2 norm ~512).
    # LightGlue expects RootSIFT, as supplied by the normal unit-norm cache.
    is_sift = feature_type(stored) == "sift"
    if is_sift:
        descriptors = torch.from_numpy(cache["descriptors"])
        raw = (descriptors.norm(dim=1) > 2) & (descriptors.amin(dim=1) >= 0)
        if raw.any():
            descriptors[raw] = sift_to_rootsift(descriptors[raw])
    xy = cache["keypoints"]
    cached_cells = cells(xy, size)
    cached = []
    for ci in np.unique(cached_cells):
        indices = np.where(cached_cells == ci)[0]
        # Maintain cached point order, remove multiple orientations at one pixel.
        _, first = np.unique(np.rint(xy[indices]), axis=0, return_index=True)
        indices = indices[np.sort(first)]
        cached.extend(indices[:quota].tolist())
    cache = {k: v[cached] for k, v in cache.items()}
    xy = cache["keypoints"]
    counts = np.bincount(cells(xy, size), minlength=GRID.prod())
    eligible = cv2.resize(mask.astype(np.float32), tuple(GRID), interpolation=cv2.INTER_AREA).ravel() >= .10
    sparse = eligible & (counts < quota)
    n_cache = len(xy)
    if supplement and is_sift and sparse.any():
        # Detect on the original image. Masking only the detector keeps true
        # pixel intensities around the measured keypoint for its descriptor.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        detector = cv2.SIFT_create(contrastThreshold=.015, nOctaveLayers=4)
        keypoints = detector.detect(gray, (mask * 255).astype(np.uint8))
        points = np.array([k.pt for k in keypoints], dtype=np.float32).reshape(-1, 2)
        native_cells = cells(points, size)
        valid_native = valid_points(points, mask == 0)
        # Reserve every cached endpoint and avoid co-located descriptors.
        proximity = np.zeros_like(mask)
        for pt in np.rint(xy).astype(int):
            cv2.circle(proximity, tuple(pt), 5, 1, -1)
        chosen = []
        for k in sorted(range(len(keypoints)), key=lambda i: -keypoints[i].response):
            ci = native_cells[k]
            if valid_native[k] and sparse[ci] and counts[ci] < quota:
                x, y = np.clip(np.rint(points[k]).astype(int), 0, size-1)
                if not proximity[y, x]:
                    chosen.append(keypoints[k])
                    counts[ci] += 1
                    cv2.circle(proximity, (x, y), 5, 1, -1)
        if chosen:
            chosen, desc = detector.compute(gray, chosen)
            fresh = dict(keypoints=np.array([k.pt for k in chosen]), scales=np.array([k.size for k in chosen]),
                         oris=np.deg2rad([k.angle for k in chosen]),
                         descriptors=sift_to_rootsift(torch.from_numpy(desc)).numpy())
            cache = {k: np.concatenate([v, fresh[k]]).astype(np.float32) for k, v in cache.items()}
    features = {k: torch.as_tensor(v, device=device, dtype=torch.float32)[None].contiguous() for k, v in cache.items()}
    features["image_size"] = full["image_size"].to(device)
    origin = np.arange(len(cache["keypoints"])) >= n_cache
    stats = dict(frame_id=int(frame["index"]), original_eligible=len(cached_cells), cached=n_cache,
                 supplemented=int(origin.sum()), eligible_cells=int(eligible.sum()),
                 sparse_cells_before=int(sparse.sum()), covered_after=int((eligible & (counts > 0)).sum()))
    return features, origin, stats


def footprints(frames):
    # Equal-ground-area samples avoid image foreshortening bias. Only front-facing
    # samples within both distorted frame bounds count as visible pitch.
    x, y = np.meshgrid(np.arange(-52., 53.), np.arange(-33.5, 34.))
    world = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    masks = []
    for f in frames:
        size = image_size(f)
        xy = project(world, f["K"], f["w2c"], f["dist_coeffs"])
        masks.append(((world @ f["w2c"][2, :3] + f["w2c"][2, 3]) > 0) & ((xy >= 0) & (xy < size)).all(1))
    return masks


def overlap_pairs(frames):
    masks = footprints(frames)
    ids = [int(f["index"]) for f in frames]
    info, chosen = {}, set()
    for i0, j0 in combinations(range(len(frames)), 2):
        i, j = (i0, j0) if ids[i0] < ids[j0] else (j0, i0)
        axes = [frames[k]["w2c"][2, :3] for k in (i, j)]
        angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(*axes)), np.dot(*axes)))
        common = int((masks[i] & masks[j]).sum())
        a, b = (common / max(1, int(masks[k].sum())) for k in (i, j))
        info[i, j] = dict(look_angle_deg=float(angle), field_overlap_i=a, field_overlap_j=b,
                          field_iou=common / max(1, int((masks[i] | masks[j]).sum())),
                          partial=bool(min(a, b) >= .10 and max(a, b) <= .90 and angle >= 3.))
    for i, j, _ in camera_neighbor_pairs(frames, 3, 5.):
        chosen.add((i, j))
    for k in range(len(frames)):
        incident = [edge for edge, d in info.items() if k in edge and d["partial"]]
        # Several amounts of shared turf, in both directions of pan; retain a
        # second candidate per band in case players or weak texture spoil one.
        for direction in (-1, 1):
            side = [e for e in incident if direction * (frames[e[0]+e[1]-k]["pan_deg"] - frames[k]["pan_deg"]) >= 0]
            for target in (.25, .48, .67):
                by_overlap = sorted(side, key=lambda e: (abs(info[e]["field_iou"] - target), ids[e[0]], ids[e[1]]))
                chosen.update(by_overlap[:2])
    return [(i, j, info[i, j]) for i, j in sorted(chosen, key=lambda e: (ids[e[0]], ids[e[1]]))], info


def balanced_inliers(xy0, xy1, scores, size0, size1, max_points):
    ids0, ids1 = cells(xy0, size0), cells(xy1, size1)
    counts0, counts1 = np.zeros(GRID.prod(), int), np.zeros(GRID.prod(), int)
    active = np.ones(len(scores), bool)
    kept = []
    while active.any() and len(kept) < max_points:
        # Prefer the worst-covered of the TWO endpoints, using confidence on ties.
        penalty = np.maximum(counts0[ids0], counts1[ids1]) + .25*(counts0[ids0]+counts1[ids1])
        idx = int(np.argmax(np.where(active, -penalty + .1*scores, -np.inf)))
        kept.append(idx)
        counts0[ids0[idx]] += 1
        counts1[ids1[idx]] += 1
        active &= ((np.linalg.norm(xy0-xy0[idx], axis=1) >= 8.) &
                   (np.linalg.norm(xy1-xy1[idx], axis=1) >= 8.))
    return np.array(kept, dtype=int)


def verify_pair(first, second, xy0, xy1, scores, max_points, threshold, prior):
    if len(scores) < 10:
        return None
    p0, p1 = [undistort_2d_points(xy, f["K"], f["dist_coeffs"]) for xy, f in [(xy0, first), (xy1, second)]]
    valid = np.flatnonzero(camera_gate(first, second, p0, p1, prior))
    if len(valid) < 10:
        return None
    H, inliers = cv2.findHomography(p0[valid], p1[valid], cv2.USAC_MAGSAC, threshold, maxIters=5000, confidence=.999)
    if H is None or inliers is None or np.linalg.matrix_rank(H) != 3:
        return None
    error = np.maximum(warp_error(H, p0[valid], p1[valid]), warp_error(np.linalg.inv(H), p1[valid], p0[valid]))
    valid = valid[(inliers.ravel() != 0) & (error <= threshold)]
    sizes = [image_size(f) for f in (first, second)]
    kept = valid[balanced_inliers(xy0[valid], xy1[valid], scores[valid], *sizes, max_points)]
    if len(kept) < 10:
        return None
    for xy, size in zip([xy0, xy1], sizes):
        pts = xy[kept]
        if len(np.unique(cells(pts, size))) < 4 or cv2.contourArea(cv2.convexHull(pts)) < .007 * size.prod():
            return None
    errors = np.maximum(warp_error(H, p0[kept], p1[kept]), warp_error(np.linalg.inv(H), p1[kept], p0[kept]))
    return kept, errors


def select_graph(records, frames):
    # Preserve strong bridges across otherwise disjoint regions and allocate
    # a modest number of near, intermediate and wide baselines to each camera.
    graph = nx.Graph()
    graph.add_nodes_from(int(f["index"]) for f in frames)
    for r in records:
        a, b = r["frame_id_i"], r["frame_id_j"]
        graph.add_edge(a, b, weight=r["num_matches"] + r["cell_support"] * 2 - np.median(r["symmetric_error_px"]), record=r)
    selected = {tuple(sorted(e)) for e in nx.maximum_spanning_edges(graph, data=False)}
    for fid in graph.nodes:
        adjacent = [graph.edges[fid, mate]["record"] for mate in graph.neighbors(fid)]
        for target, n in [(1., 2), (.55, 2), (.28, 2)]:
            candidates = [r for r in adjacent if (not r["partial"] if target == 1. else r["partial"])]
            quality = lambda r: (abs(target-r["field_iou"]) + .09 * (1 - min(1., r["num_matches"]/48.))
                                  - .002 * r["cell_support"], -r["num_matches"], r["frame_id_i"], r["frame_id_j"])
            for r in sorted(candidates, key=quality)[:n]:
                selected.add((r["frame_id_i"], r["frame_id_j"]))
    return [r for r in records if (r["frame_id_i"], r["frame_id_j"]) in selected]


@torch.inference_mode()
def match_pitch_views(frames, images, masks, matcher, device, *, supplement=False,
                      max_per_edge=48, ransac_px=3., prior_px=80., eligible_masks=None):
    """Match camera-overlapping pitch regions using the supplied native frames in order."""
    pools, origins, feature_stats = [], [], []
    for frame, image in tqdm(zip(frames, images, strict=True), total=len(frames), desc="Measuring full-frame pitch features"):
        fid = int(frame["index"])
        eligible = None if eligible_masks is None else eligible_masks[fid]
        feat, origin, stats = feature_pool(frame, image, device, blocked=masks[fid],
                                           supplement=supplement, eligible_mask=eligible)
        pools.append(feat)
        origins.append(origin)
        feature_stats.append(stats)
    candidates, overlap = overlap_pairs(frames)
    records = []
    for i, j, meta in tqdm(candidates, desc="Matching overlapping pitch views"):
        if not (len(origins[i]) and len(origins[j])):
            continue
        result = matcher({"image0": pools[i], "image1": pools[j]})
        indices = result["matches"][0].cpu().numpy()
        scores = result["scores"][0].cpu().numpy()
        xy0, xy1 = [pools[k]["keypoints"][0].cpu().numpy()[idx] for k, idx in [(i, indices[:,0]), (j, indices[:,1])]]
        verified = verify_pair(frames[i], frames[j], xy0, xy1, scores, max_per_edge, ransac_px, prior_px)
        if verified is None:
            continue
        kept, errors = verified
        cell_count = min(len(np.unique(cells(xy[kept], pools[k]["image_size"][0].cpu().numpy())))
                         for k, xy in ((i, xy0), (j, xy1)))
        records.append(dict(frame_id_i=int(frames[i]["index"]), frame_id_j=int(frames[j]["index"]), **meta,
                            num_raw_matches=len(scores), num_matches=len(kept),
                            pts_cur=xy0[kept], pts_nb=xy1[kept], scores=scores[kept],
                            native_i=origins[i][indices[kept,0]], native_j=origins[j][indices[kept,1]],
                            symmetric_error_px=errors, cell_support=cell_count))
    records = clean_match_records(records, masks, min_matches=10)
    selected = select_graph(records, frames)
    return selected, overlap, feature_stats, len(candidates), len(records)
