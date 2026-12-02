"""Estimate a new frame's PTZ from masked SIFT matches to calibrated reference views."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from ..solver.observations import camera_params_from_K_w2c
from ..utils import parse_params, project, undistort_2d_points, unproject


@dataclass(frozen=True)
class PTZFitConfig:
    min_matches: int = 20
    min_per_reference: int = 10
    homography_px: float = 8.
    inlier_px: float = 6.
    holdout_median_px: float = 4.
    holdout_p90_px: float = 8.
    min_inlier_fraction: float = .40
    min_cells: int = 4
    min_coarse_cells: int = 3
    min_x_span: float = .12
    min_y_span: float = .08
    min_fov_deg: float = 2.
    max_fov_deg: float = 70.
    max_starts: int = 3
    max_nfev: int = 80


@dataclass
class CandidatePTZ:
    camera_params: np.ndarray
    K: np.ndarray
    w2c: np.ndarray
    dist_coeffs: np.ndarray
    matches: list
    quality: dict
    accepted: bool


def _cell_ids(points, resolution, grid=(8, 6)):
    height, width = resolution
    ij = np.clip((points / [width, height] * grid).astype(int), 0, np.asarray(grid)-1)
    return ij[:, 0] + grid[0]*ij[:, 1]


def _camera(row):
    K = np.asarray(row['K'], dtype=float)
    pose = np.asarray(row['w2c'], dtype=float)
    distortion = np.asarray(row['dist_coeffs'], dtype=float)
    if (K.shape != (3, 3) or pose.shape != (4, 4)
            or not np.isfinite(K).all() or not np.isfinite(pose).all()):
        raise ValueError('Reference K and w2c must be finite (3,3) and (4,4) matrices.')
    if (K[0, 0] <= 0 or K[1, 1] <= 0 or np.linalg.slogdet(K)[0] == 0
            or np.linalg.slogdet(pose[:3, :3])[0] == 0
            or not np.allclose(pose[3], [0., 0., 0., 1.], rtol=0., atol=1e-8)):
        raise ValueError('Reference camera must have positive focal lengths and an invertible homogeneous pose.')
    if (distortion.ndim not in (1, 2) or (distortion.ndim == 2 and 1 not in distortion.shape)
            or distortion.size > 5 or not np.isfinite(distortion).all()):
        raise ValueError('Reference dist_coeffs must be a finite OpenCV vector with at most five entries.')
    return K, pose, distortion.reshape(-1)


def _validate_config(config):
    for name, minimum in (('min_matches', 4), ('min_per_reference', 4), ('min_cells', 1),
                          ('min_coarse_cells', 1), ('max_starts', 1), ('max_nfev', 1)):
        value = getattr(config, name)
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}.')
    for name in ('homography_px', 'inlier_px', 'holdout_median_px', 'holdout_p90_px'):
        value = getattr(config, name)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive.')
    for name in ('min_inlier_fraction', 'min_x_span', 'min_y_span'):
        value = getattr(config, name)
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'{name} must be finite and between zero and one.')
    if (not np.isfinite([config.min_fov_deg, config.max_fov_deg]).all()
            or not 0 < config.min_fov_deg < config.max_fov_deg < 180):
        raise ValueError('FOV bounds must satisfy 0 < minimum < maximum < 180 degrees.')
    if config.min_cells > 48 or config.min_coarse_cells > 9:
        raise ValueError('Required spatial support exceeds the 8x6 or 3x3 grid.')


def _homography_seed(H, reference, resolution):
    """Approximate query focal and rotation from a calibrated reference homography."""
    h, w = resolution
    K, pose, _ = _camera(reference)
    basis = H @ K @ pose[:3, :3]
    denominator = np.linalg.norm(basis[2])
    if denominator < 1e-12:
        return None
    a = basis[0] - .5*w*basis[2]
    b = basis[1] - .5*h*basis[2]
    focal = np.sqrt(np.linalg.norm(a)*np.linalg.norm(b))/denominator
    intrinsics = np.array([[focal, 0., w/2], [0., focal, h/2], [0., 0., 1.]])
    rotation = np.linalg.solve(intrinsics, basis)
    if np.linalg.det(rotation) < 0:
        rotation = -rotation
    u, _, vt = np.linalg.svd(rotation)
    rotation = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    world_to_camera = np.eye(4)
    world_to_camera[:3, :3] = rotation
    return camera_params_from_K_w2c(intrinsics, world_to_camera, h)


def _prepare(observations, resolution, config):
    prepared, starts = [], []
    for source in observations:
        K, pose, distortion = _camera(source)
        reference = np.asarray(source['reference_xy'], dtype=float)
        query = np.asarray(source['query_xy'], dtype=float)
        if reference.ndim != 2 or reference.shape[1:] != (2,) or query.ndim != 2 or query.shape[1:] != (2,):
            raise ValueError('reference_xy and query_xy must have shape (N,2).')
        scores = np.asarray(source.get('scores', np.ones(len(query))), dtype=float)
        if scores.ndim != 1:
            raise ValueError('SIFT scores must have shape (N,).')
        if len(reference) != len(query) or len(scores) != len(query):
            raise ValueError('SIFT points and scores must have the same row count.')
        valid = (np.isfinite(reference).all(axis=1) & np.isfinite(query).all(axis=1)
                 & np.isfinite(scores) & (query >= 0).all(axis=1)
                 & (query < np.asarray(resolution)[::-1]).all(axis=1))
        used_query, used_reference, distinct = set(), set(), []
        for i in np.argsort(-scores, kind='stable'):
            a, b = tuple(np.rint(query[i])), tuple(np.rint(reference[i]))
            if valid[i] and a not in used_query and b not in used_reference:
                distinct.append(i)
                used_query.add(a)
                used_reference.add(b)
        selected = np.array(distinct, dtype=int)
        if len(selected) < config.min_per_reference:
            continue
        ref_undistorted = undistort_2d_points(reference[selected], K, distortion)
        H, mask = cv2.findHomography(ref_undistorted, query[selected], cv2.USAC_MAGSAC,
                                     config.homography_px * resolution[0]/1080., maxIters=3000, confidence=.999)
        if H is None or mask is None or not np.isfinite(H).all() or np.linalg.matrix_rank(H) < 3:
            continue
        selected = selected[mask.reshape(-1).astype(bool)]
        if len(selected) < config.min_per_reference:
            continue
        # Directions are anchored at the common camera centre in fit_candidate_ptz.
        ray_points, _ = unproject(reference[selected], K, pose, distortion, grounding=False)
        directions = ray_points - np.linalg.inv(pose)[:3, 3]
        row = dict(source, reference_xy=reference[selected], query_xy=query[selected], scores=scores[selected],
                   directions=directions, input_indices=selected)
        prepared.append(row)
        start = _homography_seed(H, source, resolution)
        if start is not None and np.isfinite(start).all():
            starts.append(start)
    return prepared, starts


def fit_candidate_ptz(resolution, observations, tripod_params, distort_params, seeds, *, config=None):
    """Fit [vertical FOV, pan, tilt] radians while holding the tripod and lens curve fixed.

    Each observation contains ref_id, reference_xy/query_xy (native pixels), K,
    w2c, dist_coeffs, and optional scores. Returned match rows keep that schema.
    None means no homography-supported fit. Inspect accepted and quality for a
    solved candidate. The spatial holdout is a diagnostic after geometric
    prefiltering: all points enter homography RANSAC and seed generation, then
    held-out SIFT cells are excluded from the PTZ fit and scored before final
    refit. It is not an independent test set. holdout_count counts match rows;
    unique_holdout_count counts their distinct rounded query-pixel tracks.

    Malformed camera matrices, dimensions, seeds, or settings raise ValueError.
    Nonfinite feature coordinates or scores are discarded per correspondence.
    """
    config = PTZFitConfig() if config is None else config
    _validate_config(config)
    dimensions = np.asarray(resolution)
    if (dimensions.shape != (2,) or dimensions.dtype.kind not in 'iuf'
            or not np.isfinite(dimensions).all() or np.any(dimensions <= 0)
            or np.any(dimensions != np.floor(dimensions))):
        raise ValueError('resolution must contain positive integer height and width.')
    resolution = tuple(map(int, dimensions))
    tripod = np.asarray(tripod_params, dtype=float).copy()
    polynomial = np.asarray(distort_params, dtype=float).copy()
    if (tripod.shape != (4,) or polynomial.ndim != 2 or not 1 <= polynomial.shape[0] <= 5
            or polynomial.shape[1] < 1 or not np.isfinite(tripod).all() or not np.isfinite(polynomial).all()):
        raise ValueError('Expected a finite four-element tripod and polynomial coefficient matrix.')
    seed_array = np.asarray(seeds, dtype=float)
    if seed_array.shape in ((0,), (3,)):
        seed_array = seed_array.reshape(-1, 3)
    if seed_array.ndim != 2 or seed_array.shape[1:] != (3,) or not np.isfinite(seed_array).all():
        raise ValueError('seeds must be a finite (M,3) array of [fovy, pan, tilt] radians.')
    prepared, homography_starts = _prepare(observations, resolution, config)
    if not prepared:
        return None
    pixels = np.concatenate([r['query_xy'] for r in prepared])
    if len(pixels) < config.min_matches:
        return None
    world = tripod[:3] + np.concatenate([r['directions'] for r in prepared])
    unique, inverse, counts = np.unique(np.rint(pixels), axis=0, return_inverse=True, return_counts=True)
    multipliers = 1. / np.sqrt(counts[inverse])
    cells = _cell_ids(unique, resolution)
    # Whole occupied cells are held out. The last cell is reserved as well for
    # smaller overlap regions, retaining at least three cells for training.
    occupied = np.unique(cells)
    held_cells = occupied[3::4]
    holdout = np.isin(cells[inverse], held_cells)
    if np.count_nonzero(holdout) < 4 or np.count_nonzero(~holdout) < 12:
        # Preserve spatial ordering while splitting unique feature tracks.
        order = np.lexsort((unique[:, 0], unique[:, 1], cells))
        held = order[3::4]
        holdout = np.isin(inverse, held)
    train = ~holdout
    scale = resolution[0]/1080.
    lower = np.array([np.deg2rad(config.min_fov_deg), -np.pi, 1e-4])
    upper = np.array([np.deg2rad(config.max_fov_deg), np.pi, np.pi-1e-4])

    def errors(params, selected):
        K, pose, distortion = parse_params(resolution, params, tripod, polynomial)
        projected = project(world[selected], K, pose, distortion)
        depth = world[selected] @ pose[2, :3] + pose[2, 3]
        delta = projected - pixels[selected]
        bad = (depth <= 1e-6) | ~np.isfinite(delta).all(axis=1)
        delta[bad] = 4.*max(resolution) + 100.*np.maximum(-depth[bad, None], 0.)
        return delta

    def objective(params, selected):
        return (errors(params, selected)*multipliers[selected, None]).ravel()

    initial = list(seed_array) + homography_starts
    initial = [np.clip(s, lower+1e-7, upper-1e-7) for s in initial if np.isfinite(s).all()]
    if not initial:
        return None
    initial.sort(key=lambda s: np.median(np.linalg.norm(errors(s, train), axis=1)))
    starts = []
    for s in initial:
        if all(np.linalg.norm(s-other) > 1e-4 for other in starts):
            starts.append(s)
        if len(starts) >= config.max_starts:
            break
    solutions = [least_squares(objective, s, args=(train,), bounds=(lower, upper), method='trf',
                               loss='soft_l1', f_scale=3.*scale, x_scale='jac', max_nfev=config.max_nfev,
                               ftol=1e-7, xtol=1e-7, gtol=1e-7) for s in starts]
    best = min(solutions, key=lambda r: r.cost)
    validation = np.linalg.norm(errors(best.x, holdout), axis=1)
    native = np.linalg.norm(errors(best.x, np.ones(len(pixels), bool)), axis=1)
    selected = native <= config.inlier_px*scale
    if selected.sum() >= 12:
        best = least_squares(objective, best.x, args=(selected,), bounds=(lower, upper), method='trf',
                             loss='soft_l1', f_scale=2.*scale, x_scale='jac', max_nfev=config.max_nfev,
                             ftol=1e-7, xtol=1e-7, gtol=1e-7)
    K, pose, distortion = parse_params(resolution, best.x, tripod, polynomial)
    native = np.linalg.norm(errors(best.x, np.ones(len(pixels), bool)), axis=1)
    matches, kept_pixels, kept_errors = [], [], []
    offset = 0
    for row in prepared:
        n = len(row['query_xy'])
        forward = native[offset:offset+n]
        rays, _ = unproject(row['query_xy'], K, pose, distortion, grounding=False)
        ref_camera = _camera(row)
        ref_origin = np.linalg.inv(ref_camera[1])[:3, 3]
        rays = rays - tripod[:3] + ref_origin
        reverse = np.linalg.norm(project(rays, *ref_camera) - row['reference_xy'], axis=1)
        good = np.maximum(forward, reverse) <= config.inlier_px*scale
        if good.sum() >= config.min_per_reference:
            matches.append(dict(ref_id=row['ref_id'], query_xy=row['query_xy'][good],
                                reference_xy=row['reference_xy'][good], scores=row['scores'][good],
                                symmetric_error_px=np.maximum(forward, reverse)[good]))
            kept_pixels.append(row['query_xy'][good])
            kept_errors.append(forward[good])
        offset += n
    kept = np.unique(np.rint(np.concatenate(kept_pixels)), axis=0) if kept_pixels else np.empty((0, 2))
    span = np.ptp(kept, axis=0)/np.asarray(resolution)[::-1] if len(kept) else np.zeros(2)
    quality = dict(homography_matches=len(pixels), unique_matches=len(kept), reference_count=len(matches),
                   references=[r['ref_id'] for r in matches], spatial_cells=len(np.unique(_cell_ids(kept, resolution))),
                   coarse_cells=len(np.unique(_cell_ids(kept, resolution, (3,3)))),
                   x_span=float(span[0]), y_span=float(span[1]),
                   inlier_fraction=len(kept)/max(1, len(unique)), holdout_count=int(holdout.sum()),
                   unique_holdout_count=int(len(np.unique(inverse[holdout]))),
                   holdout_median_px=float(np.median(validation)) if len(validation) else None,
                   holdout_p90_px=float(np.percentile(validation,90)) if len(validation) else None,
                   median_px=float(np.median(np.concatenate(kept_errors))) if kept_errors else None,
                   fov_deg=float(np.rad2deg(best.x[0])), pan_deg=float(np.rad2deg(best.x[1])),
                   tilt_deg=float(np.rad2deg(best.x[2])), focal_over_height=float(K[0,0]/resolution[0]),
                   nfev=int(sum(s.nfev for s in solutions)+best.nfev), converged=bool(best.success))
    reasons = []
    if len(kept) < config.min_matches:
        reasons.append('too_few_matches')
    if quality['inlier_fraction'] < config.min_inlier_fraction:
        reasons.append('low_inlier_fraction')
    if quality['spatial_cells'] < config.min_cells or quality['coarse_cells'] < config.min_coarse_cells:
        reasons.append('limited_spatial_support')
    if span[0] < config.min_x_span or span[1] < config.min_y_span:
        reasons.append('limited_pixel_span')
    if (not len(validation) or np.median(validation)>config.holdout_median_px*scale
            or np.percentile(validation,90)>config.holdout_p90_px*scale):
        reasons.append('held_out_reprojection')
    if not best.success:
        reasons.append('optimizer_not_converged')
    if min(best.x-lower) < 1e-6 or min(upper-best.x) < 1e-6:
        reasons.append('parameter_bound')
    quality['rejection_reasons'] = reasons
    return CandidatePTZ(best.x, K, pose, distortion, matches, quality, not reasons)
