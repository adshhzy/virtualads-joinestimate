"""Physical pitch geometry in the centered coordinate system of the 105 x 68 m PnL template.

Inputs are always nominal coordinates (including per-frame fitted curve coordinates).
Each transformation returns a new array, so dimension trials can be evaluated in any order.
"""
import numpy as np


PITCH_GEOMETRY_VERSION = "pnl-physical-v1"
NOMINAL_LENGTH_M = 105.
NOMINAL_WIDTH_M = 68.
CIRCLE_RADIUS_M = 9.15
WIDTH_BOUNDS = (60., 75.)
LENGTH_BOUNDS = (90., 120.)  # Engineering search interval when length is optimized.
BOUNDARY_IDS = (0, 1, 2, 27, 28, 29)
# The left/right sets include corners, goalposts (at either height), boxes, spots and arcs.
LEFT_GOAL_IDS = (0, 3, 4, 7, 8, 11, 12, 15, 16, 19, 20, 23, 24, 27, 30, 33, 36, 40, 44, 45, 46)
RIGHT_GOAL_IDS = (2, 5, 6, 9, 10, 13, 14, 17, 18, 21, 22, 25, 26, 29, 32, 35, 39, 43, 54, 55, 56)
LENGTH_DEPENDENT_IDS = LEFT_GOAL_IDS + RIGHT_GOAL_IDS
# Historical PnL coordinates were truncated independently in each quadrant.
LEGACY_TANGENT_XY = {37: (-8.82, -2.47), 38: (8.81, -2.47),
                     41: (-8.82, 2.46), 42: (8.81, 2.46)}
TANGENT_IDS = tuple(LEGACY_TANGENT_XY)
WIDTH_DEPENDENT_IDS = BOUNDARY_IDS + TANGENT_IDS


def validate_pitch_length(length_m):
    length = float(length_m)
    if not np.isfinite(length) or length <= 2. * 16.5:
        raise ValueError("Pitch length must be finite and greater than 33 m to separate the penalty areas.")
    return length


def _validate_width(width_m):
    width = float(width_m)
    if not WIDTH_BOUNDS[0] <= width <= WIDTH_BOUNDS[1]:
        raise ValueError(f"Pitch width must be in {WIDTH_BOUNDS} metres.")
    return width


def _tangent_xy(signs, width):
    # A tangent point T satisfies T·T = R² = (0, ±W/2)·T.
    y = CIRCLE_RADIUS_M**2 / (width / 2.)
    return signs * [np.sqrt(CIRCLE_RADIUS_M**2 - y**2), y]


def global_world(world, kpidx, width_m, length_m=NOMINAL_LENGTH_M):
    """Move global rows by PnL ID, preserving fitted radii, angular offsets and heights.

    Legacy tangent anchors use the exact R=9.15 solution even at nominal width.
    For a fitted tangent row we rotate its nominal vector by the signed change in
    the angle of the theoretical tangent on that branch. Thus its source radius
    and angular displacement from the theoretical tangent travel with the width.
    """
    width, length = _validate_width(width_m), validate_pitch_length(length_m)
    points = np.array(world, dtype=np.float64, copy=True)
    ids = np.asarray(kpidx).ravel()
    if points.shape == (0,):
        points = points.reshape(0, 3)
    if points.ndim != 2 or points.shape[1] not in (2, 3) or len(points) != len(ids):
        raise ValueError("Expected one nominal xy or xyz row per PnL keypoint ID.")
    if not np.isfinite(points).all() or (len(ids) and
            (not np.issubdtype(ids.dtype, np.integer) or np.any((ids < 0) | (ids >= 57)))):
        raise ValueError("Expected finite nominal coordinates and zero-based PnL IDs 0..56.")
    boundary = np.isin(ids, BOUNDARY_IDS)
    side = np.where(ids < 3, -1., 1.)
    at_boundary = np.isclose(abs(points[:, 1]), NOMINAL_WIDTH_M / 2., atol=1.e-6, rtol=0.)
    if (not np.array_equal(at_boundary, boundary)
            or np.any(np.sign(points[boundary, 1]) != side[boundary])):
        raise ValueError("Boundary keypoints must match their side on the nominal 68 m pitch.")
    points[boundary, 1] = side[boundary] * width / 2.

    half_change = (length - NOMINAL_LENGTH_M) / 2.
    points[np.isin(ids, LEFT_GOAL_IDS), 0] -= half_change
    points[np.isin(ids, RIGHT_GOAL_IDS), 0] += half_change

    tangent = np.isin(ids, TANGENT_IDS)
    if tangent.any():
        raw = points[tangent, :2].copy()
        legacy = np.array([LEGACY_TANGENT_XY[k] for k in ids[tangent]])
        signs = np.sign(legacy)
        exact = _tangent_xy(signs, width)
        canonical = np.isclose(raw, legacy, rtol=0., atol=1.e-6).all(axis=1)
        if points.shape[1] == 3:
            canonical &= np.isclose(points[tangent, 2], 0., rtol=0., atol=1.e-6)
        fitted = ~canonical
        if np.any(np.linalg.norm(raw[fitted], axis=1) == 0.):
            raise ValueError("A fitted tangent needs a nonzero nominal radius.")
        if fitted.any() and width != NOMINAL_WIDTH_M:
            nominal = _tangent_xy(signs[fitted], NOMINAL_WIDTH_M)
            dest = exact[fitted]
            delta = np.arctan2(dest[:, 1], dest[:, 0]) - np.arctan2(nominal[:, 1], nominal[:, 0])
            c, s = np.cos(delta), np.sin(delta)
            x, y = raw[fitted].T
            raw[fitted] = np.column_stack((c*x - s*y, s*x + c*y))
        raw[canonical] = exact[canonical]
        points[tangent, :2] = raw
    return points


def segment_world(endpoints, width_m, length_m=NOMINAL_LENGTH_M):
    """Resize nominal straight segments or wireframe chords (..., 2, 3).

    Halfway and endline subdivisions preserve their fractional position along the
    field width. Touchline and exterior-guide subdivisions preserve their fractional
    position along its length. The goal areas, penalty areas and penalty arcs move
    rigidly with the corresponding endline. The center circle remains fixed.
    """
    width, length = _validate_width(width_m), validate_pitch_length(length_m)
    points = np.array(endpoints, dtype=np.float64, copy=True)
    if points.shape[-2:] != (2, 3) or not np.isfinite(points).all():
        raise ValueError("Expected finite nominal xyz segment endpoints (..., 2, 3).")
    shape = points.shape
    lines = points.reshape(-1, 2, 3)
    x, y, z = lines[:, :, 0], lines[:, :, 1], lines[:, :, 2]
    horizontal = np.isclose(y[:, 0], y[:, 1], atol=1.e-8, rtol=0.)
    long_side = horizontal & (abs(y[:, 0]) >= NOMINAL_WIDTH_M / 2. - 1.e-8)
    ground_vertical = (np.isclose(x[:, 0], x[:, 1], atol=1.e-8, rtol=0.)
                       & (z == 0.).all(axis=1) & ~horizontal)
    halfway = ground_vertical & np.isclose(x[:, 0], 0., atol=1.e-8, rtol=0.)
    endline = ground_vertical & np.isclose(abs(x[:, 0]), NOMINAL_LENGTH_M / 2., atol=1.e-8, rtol=0.)
    # The nearest goal-side marking to midfield is the apex of the penalty arc.
    inner_goal_x = NOMINAL_LENGTH_M / 2. - 11. - CIRCLE_RADIUS_M
    left = ~long_side & (x <= -inner_goal_x + 1.e-6).all(axis=1)
    right = ~long_side & (x >= inner_goal_x - 1.e-6).all(axis=1)
    if length != NOMINAL_LENGTH_M:
        midfield = (abs(x) <= CIRCLE_RADIUS_M + 1.e-6).all(axis=1)
        if not (long_side | midfield | left | right).all():
            raise ValueError("Segment is outside the nominal midfield, goal-side markings and touchlines.")
    y[halfway | endline] *= width / NOMINAL_WIDTH_M
    y[long_side] += np.sign(y[long_side]) * (width - NOMINAL_WIDTH_M) / 2.
    x[long_side] *= length / NOMINAL_LENGTH_M
    x[left] -= (length - NOMINAL_LENGTH_M) / 2.
    x[right] += (length - NOMINAL_LENGTH_M) / 2.
    return lines.reshape(shape)


def circle_world(circle, width_m, length_m=NOMINAL_LENGTH_M):
    """Translate a penalty-arc center with its goal, keeping the original radius."""
    _validate_width(width_m)
    length = validate_pitch_length(length_m)
    center, radius = circle
    center = np.array(center, dtype=np.float64, copy=True)
    radius = float(radius)
    if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(radius) or radius <= 0.:
        raise ValueError("Expected a finite xyz circle center and a positive radius.")
    if np.isclose(abs(center[0]), NOMINAL_LENGTH_M / 2. - 11., atol=1.e-6, rtol=0.):
        center[0] += np.sign(center[0]) * (length - NOMINAL_LENGTH_M) / 2.
    elif not np.isclose(center[0], 0., atol=1.e-6, rtol=0.) and length != NOMINAL_LENGTH_M:
        raise ValueError("Unrecognized nominal circle center for a nonstandard pitch length.")
    return center, radius
