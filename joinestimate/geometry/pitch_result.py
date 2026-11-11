"""Reconstruct fitted pitch markings from the geometry recorded with a camera result."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from joinestimate.geometry.pitch_geometry import CIRCLE_RADIUS_M, PITCH_GEOMETRY_VERSION, circle_world, global_world, segment_world


NOMINAL_CIRCLES = {label: ((x, 0., 0.), CIRCLE_RADIUS_M) for label, x in
                   (('Middle circle', 0.), ('Circle left', -41.5), ('Circle right', 41.5))}


def legacy_resize(points, width, near=None, far=None):
    """Historical probe scoring moved points on the nominal touchlines only."""
    out = np.array(points, dtype=float, copy=True)
    sides = np.isclose(abs(out[:, 1]), 34., rtol=0., atol=1.e-7)
    out[sides, 1] = np.where(out[sides, 1] > 0, width / 2 if near is None else near,
                             -width / 2 if far is None else far)
    return out


@dataclass(frozen=True)
class ResultPitch:
    width_m: float = 68.
    length_m: float = 105.
    version: str | None = None
    near_y: float | None = None
    far_y: float | None = None

    @classmethod
    def read(cls, model=None, params=None):
        """Use either saved result and reject conflicting JSON and NPZ geometry."""
        model = {} if model is None else model
        params = {} if params is None else params

        def recorded(model_key, npz_key, default, convert):
            if npz_key not in params:
                return convert(model[model_key]) if model_key in model else default
            value = convert(np.asarray(params[npz_key]).item())
            if model_key in model and value != convert(model[model_key]):
                raise ValueError(f"{model_key} in model.json differs from {npz_key} in refined_result.npz.")
            return value

        version = recorded('pitch_geometry_version', 'pitch_geometry_version', None, str)
        if version is not None and version != PITCH_GEOMETRY_VERSION:
            raise ValueError(f"Unsupported pitch geometry version: {version}")
        width = recorded('width_m', 'pitch_width_m', 68., float)
        length = recorded('length_m', 'pitch_length_m', 105., float) if version else 105.
        return cls(width, length, version, model.get('near_y'), model.get('far_y'))

    def anchors(self, world, kpidx):
        if self.version:
            if kpidx is None:
                raise ValueError("Versioned pitch geometry requires IDs for every global keypoint.")
            return global_world(world, kpidx, self.width_m, self.length_m)
        return legacy_resize(world, self.width_m, self.near_y, self.far_y)

    def segment(self, line):
        if self.version:
            return segment_world(line, self.width_m, self.length_m)
        return legacy_resize(line, self.width_m, self.near_y, self.far_y)

    def corner(self, xyz):
        # Reviewed paint intersections are physical line endpoints, without landmark IDs.
        return self.segment([xyz, xyz])[:1]

    def circle(self, nominal):
        return circle_world(nominal, self.width_m, self.length_m) if self.version else nominal


def arc_angles(center, radius):
    """Counterclockwise angles of paint outside the penalty box, or the full center circle."""
    if center[0] == 0.:
        return 0., 2. * np.pi
    half = np.arccos(5.5 / radius)  # 16.5 m box depth minus 11 m from the goal to the spot.
    facing = 0. if center[0] < 0 else np.pi
    return facing - half, facing + half


def subdivide(start, end, spacing=.25):
    count = max(1, int(np.ceil(np.linalg.norm(end - start) / spacing)))
    pts = np.linspace(start, end, count + 1)
    return np.stack((pts[:-1], pts[1:]), axis=1)


@lru_cache(maxsize=16)
def physical_wireframe(pitch):
    """Transform physical endpoints and arc centers before sampling distorted line segments."""
    from utils import line_world_coords_3D

    paint, guides = [], []
    for nominal in np.asarray(line_world_coords_3D):
        target = guides if (nominal[:, 1] < -34.).all() else paint
        a, b = pitch.segment(nominal)
        target.append(subdivide(a, b))
    for nominal in NOMINAL_CIRCLES.values():
        center, radius = pitch.circle(nominal)
        lo, hi = arc_angles(center, radius)
        a = np.linspace(lo, hi, int(np.ceil((hi - lo) / (np.pi / 360))) + 1)
        pts = center + radius * np.column_stack((np.cos(a), np.sin(a), np.zeros(len(a))))
        paint.append(np.stack((pts[:-1], pts[1:]), axis=1))
    return np.concatenate(paint), np.concatenate(guides)
