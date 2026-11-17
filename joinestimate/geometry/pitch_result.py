"""Reconstruct fitted pitch markings from the geometry recorded with a camera result."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .pitch_geometry import (CIRCLE_RADIUS_M, PITCH_GEOMETRY_VERSION, arc_angles, circle_world,
                             global_world, segment_world, validate_penalty_arc_center_offsets)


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
    penalty_arc_center_offsets_m: tuple[float, float] = (0., 0.)

    def __post_init__(self):
        offsets = validate_penalty_arc_center_offsets(self.penalty_arc_center_offsets_m)
        if self.version not in (None, "pnl-physical-v1", PITCH_GEOMETRY_VERSION):
            raise ValueError(f"Unsupported pitch geometry version: {self.version}")
        if self.version != PITCH_GEOMETRY_VERSION and any(offsets):
            raise ValueError("Nonzero penalty_arc_center_offsets_m require current pitch geometry version.")
        # A tuple also makes a pitch read from JSON or NumPy safe for the wireframe cache.
        object.__setattr__(self, 'penalty_arc_center_offsets_m', offsets)

    @classmethod
    def read(cls, model=None, params=None):
        """Use either saved result and reject conflicting JSON and NPZ geometry."""
        model = {} if model is None else model
        params = {} if params is None else params

        def recorded(model_key, npz_key, default, convert, *, vector=False):
            if npz_key not in params:
                return convert(model[model_key]) if model_key in model else default
            raw = np.asarray(params[npz_key])
            value = convert(raw if vector else raw.item())
            if model_key in model and value != convert(model[model_key]):
                raise ValueError(f"{model_key} in model.json differs from {npz_key} in refined_result.npz.")
            return value

        version = recorded('pitch_geometry_version', 'pitch_geometry_version', None, str)
        width = recorded('width_m', 'pitch_width_m', 68., float)
        length = recorded('length_m', 'pitch_length_m', 105., float) if version else 105.
        offsets = recorded('penalty_arc_center_offsets_m', 'penalty_arc_center_offsets_m',
                           (0., 0.), validate_penalty_arc_center_offsets, vector=True)
        return cls(width, length, version, model.get('near_y'), model.get('far_y'), offsets)

    def as_model(self):
        """JSON-safe pitch metadata accepted by read(), including historical asymmetric boundaries."""
        data = dict(width_m=float(self.width_m), length_m=float(self.length_m),
                    penalty_arc_center_offsets_m=list(self.penalty_arc_center_offsets_m))
        if self.version is not None:
            data['pitch_geometry_version'] = self.version
        if self.near_y is not None:
            data['near_y'] = float(self.near_y)
        if self.far_y is not None:
            data['far_y'] = float(self.far_y)
        return data

    def anchors(self, world, kpidx):
        if self.version:
            if kpidx is None:
                raise ValueError("Versioned pitch geometry requires IDs for every global keypoint.")
            return global_world(world, kpidx, self.width_m, self.length_m, self.penalty_arc_center_offsets_m)
        return legacy_resize(world, self.width_m, self.near_y, self.far_y)

    def segment(self, line):
        if self.version:
            return segment_world(line, self.width_m, self.length_m, self.penalty_arc_center_offsets_m)
        return legacy_resize(line, self.width_m, self.near_y, self.far_y)

    def corner(self, xyz):
        # Reviewed paint intersections are physical line endpoints, without landmark IDs.
        return self.segment([xyz, xyz])[:1]

    def circle(self, nominal):
        if self.version:
            return circle_world(nominal, self.width_m, self.length_m, self.penalty_arc_center_offsets_m)
        return nominal

    def arc_angles(self, nominal):
        """Angle bounds on a shifted physical circle, stopping at the unchanged box front."""
        center, radius = nominal
        offset = self.penalty_arc_center_offsets_m[int(center[0] > 0.)] if center[0] else 0.
        return arc_angles(center, radius, offset)


def subdivide(start, end, spacing=.25):
    count = max(1, int(np.ceil(np.linalg.norm(end - start) / spacing)))
    pts = np.linspace(start, end, count + 1)
    return np.stack((pts[:-1], pts[1:]), axis=1)


@lru_cache(maxsize=16)
def physical_wireframe(pitch):
    """Transform physical endpoints and arc centers before sampling distorted line segments."""
    from ..utils import line_world_coords_3D

    paint, guides = [], []
    for nominal in np.asarray(line_world_coords_3D):
        target = guides if (nominal[:, 1] < -34.).all() else paint
        a, b = pitch.segment(nominal)
        target.append(subdivide(a, b))
    for nominal in NOMINAL_CIRCLES.values():
        center, radius = pitch.circle(nominal)
        lo, hi = pitch.arc_angles(nominal)
        a = np.linspace(lo, hi, int(np.ceil((hi - lo) / (np.pi / 360))) + 1)
        pts = center + radius * np.column_stack((np.cos(a), np.sin(a), np.zeros(len(a))))
        paint.append(np.stack((pts[:-1], pts[1:]), axis=1))
    return np.concatenate(paint), np.concatenate(guides)
