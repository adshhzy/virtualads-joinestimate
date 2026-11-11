"""Reviewed native-image intersections and a soft prior on the shared camera mount."""

import csv
from pathlib import Path

import numpy as np


CORNER_IDS = frozenset({1, 28, 4, 5, 24, 25})


def read_corner_readings(path):
    """Read accepted intersections from the raw-paint review CSV."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"frame", "key_id", "marking", "world_x", "world_y", "paint_x", "paint_y"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Corner CSV is missing columns: {sorted(missing)}")
        return [
            dict(frame=int(row["frame"]), key_id=int(row["key_id"]), marking=row["marking"],
                 target=np.array([float(row["world_x"]), float(row["world_y"]), 0.]),
                 paint=np.array([float(row["paint_x"]), float(row["paint_y"])]))
            for row in reader
        ]


def replace_corner_observations(gb_matching_dict, frame_ids, rows, resolution=None, *, information_multiplier=1.):
    """Replace each reviewed pixel once; scale its residual by the square root of its information."""
    if not np.isfinite(information_multiplier) or information_multiplier <= 0:
        raise ValueError("Corner information multiplier must be finite and positive")
    frame_index = {int(fid): i for i, fid in enumerate(frame_ids)}
    if len(frame_index) != len(frame_ids):
        raise ValueError("Duplicate frame IDs in global observations")
    pixels = list(gb_matching_dict["pts2d"])
    weights = gb_matching_dict.get("observation_weights")
    if weights is not None:
        if len(weights) != len(pixels):
            raise ValueError("Expected one observation weight array per frame")
        weights = [np.array(frame, dtype=float, copy=True) for frame in weights]
    elif information_multiplier != 1.:
        weights = [np.ones(len(frame), dtype=float) for frame in pixels]
    residual_weight = np.sqrt(information_multiplier)
    copied = set()
    seen = set()
    for row in rows:
        fid, kid = int(row["frame"]), int(row["key_id"])
        if fid not in frame_index or kid not in CORNER_IDS or (fid, kid) in seen:
            raise ValueError(f"Unknown or duplicate reviewed corner ({fid}, {kid})")
        seen.add((fid, kid))
        index = frame_index[fid]
        match = np.flatnonzero(np.asarray(gb_matching_dict["kpidx"][index]).ravel() == kid)
        if len(match) != 1:
            raise ValueError(f"Expected exactly one global anchor for corner ({fid}, {kid}), found {len(match)}")
        anchor = match[0]
        world = gb_matching_dict["pts3d"][index][anchor]
        target = np.asarray(row["target"])
        if target.shape != (3,) or not np.allclose(world, target, rtol=0, atol=1.e-6):
            raise ValueError(f"World coordinates differ for corner ({fid}, {kid})")
        xy = np.asarray(row["paint"], dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError(f"Invalid native-image pixel for corner ({fid}, {kid})")
        if resolution is not None and (np.any(xy < 0) or np.any(xy >= np.asarray(resolution)[::-1])):
            raise ValueError(f"Corner ({fid}, {kid}) lies outside the image")
        if index not in copied:
            pixels[index] = np.array(pixels[index], dtype=np.float64, copy=True)
            copied.add(index)
        pixels[index][anchor] = xy
        if weights is not None:
            weights[index][anchor] = residual_weight
    result = dict(gb_matching_dict, pts2d=pixels)
    if weights is not None:
        result["observation_weights"] = weights
    return result


def make_tripod_prior(checkpoint, sigma_m, sigma_deg, weight_px=1.):
    """Build a cacheable prior, with xyz in metres and roll in the solver's native degrees."""
    center = np.asarray(checkpoint, dtype=float)
    if center.shape not in ((4,), (5,)) or not np.isfinite(center[:4]).all():
        raise ValueError("Tripod prior needs a finite checkpoint [x, y, z, roll_deg]")
    positions = np.asarray(sigma_m, dtype=float).reshape(-1)
    if positions.size == 1:
        positions = np.repeat(positions, 3)
    if positions.size != 3:
        raise ValueError("Tripod position scales must contain one value or three xyz values")
    scales = np.r_[positions, float(sigma_deg)]
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Tripod prior scales must be finite and positive")
    if not np.isfinite(weight_px) or weight_px <= 0:
        raise ValueError("Tripod prior pixel weight must be finite and positive")
    return dict(checkpoint=center[:4].tolist(), sigma_m=positions.tolist(),
                sigma_deg=float(sigma_deg), weight_px=float(weight_px))


def tripod_prior_residual(tripod, prior):
    scales = [*prior["sigma_m"], prior["sigma_deg"]]
    return prior["weight_px"] * (np.asarray(tripod)[:4] - prior["checkpoint"]) / scales
