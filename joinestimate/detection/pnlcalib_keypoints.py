"""Opt-in PnLCalib observations for the in-memory calibration input."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, TypedDict

import numpy as np
from numpy.typing import ArrayLike

from ..utils import keypoint_world_coords_2D

if TYPE_CHECKING:
    from ..frames import KeyframeInput, MatchFrameInput


# PnLCalib's public one-based IDs 12, 15, 16 and 19 are goal crossbar ends.
# The runtime uses zero-based IDs and negative Z above the ground.
_CROSSBAR_IDS = (11, 14, 15, 18)
_CANONICAL_COUNT = 57
_DEFAULT_CONFIDENCE = 0.3434


class PnLCalibPrediction(TypedDict):
    kpidx: ArrayLike
    pts2d: ArrayLike
    confidence: ArrayLike


class PnLCalibDetector(Protocol):
    def predict(
        self, images_bgr: Sequence[np.ndarray], *, confidence_threshold: float = _DEFAULT_CONFIDENCE,
    ) -> Sequence[PnLCalibPrediction]: ...


def _integer_ids(values: ArrayLike) -> np.ndarray:
    ids = np.asarray(values)
    if ids.ndim != 1 or (ids.size and (ids.dtype.kind not in "iu" or np.any(ids < 0))):
        raise ValueError("PnLCalib kpidx must be a one-dimensional array of nonnegative integers")
    if ids.size and np.any(ids > np.iinfo(np.int64).max):
        raise ValueError("PnLCalib kpidx exceeds int64 range")
    return ids.astype(np.int64, copy=False)


def pnlcalib_world_points(kpidx: ArrayLike) -> np.ndarray:
    """Return nominal 105×68 m world coordinates in runtime ID order."""
    ids = _integer_ids(kpidx)
    if np.any(ids >= _CANONICAL_COUNT):
        raise ValueError("Nominal world points require canonical PnLCalib IDs 0..56")
    xy = np.asarray(keypoint_world_coords_2D, dtype=np.float64)[ids]
    heights = np.where(np.isin(ids, _CROSSBAR_IDS), -2.44, 0.)
    return np.column_stack((xy, heights))


def _has_landmarks(frame: MatchFrameInput | KeyframeInput) -> bool:
    values = (frame.get("kpidx"), frame.get("pts2d", frame.get("gbpts_2d")),
              frame.get("pts3d", frame.get("gbpts_3d")))
    if all(value is None for value in values):
        return False
    if any(value is None for value in values):
        raise ValueError("Existing observations require kpidx, pts2d and pts3d together")
    ids, xy, world = (np.asarray(value) for value in values)
    n = ids.size
    if xy.shape != (n, 2) or world.shape != (n, 3):
        raise ValueError("Existing kpidx, pts2d and pts3d must have aligned rows")
    return n != 0


def _apply_prediction(frame, prediction, threshold):
    ids = _integer_ids(prediction["kpidx"])
    xy = np.asarray(prediction["pts2d"], dtype=np.float64)
    confidence = np.asarray(prediction["confidence"], dtype=np.float64)
    if xy.shape != (len(ids), 2) or confidence.shape != ids.shape:
        raise ValueError("PnLCalib prediction requires aligned kpidx (N,), pts2d (N,2) and confidence (N,)")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("PnLCalib prediction repeats a keypoint ID")
    height, width = frame["image_bgr"].shape[:2]
    if not (np.isfinite(xy).all() and np.all((xy >= 0.) & (xy < [width, height]))):
        raise ValueError("PnLCalib pts2d must contain finite native image pixels within the image")
    if not np.all((confidence >= 0.) & (confidence <= 1.)):
        raise ValueError("PnLCalib confidence must be finite and in [0,1]")

    supported = ids < _CANONICAL_COUNT
    keep = supported & (confidence >= threshold)
    ids_out = ids[keep]
    frame.update(kpidx=ids_out, pts2d=xy[keep], pts3d=pnlcalib_world_points(ids_out),
                 observation_weights=np.ones(len(ids_out)), pnlcalib_confidence=confidence[keep],
                 pnlcalib_unsupported_ids=ids[~supported])
    for alias, canonical in (("gbpts_2d", "pts2d"), ("gbpts_3d", "pts3d")):
        if alias in frame:
            frame[alias] = frame[canonical]


def attach_pnlcalib_keypoints(
    frames: Sequence[MatchFrameInput | KeyframeInput], detector: PnLCalibDetector, *,
    confidence_threshold: float = _DEFAULT_CONFIDENCE, batch_size: int = 4, replace_existing: bool = False,
) -> list[KeyframeInput]:
    """Fill empty global-landmark records with externally detected native pixels.

    The backend consumes the original BGR arrays and returns one prediction per
    image in order. It owns any resizing, device, and checkpoint handling.
    Returned frame mappings are shallow copies. Detector confidence is metadata;
    new observations enter calibration with unit residual multipliers.
    """
    threshold = float(confidence_threshold)
    if not 0. <= threshold <= 1.:
        raise ValueError("confidence_threshold must be finite and in [0,1]")
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(replace_existing, (bool, np.bool_)):
        raise ValueError("replace_existing must be a boolean")

    result = [dict(frame) for frame in frames]
    pending = []
    for frame in result:
        if _has_landmarks(frame) and not replace_existing:
            continue
        image = frame.get("image_bgr")
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3
                or image.shape[2] != 3 or min(image.shape[:2]) < 1):
            raise ValueError("PnLCalib requires native H×W×3 uint8 image_bgr arrays")
        pending.append(frame)

    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        predictions = detector.predict([frame["image_bgr"] for frame in batch], confidence_threshold=threshold)
        if len(predictions) != len(batch):
            raise ValueError("PnLCalib detector must return one prediction per input image in order")
        for frame, prediction in zip(batch, predictions, strict=True):
            _apply_prediction(frame, prediction, threshold)
    return result
