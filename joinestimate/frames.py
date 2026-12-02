"""Data contract and normalization at the in-memory calibration boundary."""
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NotRequired, TypedDict

import numpy as np
from numpy.typing import ArrayLike

from .geometry.pitch_geometry import PITCH_GEOMETRY_VERSION
from .geometry.pitch_result import ResultPitch


class MatchFrameInput(TypedDict):
    """A native BGR image and its initial world-to-camera pose. True mask pixels are blocked."""

    image_bgr: np.ndarray
    K: ArrayLike
    w2c: ArrayLike
    dist_coeffs: ArrayLike
    index: NotRequired[int]
    frame_id: NotRequired[int]
    bboxes: NotRequired[ArrayLike | None]
    bbox: NotRequired[ArrayLike | None]
    sift_mask: NotRequired[np.ndarray | None]
    loc_feats: NotRequired[Mapping[str, Any]]
    loc_feat: NotRequired[Mapping[str, Any]]
    pan_deg: NotRequired[float]


class KeyframeInput(MatchFrameInput):
    """Add PnL landmark IDs and aligned native pixels / nominal pitch coordinates (metres)."""

    kpidx: ArrayLike
    pts3d: NotRequired[ArrayLike]
    gbpts_3d: NotRequired[ArrayLike]
    pts2d: NotRequired[ArrayLike]
    gbpts_2d: NotRequired[ArrayLike]
    observation_weights: NotRequired[ArrayLike]
    pnlcalib_confidence: NotRequired[ArrayLike]
    pnlcalib_unsupported_ids: NotRequired[ArrayLike]


class SiftMatch(TypedDict):
    """SIFT or SuperPoint correspondences in the original, distorted pixels of each frame."""

    frame_id_i: int
    frame_id_j: int
    pts_cur: ArrayLike
    pts_nb: ArrayLike
    residual_weights: NotRequired[ArrayLike]
    stage2_residual_weights: NotRequired[ArrayLike]
    num_matches: NotRequired[int]


class ReviewedCorner(TypedDict):
    """A reviewed pitch intersection with a template point and measured paint center."""

    frame: int
    key_id: int
    target: ArrayLike
    paint: ArrayLike


class FrameCamera(TypedDict):
    """Fitted intrinsics, extrinsics and observations in original frame-ID space."""

    frame_id: int
    K: np.ndarray
    w2c: np.ndarray
    dist_coeffs: np.ndarray
    camera_params: np.ndarray
    gbpts_3d: np.ndarray
    observation_weights: np.ndarray
    line_samples: dict[str, np.ndarray]
    stage2_global_xy: NotRequired[np.ndarray]
    stage2_global_normals: NotRequired[np.ndarray]


@dataclass
class CalibrationResult:
    """One shared pitch, tripod and lens curve, with independent PTZ for each frame."""

    cameras: dict[int, FrameCamera]
    pitch_length_m: float
    pitch_width_m: float
    tripod_params: np.ndarray
    distort_params: np.ndarray
    matches: list[SiftMatch]
    stage1: dict
    stage2: dict
    timing: dict[str, float]
    penalty_arc_center_offsets_m: tuple[float, float] = (0., 0.)

    @property
    def pitch(self) -> ResultPitch:
        """Field geometry for subsequent online landmarks, markings and rendering."""
        return ResultPitch(self.pitch_width_m, self.pitch_length_m, PITCH_GEOMETRY_VERSION,
                           penalty_arc_center_offsets_m=self.penalty_arc_center_offsets_m)


def _frame_id(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"Expected a nonnegative integer frame ID, got {value!r}")
    return int(value)


def _array(value, name, shape):
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != shape or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite with shape {shape}, got {arr.shape}")
    return arr


def _prepare_frame(row):
    """Normalize camera units and combine person boxes and graphic masks in native pixels."""
    from .matching.sift_occlusions import bbox_mask
    from .solver.observations import camera_params_from_K_w2c

    fid = _frame_id(row.get("index", row.get("frame_id")))
    if "frame_id" in row and _frame_id(row["frame_id"]) != fid:
        raise ValueError(f"Conflicting index and frame_id for {fid}")
    image = row["image_bgr"]
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3
            or image.shape[2] != 3 or min(image.shape[:2]) < 1):
        raise ValueError(f"Frame {fid}: image_bgr must be a native HxWx3 uint8 BGR array")
    h, w = image.shape[:2]
    K = _array(row["K"], f"Frame {fid} K", (3, 3))
    pose = _array(row["w2c"], f"Frame {fid} w2c", (4, 4))
    if min(K[0, 0], K[1, 1]) <= 0 or not np.allclose(pose[3], [0., 0., 0., 1.]):
        raise ValueError(f"Frame {fid}: invalid camera focal length or homogeneous w2c")
    dc = np.asarray(row["dist_coeffs"], dtype=np.float64).reshape(-1)
    if not 1 <= dc.size <= 5 or not np.isfinite(dc).all():
        raise ValueError(f"Frame {fid}: expected 1 to 5 finite OpenCV distortion coefficients")
    boxes = row.get("bboxes")
    if boxes is None:
        boxes = row.get("bbox")
    if boxes is not None:
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        if not np.isfinite(boxes).all() or np.any(boxes[:, 2:] < boxes[:, :2]):
            raise ValueError(f"Frame {fid}: expected finite ordered xyxy boxes")
    blocked = bbox_mask(w, h, boxes).astype(bool)
    extra = row.get("sift_mask")
    if extra is not None:
        extra = np.asarray(extra)
        if extra.shape != (h, w) or extra.dtype.kind not in "bui":
            raise ValueError(f"Frame {fid}: sift_mask must be an HxW integer or boolean raster")
        np.logical_or(blocked, extra, out=blocked)
    camera = camera_params_from_K_w2c(K, pose, h)
    return dict(index=fid, image_bgr=image, K=K, w2c=pose, dist_coeffs=dc, bboxes=boxes,
                height=h, width=w, camera=camera,
                pan_deg=float(row.get("pan_deg", -np.rad2deg(camera[1]))),
                loc_feats=row.get("loc_feats", row.get("loc_feat"))), blocked


def _prepare_frames(frames):
    if len(frames) < 2:
        raise ValueError("At least two keyframes are required")
    batch, masks = [], {}
    for row in frames:
        frame, blocked = _prepare_frame(row)
        fid = frame["index"]
        if fid in masks or (batch and frame["image_bgr"].shape != batch[0]["image_bgr"].shape):
            raise ValueError(f"Frame {fid}: duplicate ID or inconsistent image resolution")
        batch.append(frame)
        masks[fid] = blocked
    return batch, masks


def _global_observations(frames, frame_ids):
    """Read nominal template coordinates and preserve each landmark ID for field resizing."""
    from .utils import correct_legacy_keypoint_51

    gb = dict(pts3d=[], pts2d=[], kpidx=[], observation_weights=[])
    for row, fid in zip(frames, frame_ids, strict=True):
        ids = np.asarray(row["kpidx"]).reshape(-1)
        if ids.size and (ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() > 56):
            raise ValueError(f"Frame {fid}: kpidx must contain integer PnL IDs 0..56")
        ids = ids.astype(np.intp, copy=False)
        xyz = _array(row.get("pts3d", row.get("gbpts_3d")), f"Frame {fid} pts3d", (len(ids), 3))
        xy = _array(row.get("pts2d", row.get("gbpts_2d")), f"Frame {fid} pts2d", (len(ids), 2))
        weights = _array(row.get("observation_weights", np.ones(len(ids))), "observation_weights", (len(ids),))
        if np.any(weights < 0):
            raise ValueError(f"Frame {fid}: negative global observation weight")
        gb["pts3d"].append(correct_legacy_keypoint_51(xyz, ids)[0])
        gb["pts2d"].append(xy)
        gb["kpidx"].append(ids)
        gb["observation_weights"].append(weights)
    return gb
