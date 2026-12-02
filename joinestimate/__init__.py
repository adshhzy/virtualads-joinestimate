"""In-memory PTZ calibration, feature matching and fitted pitch geometry."""
from importlib import import_module
from typing import TYPE_CHECKING

from .geometry.pitch_geometry import PITCH_GEOMETRY_VERSION, global_world
from .geometry.pitch_result import ResultPitch, physical_wireframe

if TYPE_CHECKING:
    from .calibration_api import calibrate_keyframes
    from .detection.pnlcalib_keypoints import (
        PnLCalibDetector, PnLCalibPrediction, attach_pnlcalib_keypoints, pnlcalib_world_points,
    )
    from .frames import CalibrationResult, FrameCamera, KeyframeInput, MatchFrameInput, ReviewedCorner, SiftMatch
    from .matching.keyframes import extract_masked_superpoint_features, match_keyframes, prepare_superpoint_features

# Geometry consumers and detector workers can import the package without loading a solver or matcher.
_EXPORTS = {
    "CalibrationResult": ".frames",
    "FrameCamera": ".frames",
    "KeyframeInput": ".frames",
    "MatchFrameInput": ".frames",
    "ReviewedCorner": ".frames",
    "SiftMatch": ".frames",
    "calibrate_keyframes": ".calibration_api",
    "extract_masked_superpoint_features": ".matching.keyframes",
    "match_keyframes": ".matching.keyframes",
    "prepare_superpoint_features": ".matching.keyframes",
    "PnLCalibDetector": ".detection.pnlcalib_keypoints",
    "PnLCalibPrediction": ".detection.pnlcalib_keypoints",
    "attach_pnlcalib_keypoints": ".detection.pnlcalib_keypoints",
    "pnlcalib_world_points": ".detection.pnlcalib_keypoints",
}
__all__ = [*_EXPORTS, "PITCH_GEOMETRY_VERSION", "ResultPitch", "global_world", "physical_wireframe"]


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(_EXPORTS[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
