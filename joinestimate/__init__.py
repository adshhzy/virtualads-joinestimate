"""In-memory PTZ calibration, SIFT matching and fitted pitch geometry."""
from typing import TYPE_CHECKING

from .geometry.pitch_geometry import PITCH_GEOMETRY_VERSION, global_world
from .geometry.pitch_result import ResultPitch, physical_wireframe

if TYPE_CHECKING:
    from .calibration_api import (
        CalibrationResult, FrameCamera, KeyframeInput, MatchFrameInput, ReviewedCorner,
        SiftMatch, calibrate_keyframes, match_keyframes,
    )

_CALIBRATION_EXPORTS = (
    "CalibrationResult", "FrameCamera", "KeyframeInput", "MatchFrameInput", "ReviewedCorner",
    "SiftMatch", "calibrate_keyframes", "match_keyframes",
)
__all__ = [*_CALIBRATION_EXPORTS, "PITCH_GEOMETRY_VERSION", "ResultPitch", "global_world", "physical_wireframe"]


def __getattr__(name):
    # Geometry-only consumers and spawned workers can import their own submodules
    # without initializing the full solver or its dependencies.
    if name in _CALIBRATION_EXPORTS:
        from . import calibration_api
        return getattr(calibration_api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
