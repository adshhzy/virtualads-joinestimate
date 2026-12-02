"""Whole-recording main-camera retrieval, fixed-shared PTZ fitting and zoom coverage."""
from importlib import import_module

_EXPORTS = {
    "calibrate_video_keyframes": "calibration", "VideoCalibrationResult": "calibration",
    "ReferenceMatcher": "features", "PTZFitConfig": "ptz", "fit_candidate_ptz": "ptz",
    "ScanConfig": "pipeline", "scan_video": "pipeline", "load_selected_frames": "pipeline",
    "select_keyframes": "selection", "coverage_summary": "selection",
    "UltralyticsPersons": "masking", "exclusion_mask": "masking", "scene_audit": "masking",
    "pitch_mask": "masking", "large_field_objects": "masking",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    """Load dependencies only for requested interfaces, relative to the host package."""
    if name in _EXPORTS:
        return getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
