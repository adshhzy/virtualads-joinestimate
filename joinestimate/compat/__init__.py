"""Historical host utilities, imported only when requested through utils."""
from importlib import import_module

_HOST_STATE = (
    "show_time", "ExpandableSharedMemoryPool", "KeyFrameSet", "CameraParams",
    "CameraParamsDict", "torch", "mp", "shared_memory",
    "Manager", "Lock", "Value", "c_bool",
    "re", "pickle", "time", "logger",
)
_WARMUP = (
    "GridProgressViewer", "WarmupFrames", "extract_cudasift", "shutil",
    "tqdm",
)
_RENDERING = (
    "api_get_ad_homography", "project_3d_to_2d", "calculate_homography", "get_bounding_box",
    "adjust_homography_to_bbox_origin", "draw_ad", "draw_matches", "create_distortion_grid",
    "apply_distortion", "create_grid_src_points", "create_ad_warp_grid", "warp_perspective_torch",
    "F", "random",
)

_MODULES = {**dict.fromkeys(_HOST_STATE, "host_state"),
            **dict.fromkeys(_WARMUP, "warmup"),
            **dict.fromkeys(_RENDERING, "rendering")}
__all__ = tuple(_MODULES)


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f".{_MODULES[name]}", __name__), name)
