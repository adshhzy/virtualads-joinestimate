"""Record production observations for exact refits and visualization."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_LEGACY_ESTIMATOR_MODULES = (
    "joint_refine_estimate.py", "utils.py", "soccer_lsd.py",
    "detection/center_circle_sampling.py", "solver/projected_circle.py",
    "detection/lower_line_sampling.py", "solver/lower_line_residual.py",
    "detection/ordinary_line_sampling.py",
    "solver/corner_constraints.py", "matching/sift_occlusions.py",
    "geometry/pitch_geometry.py",
)
_ESTIMATOR_MODULES = (*_LEGACY_ESTIMATOR_MODULES, "solver/observations.py", "geometry/projection.py")
# The offline snapshot writers consume paths relative to the source checkout.
ESTIMATOR_FILES = tuple(f"joinestimate/{name}" for name in _ESTIMATOR_MODULES)
CACHE_PATH = Path("analysis/solver_benchmark/problem.npy")


def _estimator_sources(estimator_source):
    """Map actual files to stable digest labels, preserving the two historical layouts."""
    source = _PACKAGE_ROOT if estimator_source is None else Path(estimator_source)
    nested = source / "joinestimate"
    if (nested / "joint_refine_estimate.py").is_file():
        source = nested
    if (source / "solver").is_dir():
        return {source / name: label for name, label in zip(_ESTIMATOR_MODULES, ESTIMATOR_FILES)}
    if nested.is_dir():
        # Older checkouts kept three implementation files beside the package.
        files = [f"joinestimate/{name}" if "/" in name else name for name in _LEGACY_ESTIMATOR_MODULES]
    else:
        files = [Path(name).name for name in _LEGACY_ESTIMATOR_MODULES]
    return {source / name: f"joinestimate/{name}" for name in files}


def input_fingerprint(data, estimator_source=None, match_path=None, sift_mask_dir=None):
    source_names = _estimator_sources(estimator_source)
    image_dir = data / "warmup_frames"
    inputs = [*sorted((data / "warmup_frames_dir").glob("*.npy")),
              *sorted(image_dir.iterdir() if image_dir.is_dir() else ()),
              Path(match_path) if match_path is not None else data / "warmup_matching_result/match_result.npy",
              data / "tripod_params_checkpoint2.npy",
              *source_names]
    # Older fitted_source snapshots predate the SIFT guard. Their original
    # fingerprints must still verify after masks are installed in the dataset.
    if any(path.name == "sift_occlusions.py" and path.is_file() for path in source_names):
        from ..matching.sift_occlusions import resolve_mask_dir
        mask_dir = resolve_mask_dir(data / "warmup_frames_dir", sift_mask_dir)
        if mask_dir is not None:
            inputs.extend(sorted(Path(mask_dir).glob("*.png")))
            inputs.append(Path(mask_dir) / "manifest.json")
    fingerprint = hashlib.sha256()
    for path in inputs:
        if path.is_file():
            label = source_names.get(path, path.parent.name + "/" + path.name)
            fingerprint.update(label.encode() + b"\x00")
            with path.open("rb") as stream:
                fingerprint.update(hashlib.file_digest(stream, "sha256").digest())
    return fingerprint.hexdigest()


def save_solver_cache(out, data, frame_ids, kwargs, sampling, corner_readings=None, *,
                      match_path=None, sift_mask_dir=None, extra=None):
    path = Path(out) / CACHE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    fingerprint = input_fingerprint(Path(data), match_path=match_path, sift_mask_dir=sift_mask_dir)
    record = dict(fingerprint=fingerprint, frame_ids=frame_ids, estimate_kwargs=kwargs, lower_sampling=sampling)
    if sift_mask_dir is not None:
        record["sift_mask_dir"] = str(Path(sift_mask_dir).resolve())
    if corner_readings is not None:
        record["corner_readings"] = corner_readings
    if extra:
        record.update(extra)
    with NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False) as stage:
        temporary = Path(stage.name)
    try:
        np.save(temporary, record)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path
