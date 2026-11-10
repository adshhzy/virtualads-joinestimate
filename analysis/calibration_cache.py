"""Record production observations for exact refits and visualization."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
ESTIMATOR_FILES = ("joint_refine_estimate.py", "utils.py", "soccer_lsd.py",
                   "center_circle_sampling.py", "projected_circle.py",
                   "lower_line_sampling.py", "lower_line_residual.py", "corner_constraints.py",
                   "sift_occlusions.py", "pitch_geometry.py")
CACHE_PATH = Path("analysis/solver_benchmark/problem.npy")


def input_fingerprint(data, estimator_source=None, match_path=None, sift_mask_dir=None):
    source = PROJECT if estimator_source is None else Path(estimator_source)
    image_dir = data / "warmup_frames"
    inputs = [*sorted((data / "warmup_frames_dir").glob("*.npy")),
              *sorted(image_dir.iterdir() if image_dir.is_dir() else ()),
              Path(match_path) if match_path is not None else data / "warmup_matching_result/match_result.npy",
              data / "tripod_params_checkpoint2.npy",
              *(source / name for name in ESTIMATOR_FILES)]
    # Older fitted_source snapshots predate the SIFT guard. Their original
    # fingerprints must still verify after masks are installed in the dataset.
    if (source / "sift_occlusions.py").is_file():
        from sift_occlusions import resolve_mask_dir
        mask_dir = resolve_mask_dir(data / "warmup_frames_dir", sift_mask_dir)
        if mask_dir is not None:
            inputs.extend(sorted(Path(mask_dir).glob("*.png")))
            inputs.append(Path(mask_dir) / "manifest.json")
    fingerprint = hashlib.sha256()
    for path in inputs:
        if path.is_file():
            directory = PROJECT.name if path.parent == source else path.parent.name
            fingerprint.update(directory.encode() + b"/" + path.name.encode() + b"\x00")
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
