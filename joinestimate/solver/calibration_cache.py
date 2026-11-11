"""Record production observations for exact refits and visualization."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
ESTIMATOR_FILES = (
    "joint_refine_estimate.py", "utils.py", "soccer_lsd.py",
    "joinestimate/detection/center_circle_sampling.py", "joinestimate/solver/projected_circle.py",
    "joinestimate/detection/lower_line_sampling.py", "joinestimate/solver/lower_line_residual.py",
    "joinestimate/solver/corner_constraints.py", "joinestimate/matching/sift_occlusions.py",
    "joinestimate/geometry/pitch_geometry.py",
)
CACHE_PATH = Path("analysis/solver_benchmark/problem.npy")


def input_fingerprint(data, estimator_source=None, match_path=None, sift_mask_dir=None):
    source = PROJECT if estimator_source is None else Path(estimator_source)
    # Historical fitted_source directories used flat filenames.
    packaged = (source / "joinestimate").is_dir()
    files = ESTIMATOR_FILES if packaged else tuple(Path(f).name for f in ESTIMATOR_FILES)
    source_names = {source / name: "joinestimate/" + name for name in files}
    image_dir = data / "warmup_frames"
    inputs = [*sorted((data / "warmup_frames_dir").glob("*.npy")),
              *sorted(image_dir.iterdir() if image_dir.is_dir() else ()),
              Path(match_path) if match_path is not None else data / "warmup_matching_result/match_result.npy",
              data / "tripod_params_checkpoint2.npy",
              *source_names]
    # Older fitted_source snapshots predate the SIFT guard. Their original
    # fingerprints must still verify after masks are installed in the dataset.
    mask_module = "joinestimate/matching/sift_occlusions.py" if packaged else "sift_occlusions.py"
    if (source / mask_module).is_file():
        from joinestimate.matching.sift_occlusions import resolve_mask_dir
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
