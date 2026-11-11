"""Repository-relative source paths captured alongside reproducible offline fits."""
import hashlib
from pathlib import Path
import shutil

SOLVER_SOURCES = (
    "joint_refine_estimate.py",
    "soccer_lsd.py",
    "utils.py",
    "joinestimate/__init__.py",
    "joinestimate/detection/__init__.py",
    "joinestimate/detection/center_circle_sampling.py",
    "joinestimate/detection/lower_line_sampling.py",
    "joinestimate/geometry/__init__.py",
    "joinestimate/geometry/pitch_geometry.py",
    "joinestimate/matching/__init__.py",
    "joinestimate/matching/sift_occlusions.py",
    "joinestimate/solver/__init__.py",
    "joinestimate/solver/calibration_cache.py",
    "joinestimate/solver/corner_constraints.py",
    "joinestimate/solver/lower_line_residual.py",
    "joinestimate/solver/partial_numeric_jacobian.py",
    "joinestimate/solver/problem.py",
    "joinestimate/solver/projected_circle.py",
    "joinestimate/solver/shared_pitch_width.py",
    "joinestimate/solver/straight_line_residual.py",
    "joinestimate/sources.py",
)

TWO_STAGE_SOURCES = SOLVER_SOURCES + (
    "analysis/__init__.py",
    "analysis/stages/__init__.py",
    "analysis/stages/initialization_study.py",
    "analysis/stages/end_to_end_initialization.py",
    "analysis/run_two_stage.py",
    "joinestimate/detection/parallel_paint_detection.py",
)


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze_sources(project, destination, names):
    """Copy the listed sources and their package initializers, hashing the copied bytes."""
    files = dict.fromkeys(names)
    for name in tuple(files):
        for parent in Path(name).parents:
            init = parent / "__init__.py"
            if (project / init).is_file():
                files[init.as_posix()] = None
    hashes = {}
    for name in files:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project / name, target)
        hashes[name] = file_digest(target)
    return hashes
