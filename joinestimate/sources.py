"""Repository-relative source paths captured alongside reproducible offline fits."""
import hashlib
from pathlib import Path
import shutil

_PACKAGED_SOLVER_SOURCES = (
    "joinestimate/__init__.py",
    "joinestimate/joint_refine_estimate.py",
    "joinestimate/soccer_lsd.py",
    "joinestimate/utils.py",
    "joinestimate/compat/__init__.py",
    "joinestimate/compat/host_state.py",
    "joinestimate/compat/warmup.py",
    "joinestimate/compat/rendering.py",
    "joinestimate/detection/__init__.py",
    "joinestimate/detection/auto_junctions.py",
    "joinestimate/detection/center_circle_sampling.py",
    "joinestimate/detection/lower_line_sampling.py",
    "joinestimate/detection/ordinary_line_sampling.py",
    "joinestimate/geometry/__init__.py",
    "joinestimate/geometry/paint_observations.py",
    "joinestimate/geometry/distortion_curve.py",
    "joinestimate/geometry/pitch_geometry.py",
    "joinestimate/geometry/pitch_result.py",
    "joinestimate/geometry/projection.py",
    "joinestimate/matching/__init__.py",
    "joinestimate/matching/sift_occlusions.py",
    "joinestimate/solver/__init__.py",
    "joinestimate/solver/calibration_cache.py",
    "joinestimate/solver/corner_constraints.py",
    "joinestimate/solver/junction_observations.py",
    "joinestimate/solver/lens_regularization.py",
    "joinestimate/solver/lower_line_residual.py",
    "joinestimate/solver/observations.py",
    "joinestimate/solver/partial_numeric_jacobian.py",
    "joinestimate/solver/problem.py",
    "joinestimate/solver/projected_circle.py",
    "joinestimate/solver/shared_pitch_width.py",
    "joinestimate/solver/straight_line_residual.py",
    "joinestimate/sources.py",
)

SOLVER_SOURCES = ("joint_refine_estimate.py", "soccer_lsd.py", "utils.py", *_PACKAGED_SOLVER_SOURCES)

TWO_STAGE_SOURCES = SOLVER_SOURCES + (
    "joinestimate/solver/stage1_consensus.py",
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


def _copy_sources(sources, destination):
    hashes = {}
    for name, source in sources:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        hashes[name] = file_digest(target)
    return hashes


def freeze_solver_package(destination):
    """Snapshot the running package even when its host has renamed the directory."""
    root = Path(__file__).resolve().parent
    sources = ((name, root / Path(name).relative_to("joinestimate")) for name in _PACKAGED_SOLVER_SOURCES)
    return _copy_sources(sources, destination)


def freeze_sources(project, destination, names):
    """Copy the listed sources and their package initializers, hashing the copied bytes."""
    files = dict.fromkeys(names)
    for name in tuple(files):
        for parent in Path(name).parents:
            if parent == Path("."):
                break
            init = parent / "__init__.py"
            if (project / init).is_file():
                files[init.as_posix()] = None
    return _copy_sources(((name, project / name) for name in files), destination)
