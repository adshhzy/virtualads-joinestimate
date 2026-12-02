"""Ordered, independent per-frame paint measurements for two-stage calibration."""
import copy
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ..geometry.pitch_geometry import circle_world, segment_world
from ..soccer_lsd import SoccerLSD


TWO_STAGE_DETECTOR = dict(lower_sampling="coherent", line_sample_density=.005,
                          line_min_points=5, line_sample_points_max=12, max_line_bend_ratio=.08)


def validate_workers(workers, cpus):
    if type(workers) is not int or workers not in (1, 2, 4):
        raise ValueError("detection_workers must be 1, 2 or 4")
    if cpus is not None:
        if (not isinstance(cpus, (tuple, list)) or len(cpus) != workers
                or any(type(cpu) is not int or cpu < 0 for cpu in cpus)
                or len(set(cpus)) != workers):
            raise ValueError("detector_cpus must contain one distinct logical CPU per worker")
        if os.name == "nt" and max(cpus) >= 64:
            raise ValueError("Windows detector_cpus uses logical CPUs in the current processor group")


def _worker_affinity(cpu):
    """Optionally bind a worker; report the observed affinity where available."""
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        process = kernel.GetCurrentProcess()
        if cpu is not None:
            kernel.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
            if not kernel.SetProcessAffinityMask(process, 1 << cpu):
                raise ctypes.WinError(ctypes.get_last_error())
        mask, system = ctypes.c_size_t(), ctypes.c_size_t()
        pointer = ctypes.POINTER(ctypes.c_size_t)
        kernel.GetProcessAffinityMask.argtypes = (ctypes.c_void_p, pointer, pointer)
        if not kernel.GetProcessAffinityMask(process, ctypes.byref(mask), ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        return [i for i in range(mask.value.bit_length()) if mask.value & (1 << i)]
    if cpu is not None:
        if not hasattr(os, "sched_setaffinity"):
            raise ValueError("This platform does not support explicit detector_cpus")
        os.sched_setaffinity(0, {cpu})
    return sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None


class _FrameDetector:
    def __init__(self, image_dir, settings, width, length, cpu=None, *, configure_threads=True):
        self.image_dir = Path(image_dir) if image_dir is not None else None
        affinity = _worker_affinity(cpu)
        if configure_threads:
            cv2.setNumThreads(1)
        self.detector = SoccerLSD(**settings)
        self.nominal_lines = self.detector.lines_dict_3d
        self.nominal_circles = self.detector.circle_dict_3d
        self.detector.lines_dict_3d = {
            key: segment_world(line, width, length) for key, line in self.nominal_lines.items()}
        self.detector.circle_dict_3d = {
            key: circle_world(circle, width, length) for key, circle in self.nominal_circles.items()}
        self.info = dict(pid=os.getpid(), cpu_affinity=affinity, module_file=str(Path(__file__).resolve()),
                         opencv_threads=cv2.getNumThreads())

    def measure(self, job):
        if self.image_dir is None:
            fid, K, pose, distortion, boxes, image, *exclusion_masks = job
        else:
            fid, K, pose, distortion, boxes, *exclusion_masks = job
            path = self.image_dir / f"{fid:05d}.png"
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            np.random.seed(int(fid) & 0xffffffff)
        cv2.setRNGSeed(int(fid) & 0x7fffffff)
        start = perf_counter()
        if len(exclusion_masks) > 2:
            raise ValueError("Expected at most one arc mask and one ordinary-line mask per frame")
        arc_exclusion, ordinary_exclusion = (exclusion_masks + [None, None])[:2]
        current = self.detector(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), K, pose, distortion, boxes,
                                arc_exclusion_mask=arc_exclusion, ordinary_exclusion_mask=ordinary_exclusion)
        for label, mark in current.items():
            if "3d_line" in mark:
                mark["3d_line"] = copy.deepcopy(self.nominal_lines[label])
            if "3d_circle" in mark:
                mark["3d_circle"] = copy.deepcopy(self.nominal_circles[label])
        audit = dict(frame_id=fid, detect_seconds=perf_counter()-start,
                     counts={k:len(v["2d_pts"]) for k,v in current.items()})
        return current, audit, self.info


_worker_detector = None


def _initialize_worker(arguments, cpu_assignments):
    global _worker_detector
    cpu = cpu_assignments.get() if cpu_assignments is not None else None
    _worker_detector = _FrameDetector(*arguments, cpu=cpu)


def _measure_in_worker(job):
    return _worker_detector.measure(job)


def measure_frames(jobs, image_dir, settings, width, length, *, workers=4, cpus=None):
    """Yield in input order, with optional trailing arc and ordinary-line masks.

    When image_dir is None, each job carries its BGR image before the masks.
    A single trailing mask applies to arcs for compatibility with saved jobs.
    """
    validate_workers(workers, cpus)
    arguments = (image_dir, settings, width, length)
    if workers == 1 and cpus is None:
        detector = _FrameDetector(*arguments, configure_threads=image_dir is not None)
        yield from map(detector.measure, jobs)
        return
    context = multiprocessing.get_context("spawn")
    assignments = context.Queue() if cpus is not None else None
    try:
        if assignments is not None:
            for cpu in cpus:
                assignments.put(cpu)
        with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                                 initializer=_initialize_worker, initargs=(arguments, assignments)) as pool:
            yield from pool.map(_measure_in_worker, jobs, chunksize=1)
    finally:
        if assignments is not None:
            assignments.close()
            assignments.join_thread()
