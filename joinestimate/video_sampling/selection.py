"""Choose already-verified views across zoom, pan and source-video time."""
from collections import Counter

import numpy as np


def _positive_count(value, name, *, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if value < (0 if allow_zero else 1):
        raise ValueError(f"{name} is out of range")
    return int(value)


def _candidate(row):
    fid = row.get("frame_id", row.get("index"))
    if isinstance(fid, bool) or not isinstance(fid, (int, np.integer)) or fid < 0:
        raise ValueError("Candidate frame_id must be a nonnegative integer")
    if "index" in row and row["index"] != fid:
        raise ValueError("Candidate index and frame_id disagree")
    timestamp = float(row["time_seconds"])
    camera = row.get("camera_params")
    zoom = row.get("focal_over_height")
    pan = row.get("pan_deg")
    if zoom is None or pan is None:
        camera = np.asarray(camera, dtype=float)
        if camera.shape != (3,) or not np.isfinite(camera).all() or not 0 < camera[0] < np.pi:
            raise ValueError("Supply focal_over_height/pan_deg or finite (fovy, pan, tilt) radians")
        zoom = .5 / np.tan(.5 * camera[0]) if zoom is None else zoom
        pan = np.rad2deg(camera[1]) if pan is None else pan
    quality = row.get("selection_score", row.get("quality", 0.))
    if isinstance(quality, dict):
        raise ValueError("Candidate quality metrics require a scalar selection_score")
    quality = float(quality)
    values = np.array([zoom, pan, timestamp, quality], dtype=float)
    if not np.isfinite(values).all() or zoom <= 0 or timestamp < 0:
        raise ValueError("Candidate zoom/time/quality must be finite with positive zoom and nonnegative time")
    return int(fid), values


def _bins(values, count):
    width = float(np.ptp(values))
    if width == 0.:
        return np.zeros(len(values), dtype=int)
    return np.minimum(((values-values.min()) / width * count).astype(int), count-1)


def _layout(candidates, zoom_bins, pan_bins, time_bins):
    if not candidates:
        return np.empty(0, dtype=int), np.empty((0, 4)), np.empty((0, 3), dtype=int)
    parsed = [_candidate(row) for row in candidates]
    ids = np.array([p[0] for p in parsed], dtype=np.int64)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate candidate frame IDs")
    values = np.stack([p[1] for p in parsed])
    # Keep pan values close across the +/-180 degree seam.
    phase = np.deg2rad(values[:, 1])
    center = np.angle(np.mean(np.exp(1j*phase)))
    pan = np.angle(np.exp(1j*(phase-center)))
    bins = np.column_stack((_bins(np.log(values[:, 0]), zoom_bins),
                            _bins(pan, pan_bins), _bins(values[:, 2], time_bins)))
    return ids, values, bins


def select_keyframes(candidates, *, max_frames=300, zoom_bins=12, pan_bins=8, time_bins=12,
                     excluded_frame_ids=()):
    """Return source records in frame-ID order, prioritizing sparse zoom support.

    Rows contain frame_id, time_seconds, focal_over_height, pan_deg and optional
    selection_score (larger is better; scalar quality is also accepted).
    camera_params=(fovy, pan, tilt) radians can supply
    zoom and pan. Rejected rows (accepted=False) and existing reference IDs are
    removed. Extreme zooms are retained when capacity permits. The remaining
    selections balance log-zoom bins, then pan/time cells, with quality breaking
    coverage ties. Inputs are read-only and scores are compared within this batch.
    """
    max_frames = _positive_count(max_frames, "max_frames", allow_zero=True)
    zoom_bins = _positive_count(zoom_bins, "zoom_bins")
    pan_bins = _positive_count(pan_bins, "pan_bins")
    time_bins = _positive_count(time_bins, "time_bins")
    excluded = set(excluded_frame_ids)
    rows = [row for row in candidates if row.get("accepted", True)
            and row.get("frame_id", row.get("index")) not in excluded]
    ids, values, bins = _layout(rows, zoom_bins, pan_bins, time_bins)
    if len(rows) <= max_frames:
        return [rows[i] for i in np.argsort(ids)]
    remaining = set(range(len(rows)))
    selected = []
    zoom_count, pan_count, time_count, cell_count = Counter(), Counter(), Counter(), Counter()
    population = Counter(bins[:, 0])

    def take(index):
        selected.append(index)
        remaining.remove(index)
        zoom, pan, time = map(int, bins[index])
        zoom_count[zoom] += 1
        pan_count[pan] += 1
        time_count[time] += 1
        cell_count[zoom, pan, time] += 1

    if max_frames >= 2:
        for target in dict.fromkeys((values[:, 0].min(), values[:, 0].max())):
            available = [i for i in remaining if values[i, 0] == target]
            if available:
                take(max(available, key=lambda i: (values[i, 3], -ids[i])))
    while len(selected) < max_frames:
        def rank(index):
            zoom, pan, time = map(int, bins[index])
            return (-zoom_count[zoom], -cell_count[zoom, pan, time], -time_count[time],
                    -pan_count[pan], -population[zoom], values[index, 3], -ids[index])
        take(max(remaining, key=rank))
    return [rows[i] for i in sorted(selected, key=lambda i: ids[i])]


def coverage_summary(candidates, *, zoom_bins=12, pan_bins=8, time_bins=12):
    """Report physical ranges and occupied cells for a selected candidate list."""
    counts = [_positive_count(v, n) for v, n in
              ((zoom_bins, "zoom_bins"), (pan_bins, "pan_bins"), (time_bins, "time_bins"))]
    ids, values, bins = _layout(list(candidates), *counts)
    if not len(ids):
        return dict(frames=0, focal_over_height_range=None, time_seconds_range=None,
                    occupied_cells=0, zoom_bin_counts=[0]*counts[0])
    return dict(frames=len(ids), focal_over_height_range=[float(values[:, 0].min()), float(values[:, 0].max())],
                time_seconds_range=[float(values[:, 2].min()), float(values[:, 2].max())],
                occupied_cells=len({tuple(row) for row in bins}),
                zoom_bin_counts=np.bincount(bins[:, 0], minlength=counts[0]).tolist())
