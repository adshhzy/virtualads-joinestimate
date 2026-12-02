"""Resumable video sampling using fixed shared geometry and verified PTZ fits."""
from dataclasses import asdict, dataclass
import hashlib
import inspect
import json
import pickle
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np

from ..solver.observations import camera_params_from_K_w2c
from .ptz import fit_candidate_ptz

_SCAN_FORMAT = "joinestimate.video-scan.v2"


@dataclass(frozen=True)
class ScanConfig:
    interval_seconds: float = 2.
    start_seconds: float = 0.
    stop_seconds: float | None = None
    minimum_grass_fraction: float = .18
    frame_indices: tuple[int, ...] | None = None


def _json_value(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, SimpleNamespace):
        return vars(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, default=_json_value, ensure_ascii=False, indent=2), encoding="utf8")
    temporary.replace(path)


def _save_candidate(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, value, allow_pickle=True)
    temporary.replace(path)


def _source_signature(component):
    target = component if inspect.isfunction(component) else type(component)
    try:
        source = inspect.getsource(target)
    except (OSError, TypeError):
        source = ""
    result = dict(type=f"{target.__module__}.{target.__qualname__}",
                  source_sha256=hashlib.sha256(source.encode()).hexdigest())
    try:
        result["module_sha256"] = hashlib.sha256(Path(inspect.getfile(target)).read_bytes()).hexdigest()
    except (OSError, TypeError):
        result["module_sha256"] = None
    return result


def _geometry_signature():
    package = Path(__file__).resolve().parents[1]
    names = ("utils.py", "solver/observations.py", "matching/sift_occlusions.py",
             "matching/match_frames.py", "matching/match_spatial_frames.py")
    return {name: hashlib.sha256((package/name).read_bytes()).hexdigest() for name in names}


def _component_signature(component, fields):
    result = _source_signature(component)
    signature = getattr(component, "signature", None)
    if signature is not None:
        result["settings"] = signature() if callable(signature) else signature
    else:
        result["settings"] = {key: getattr(component, key) for key in fields if hasattr(component, key)}
        for name in ("extractor", "matcher"):
            child = getattr(component, name, None)
            if child is not None and hasattr(child, "conf"):
                result[name] = child.conf
    # Serialize now so ambiguous or mutable objects cannot enter a saved binding.
    return json.loads(json.dumps(result, default=_json_value, allow_nan=False))


def _reference_signature(references):
    signature = hashlib.sha256()
    for fid, row in references.items():
        signature.update(str(fid).encode())
        for key in ("K", "w2c", "dist_coeffs", "bboxes", "bbox", "sift_mask", "image_bgr"):
            if row.get(key) is not None:
                values = np.ascontiguousarray(row[key])
                signature.update(key.encode()+str(values.shape).encode()+values.dtype.str.encode()+values.tobytes())
        features = row.get("loc_feats", row.get("loc_feat")) or {}
        for key in sorted(features):
            if key == "local_features_mask":
                continue
            values = features[key]
            if hasattr(values, "detach"):
                values = values.detach().cpu().numpy()
            values = np.ascontiguousarray(values)
            if values.dtype.kind == "O":
                raise ValueError(f"Reference feature {key} cannot have object dtype")
            signature.update(key.encode()+str(values.shape).encode()+values.dtype.str.encode()+values.tobytes())
    return signature.hexdigest()


def _candidate_mask(record, resolution):
    shape = tuple(record["sift_mask_shape"])
    packed = np.asarray(record["sift_mask_packbits"])
    if shape != tuple(resolution) or packed.dtype != np.uint8 or packed.ndim != 1:
        raise ValueError("Saved candidate mask dimensions or encoding differ from the recording")
    if len(packed) != (int(np.prod(shape))+7)//8:
        raise ValueError("Saved candidate mask is incomplete")
    return np.unpackbits(packed, count=int(np.prod(shape))).reshape(shape).astype(bool)


def _read_candidate(path, fid, resolution):
    record = np.load(path, allow_pickle=True).item()
    if not isinstance(record, dict) or record.get("frame_id") != fid or record.get("index") != fid:
        raise ValueError(f"Saved candidate identity differs from frame {fid}")
    _candidate_mask(record, resolution)
    return record


def _rewrite_audit(path, rows):
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(json.dumps(row, default=_json_value)+"\n" for row in rows), encoding="utf8")
    temporary.replace(path)


def _resume_rows(path, out, start, stop, step, resolution, requested_ids=None):
    if not path.exists():
        return [], []
    rows, recovered, seen = [], [], set()
    lines = path.read_text(encoding="utf8").splitlines()
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines)-1:
                break
            raise
        if not isinstance(row, dict):
            raise ValueError("Saved scan audit rows must be objects")
        fid = row.get("frame_id")
        if (isinstance(fid, bool) or not isinstance(fid, int) or fid < start or fid >= stop
                or ((fid-start) % step if requested_ids is None else fid not in requested_ids)
                or fid in seen or not isinstance(row.get("accepted"), bool)):
            raise ValueError("Saved scan audit has invalid or duplicate sampled frame IDs")
        seen.add(fid)
        if row["accepted"]:
            try:
                _read_candidate(out/"candidates"/f"{fid:06d}.npy", fid, resolution)
            except (OSError, ValueError, KeyError, EOFError, pickle.UnpicklingError):
                recovered.append(fid)
                continue
        rows.append(row)
    _rewrite_audit(path, rows)
    return rows, recovered


def _sampled_images(cap, pending, stop, *, sparse):
    """Share candidate processing while selecting either sequential decode or seeks."""
    if not pending:
        return
    if sparse:
        for fid in pending:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, fid):
                raise OSError(f"Cannot seek to recording frame {fid}")
            ok, image = cap.read()
            if not ok:
                raise OSError(f"Could not decode requested frame {fid}")
            yield fid, image
        return
    first = pending[0]
    if not cap.set(cv2.CAP_PROP_POS_FRAMES, first):
        raise OSError(f"Cannot seek to recording frame {first}")
    wanted = set(pending)
    for fid in range(first, stop):
        if not cap.grab():
            raise OSError(f"Decode stopped at frame {fid} before expected frame {stop}")
        if fid in wanted:
            ok, image = cap.retrieve()
            if not ok:
                raise OSError(f"Could not decode sampled frame {fid}")
            yield fid, image


def scan_video(video_path, references, tripod_params, distort_params, *, matcher, mask_provider,
               output_dir, config=None, fit_config=None):
    """Record accepted and rejected candidates throughout the configured video interval.

    Reference IDs and emitted frame IDs are zero-based recording indices. The mask
    provider returns native bboxes and sift_mask. All shared parameters stay fixed.
    config.frame_indices requests a sparse subset using direct seeks; otherwise the
    original interval grid is decoded sequentially. Changed shared geometry requires
    a new output directory, including when revisiting previously rejected frames.
    """
    from .masking import grass_fraction

    config = ScanConfig() if config is None else config
    if (not np.isfinite([config.interval_seconds, config.start_seconds, config.minimum_grass_fraction]).all()
            or config.interval_seconds <= 0 or config.start_seconds < 0
            or not 0 <= config.minimum_grass_fraction <= 1
            or (config.stop_seconds is not None and
                (not np.isfinite(config.stop_seconds) or config.stop_seconds <= config.start_seconds))):
        raise ValueError("Sampling interval must be positive and start time nonnegative")
    requested = None
    if config.frame_indices is not None:
        if (not isinstance(config.frame_indices, (tuple, list, np.ndarray))
                or (isinstance(config.frame_indices, np.ndarray) and config.frame_indices.ndim != 1)
                or len(config.frame_indices) == 0):
            raise ValueError("frame_indices must be a nonempty sequence of unique integer frame IDs")
        requested = list(config.frame_indices)
        if (any(isinstance(fid, bool) or not isinstance(fid, (int, np.integer)) or fid < 0 for fid in requested)
                or len(set(requested)) != len(requested)):
            raise ValueError("frame_indices must contain unique nonnegative integer frame IDs")
        requested = sorted(map(int, requested))
    video = Path(video_path).resolve()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "candidates").mkdir(exist_ok=True)
    reference_rows = list(references)
    reference_ids = [row.get("index", row.get("frame_id")) for row in reference_rows]
    if (any(isinstance(fid, bool) or not isinstance(fid, (int, np.integer)) or fid < 0 for fid in reference_ids)
            or len(set(reference_ids)) != len(reference_ids)):
        raise ValueError("References require distinct nonnegative integer frame IDs")
    references = {int(fid): row for fid, row in zip(reference_ids, reference_rows, strict=True)}
    if not references:
        raise ValueError("Reference frames are required")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"Cannot open video {video}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = (int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        if not np.isfinite(fps) or fps <= 0 or total <= 0 or min(width, height) <= 0:
            raise ValueError("The recording requires valid FPS and frame count")
        step = max(1, int(round(fps * config.interval_seconds)))
        start = int(round(config.start_seconds * fps))
        stop = total if config.stop_seconds is None else min(total, int(round(config.stop_seconds*fps)))
        if stop <= start:
            raise ValueError("The sampling time interval is empty")
        if requested is not None and any(fid < start or fid >= stop for fid in requested):
            raise ValueError("Requested frame_indices must lie within the recording and configured time interval")
        config_binding = asdict(config)
        # Keep existing v2 full-scan manifests byte-for-byte compatible in meaning.
        # Explicit subsets bind their normalized IDs; None adds no new schema field.
        if requested is None:
            config_binding.pop("frame_indices")
        else:
            config_binding["frame_indices"] = requested
        manifest = dict(format=_SCAN_FORMAT, video=str(video), bytes=video.stat().st_size, mtime_ns=video.stat().st_mtime_ns,
                        fps=fps, frames=total, resolution=[height, width], start=start, stop=stop, stride=step,
                        config=config_binding, fit_config=asdict(fit_config) if fit_config else None,
                        ptz_implementation=_source_signature(fit_candidate_ptz), geometry_sources=_geometry_signature(),
                        reference_ids=list(references), reference_sha256=_reference_signature(references),
                        matcher=_component_signature(matcher, ("top_k", "max_keypoints", "max_matches", "min_matches",
                            "retrieval_neighbors", "retrieval_distance", "resize", "grass_fraction", "pitch_half_size",
                            "reference_mode")),
                        mask_provider=_component_signature(mask_provider, ("graphics_rectangles",)),
                        tripod_params=np.asarray(tripod_params).tolist(),
                        distort_params=np.asarray(distort_params).tolist())
        manifest_file = out / "scan_input.json"
        if not manifest_file.exists() and ((out / "candidates.jsonl").exists() or any((out/"candidates").iterdir())):
            raise ValueError("Existing scan output has no binding manifest; choose a new output directory")
        if manifest_file.exists() and json.loads(manifest_file.read_text(encoding="utf8")) != manifest:
            raise ValueError("Scan settings differ from the saved run; choose a new output directory")
        _write_json(manifest_file, manifest)
        audit_path = out / "candidates.jsonl"
        rows, recovered = _resume_rows(audit_path, out, start, stop, step, (height, width),
                                       None if requested is None else set(requested))
        done = {r["frame_id"] for r in rows}
        schedule = range(start, stop, step) if requested is None else requested
        pending = [fid for fid in schedule if fid not in done]
        if pending:
            (out/"scan_complete.json").unlink(missing_ok=True)
        elapsed = perf_counter()
        with audit_path.open("a", encoding="utf8", buffering=1) as log:
            for frame_index, image in _sampled_images(cap, pending, stop, sparse=requested is not None):
                tic = perf_counter()
                fraction = grass_fraction(image)
                audit = dict(frame_id=frame_index, time_seconds=frame_index/fps, grass_fraction=fraction,
                             accepted=False, reason="low_grass")
                if frame_index in references:
                    audit["reason"] = "existing_reference"
                elif fraction >= config.minimum_grass_fraction:
                    masks = mask_provider(image)
                    from .masking import exclusion_mask
                    boxes, blocked = exclusion_mask(image, masks["bboxes"], extra_mask=masks["sift_mask"])
                    observations, features, retrieval = matcher.match(image, blocked, frame_index)
                    seeds = [camera_params_from_K_w2c(r["K"], r["w2c"], height) for r in observations]
                    solved = fit_candidate_ptz((height,width), observations, tripod_params, distort_params,
                                               seeds, config=fit_config)
                    audit["retrieval"] = retrieval
                    audit["reason"] = "insufficient_correspondences" if solved is None else "ptz_rejected"
                    if solved is not None:
                        audit["quality"] = solved.quality
                        audit["camera_params"] = solved.camera_params.tolist()
                        audit["focal_over_height"] = float(solved.K[0,0]/height)
                        audit["pan_deg"] = float(np.degrees(solved.camera_params[1]))
                        audit["fov_deg"] = float(np.degrees(solved.camera_params[0]))
                        if solved.accepted:
                            audit.update(accepted=True, reason="accepted")
                            score = (solved.quality["unique_matches"]+3*solved.quality["spatial_cells"]
                                     -5*solved.quality["holdout_median_px"])
                            audit["selection_score"] = float(score)
                            record = dict(index=frame_index, frame_id=frame_index, time_seconds=frame_index/fps,
                                          K=solved.K, w2c=solved.w2c, dist_coeffs=solved.dist_coeffs,
                                          camera_params=solved.camera_params, loc_feats=features,
                                          bboxes=boxes, quality=solved.quality, selection_score=float(score),
                                          sift_mask_shape=blocked.shape,
                                          sift_mask_packbits=np.packbits(blocked.reshape(-1)),
                                          reference_matches=solved.matches)
                            _save_candidate(out / "candidates" / f"{frame_index:06d}.npy", record)
                audit["seconds"] = perf_counter()-tic
                log.write(json.dumps(audit, default=_json_value)+"\n")
                rows.append(audit)
                if len(rows) % 50 == 0:
                    print(json.dumps(dict(processed=len(rows), accepted=sum(r["accepted"] for r in rows),
                                          video_minutes=frame_index/fps/60,
                                          elapsed_seconds=perf_counter()-elapsed)), flush=True)
        rows.sort(key=lambda row: row["frame_id"])
        _rewrite_audit(audit_path, rows)
        complete = dict(samples=len(rows), accepted=sum(r["accepted"] for r in rows),
                        video_frames=total, last_index=stop-1 if requested is None else requested[-1],
                        recovered_candidate_ids=recovered, elapsed_this_run_seconds=perf_counter()-elapsed)
        if requested is not None:
            complete.update(sampling_mode="frame_indices", requested_frame_indices=requested,
                            requested_frame_count=len(requested), full_recording_scan=False)
        _write_json(out / "scan_complete.json", complete)
        return rows
    finally:
        cap.release()


def load_selected_frames(video_path, output_dir, selected):
    """Materialize original recording pixels and edges for calibrate_keyframes."""
    video = Path(video_path).resolve()
    manifest = json.loads((Path(output_dir)/"scan_input.json").read_text(encoding="utf8"))
    if (manifest.get("format") != _SCAN_FORMAT or manifest["video"] != str(video)
            or manifest["bytes"] != video.stat().st_size or manifest["mtime_ns"] != video.stat().st_mtime_ns):
        raise ValueError("Selected frames must use the original recording and scan format")
    selected = list(selected)
    ids = [row["frame_id"] for row in selected]
    if (any(isinstance(fid, bool) or not isinstance(fid, (int, np.integer)) or fid < 0 for fid in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Selected frame IDs must be distinct nonnegative integers")
    requested = manifest["config"].get("frame_indices")
    if requested is not None and not set(ids).issubset(requested):
        raise ValueError("Selected frame IDs are outside the requested scan subset")
    capture = cv2.VideoCapture(str(video))
    frames, matches = [], []
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open video {video_path}")
        for chosen in sorted(selected, key=lambda r:r["frame_id"]):
            fid = int(chosen["frame_id"])
            record = _read_candidate(Path(output_dir)/"candidates"/f"{fid:06d}.npy", fid, manifest["resolution"])
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, fid):
                raise OSError(f"Cannot seek to recording frame {fid}")
            ok, image = capture.read()
            if not ok:
                raise OSError(f"Cannot reload recording frame {fid}")
            h, w = image.shape[:2]
            blocked = _candidate_mask(record, (h,w))
            frames.append(dict(record, image_bgr=image, sift_mask=blocked,
                               kpidx=np.empty(0,dtype=np.int64),pts2d=np.empty((0,2)),pts3d=np.empty((0,3))))
            for edge in record["reference_matches"]:
                matches.append(dict(frame_id_i=int(edge["ref_id"]), frame_id_j=fid,
                                    pts_cur=edge["reference_xy"], pts_nb=edge["query_xy"]))
        return frames, matches
    finally:
        capture.release()
