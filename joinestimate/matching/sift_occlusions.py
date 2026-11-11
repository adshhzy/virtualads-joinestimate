"""Exclude SIFT correspondences touching people or broadcast masks in either native image."""
import json
from pathlib import Path

import cv2
import numpy as np


# Normalized regions used by this broadcast's spatial matcher.
BROADCAST_REGIONS = ((.035, 0., .185, .16), (.57, 0., 1., .20),
                     (.775, .70, .99, .935))
TICKER_FALLBACK = (0., .935, 1., 1.)
PER_MATCH = ("pts_cur", "pts_nb", "scores", "native_i", "native_j", "symmetric_error_px", "residual_weights")


def resolve_mask_dir(data_dir, requested=None):
    if requested is not None:
        folder = Path(requested)
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing SIFT occlusion-mask directory: {folder}")
        return folder
    data_dir = Path(data_dir)
    for folder in (data_dir/"sift_broadcast_masks", data_dir.parent/"sift_broadcast_masks"):
        if folder.is_dir():
            return folder
    return None


def image_size(frame):
    stored = frame.get("loc_feats", frame.get("loc_feat")) or {}
    if "image_size" in stored:
        size = stored["image_size"]
        if hasattr(size, "detach"):
            size = size.detach().cpu().numpy()
        wh = np.asarray(size, dtype=float).reshape(2)
    elif frame.get("width") is not None and frame.get("height") is not None:
        wh = np.array([frame["width"], frame["height"]], dtype=float)
    else:
        wh = np.asarray(frame["K"])[:2, 2] * 2
    if not np.isfinite(wh).all() or (wh < 1).any():
        raise ValueError(f"Invalid SIFT image size for frame {frame['index']}")
    return tuple(np.rint(wh).astype(int))


def bbox_mask(w, h, boxes):
    """Rasterize native xyxy boxes with the SIFT pipeline's 7 px margin."""
    mask = np.zeros((h, w), dtype=np.uint8)
    if boxes is not None:
        for box in np.asarray(boxes).reshape(-1, 4):
            if np.isfinite(box).all():
                x0,y0,x1,y1 = np.rint(box + [-7,-7,7,7]).astype(int)
                cv2.rectangle(mask, (x0,y0), (x1,y1), 1, -1)
    return mask


def occlusion_mask(frame, mask_dir=None, ticker_reviewed=False):
    """True pixels are blocked. Optional per-frame PNGs add to the built-in exclusions."""
    w, h = image_size(frame)
    mask = bbox_mask(w, h, frame.get("bboxes", frame.get("bbox")))
    regions = BROADCAST_REGIONS if ticker_reviewed else (*BROADCAST_REGIONS, TICKER_FALLBACK)
    for left,top,right,bottom in regions:
        mask[int(top*h):int(np.ceil(bottom*h)), int(left*w):int(np.ceil(right*w))] = 1
    if mask_dir is not None:
        fid = int(frame["index"])
        names = dict.fromkeys((f"{fid:05d}.png", f"{fid}.png"))
        for name in names:
            path = Path(mask_dir)/name
            if not path.is_file():
                continue
            extra = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if extra is None or extra.ndim != 2 or extra.shape != mask.shape:
                raise ValueError(f"Expected a {w}x{h} single-channel occlusion mask: {path}")
            mask[extra != 0] = 1
    return mask.astype(bool)


def frame_occlusions(frames, mask_dir=None):
    reviewed=set()
    manifest=Path(mask_dir)/"manifest.json" if mask_dir is not None else None
    if manifest is not None and manifest.is_file():
        record=json.loads(manifest.read_text(encoding="utf-8"))
        if record.get("ticker_review_complete"):
            for r in record["frames"]:
                fid=int(r["frame_id"])
                if (Path(mask_dir)/f"{fid:05d}.png").is_file():
                    reviewed.add(fid)
    return {int(f["index"]): occlusion_mask(f,mask_dir,int(f["index"]) in reviewed) for f in frames}


def valid_points(points, mask):
    """Check native pixel centers. Round once for cached, newly detected, and replayed points."""
    xy = np.asarray(points)
    if xy.size == 0:
        return np.empty(0, dtype=bool)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("Expected N×2 SIFT image coordinates")
    h,w = mask.shape
    valid = np.isfinite(xy).all(axis=1) & ((xy >= 0) & (xy < [w,h])).all(axis=1)
    ij = np.clip(np.rint(xy[valid]).astype(int), 0, [w-1,h-1])
    valid[valid] = ~mask[ij[:,1],ij[:,0]].astype(bool)
    return valid


def valid_matches(p,q,mask_i,mask_j):
    if len(p) != len(q):
        raise ValueError("Mismatched SIFT endpoint counts")
    return valid_points(p, mask_i) & valid_points(q, mask_j)


def clean_match_records(records,masks,min_matches=0):
    """Filter both ends before accepting a pair. Keep scores, residual weights and provenance aligned."""
    cleaned=[]
    for r in records:
        a,b=int(r["frame_id_i"]),int(r["frame_id_j"])
        if a not in masks or b not in masks:
            # Other recordings may be present when estimating a subset of frames.
            continue
        keep=valid_matches(r["pts_cur"],r["pts_nb"],masks[a],masks[b])
        count=int(keep.sum())
        if count < min_matches:
            continue
        record=dict(r,num_matches=count)
        for field in PER_MATCH:
            if field in r and r[field] is not None:
                v=np.asarray(r[field])
                if v.ndim == 0 or len(v) != len(keep):
                    raise ValueError(f"SIFT {field} length differs from the endpoints in {a}/{b}")
                record[field]=v[keep]
        cleaned.append(record)
    return cleaned
