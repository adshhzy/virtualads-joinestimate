"""Match distributed SIFT on visible pitch areas, including partially overlapping PTZ views."""
import argparse
from itertools import combinations
from pathlib import Path

import cv2
import networkx as nx
import numpy as np
import torch
from lightglue import LightGlue
from lightglue.sift import sift_to_rootsift
from tqdm import tqdm

from joint_refine_estimate import find_frame_path, load_warmup_data
from match_frames import camera_gate, camera_neighbor_pairs, saved_features, warp_error
from sift_occlusions import clean_match_records, frame_occlusions, occlusion_mask, resolve_mask_dir, valid_points
from utils import project, undistort_2d_points, unproject


GRID = np.array([8, 6])


def cells(points, size):
    ij = np.clip((points / size * GRID).astype(int), 0, GRID - 1)
    return ij[:, 0] + GRID[0] * ij[:, 1]


def image_size(frame):
    stored = frame.get("loc_feats", frame.get("loc_feat"))
    return torch.as_tensor(stored["image_size"], device="cpu").numpy().reshape(2)


def pitch_mask(frame, image, blocked=None):
    """Ground intersection, grass neighborhood, player boxes and this broadcast's graphics."""
    h, w = image.shape[:2]
    x, y = np.meshgrid(np.arange(0, w, 8) + 3.5, np.arange(0, h, 8) + 3.5)
    xy = np.stack([x.ravel(), y.ravel()], axis=1)
    world, front = unproject(xy, frame["K"], frame["w2c"], frame["dist_coeffs"], grounding=True)
    inside = front & (np.abs(world[:, :2]) <= [52.5, 34.]).all(axis=1)
    field = cv2.resize(inside.reshape(x.shape).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    b, g, r = cv2.split(image.astype(np.int16))
    grass = (g - b >= 12) & (g - r >= -3) & (r - b >= 5)
    # Narrow white stripes are valid if surrounded by grass.
    neighborhood = cv2.blur(grass.astype(np.float32), (31, 31))
    white = (np.minimum(np.minimum(b, g), r) >= 110) & (np.maximum.reduce([b, g, r]) - np.minimum.reduce([b, g, r]) < 35)
    eligible = field & (neighborhood >= .65) & (grass | white)
    if blocked is None:
        blocked = occlusion_mask(frame)
    if blocked.shape != (h, w):
        raise ValueError("SIFT occlusion mask must match the native frame.")
    return (eligible & ~blocked).astype(np.uint8)


def feature_pool(frame, image, device, quota=30, blocked=None, *, supplement=True):
    """Re-evaluate original peripheral descriptors and fill only underpopulated pitch cells."""
    mask = pitch_mask(frame, image, blocked)
    h, w = mask.shape
    size = np.array([w, h])
    stored = frame.get("loc_feats", frame.get("loc_feat"))
    # The saved mask includes a central crop. All recovered descriptors must pass
    # normal validity checks and the new photographic and field-of-play mask.
    full = {k: v for k, v in stored.items() if k != "local_features_mask"}
    full = saved_features({**frame, "loc_feats": full}, "cpu")
    if not np.array_equal(full["image_size"][0].numpy(), size):
        raise ValueError(f"Frame {frame['index']}: PNG size differs from cached keypoints")
    cache = {k: v[0].numpy() for k, v in full.items() if k != "image_size"}
    xy = cache["keypoints"]
    ix, iy = np.clip(np.rint(xy).astype(int), 0, size - 1).T
    cache_valid = mask[iy, ix] != 0
    cache = {k: v[cache_valid] for k, v in cache.items()}
    # Some exports hold the integer-scale OpenCV histogram (L2 norm ~512).
    # LightGlue expects RootSIFT, as supplied by the normal unit-norm cache.
    descriptors = torch.from_numpy(cache["descriptors"])
    raw = (descriptors.norm(dim=1) > 2) & (descriptors.amin(dim=1) >= 0)
    if raw.any():
        descriptors[raw] = sift_to_rootsift(descriptors[raw])
    xy = cache["keypoints"]
    cached_cells = cells(xy, size)
    cached = []
    for ci in np.unique(cached_cells):
        indices = np.where(cached_cells == ci)[0]
        # Maintain cached point order, remove multiple orientations at one pixel.
        _, first = np.unique(np.rint(xy[indices]), axis=0, return_index=True)
        indices = indices[np.sort(first)]
        cached.extend(indices[:quota].tolist())
    cache = {k: v[cached] for k, v in cache.items()}
    xy = cache["keypoints"]
    counts = np.bincount(cells(xy, size), minlength=GRID.prod())
    eligible = cv2.resize(mask.astype(np.float32), tuple(GRID), interpolation=cv2.INTER_AREA).ravel() >= .10
    sparse = eligible & (counts < quota)
    n_cache = len(xy)
    if supplement and sparse.any():
        # Detect on the original image. Masking only the detector keeps true
        # pixel intensities around the measured keypoint for its descriptor.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        detector = cv2.SIFT_create(contrastThreshold=.015, nOctaveLayers=4)
        keypoints = detector.detect(gray, (mask * 255).astype(np.uint8))
        points = np.array([k.pt for k in keypoints], dtype=np.float32).reshape(-1, 2)
        native_cells = cells(points, size)
        valid_native = valid_points(points, mask == 0)
        # Reserve every cached endpoint and avoid co-located descriptors.
        proximity = np.zeros_like(mask)
        for pt in np.rint(xy).astype(int):
            cv2.circle(proximity, tuple(pt), 5, 1, -1)
        chosen = []
        for k in sorted(range(len(keypoints)), key=lambda i: -keypoints[i].response):
            ci = native_cells[k]
            if valid_native[k] and sparse[ci] and counts[ci] < quota:
                x, y = np.clip(np.rint(points[k]).astype(int), 0, size-1)
                if not proximity[y, x]:
                    chosen.append(keypoints[k])
                    counts[ci] += 1
                    cv2.circle(proximity, (x, y), 5, 1, -1)
        if chosen:
            chosen, desc = detector.compute(gray, chosen)
            fresh = dict(keypoints=np.array([k.pt for k in chosen]), scales=np.array([k.size for k in chosen]),
                         oris=np.deg2rad([k.angle for k in chosen]),
                         descriptors=sift_to_rootsift(torch.from_numpy(desc)).numpy())
            cache = {k: np.concatenate([v, fresh[k]]).astype(np.float32) for k, v in cache.items()}
    features = {k: torch.as_tensor(v, device=device, dtype=torch.float32)[None].contiguous() for k, v in cache.items()}
    features["image_size"] = full["image_size"].to(device)
    origin = np.arange(len(cache["keypoints"])) >= n_cache
    stats = dict(frame_id=int(frame["index"]), original_eligible=len(cached_cells), cached=n_cache,
                 supplemented=int(origin.sum()), eligible_cells=int(eligible.sum()),
                 sparse_cells_before=int(sparse.sum()), covered_after=int((eligible & (counts > 0)).sum()))
    return features, origin, stats


def footprints(frames):
    # Equal-ground-area samples avoid image foreshortening bias. Only front-facing
    # samples within both distorted frame bounds count as visible pitch.
    x, y = np.meshgrid(np.arange(-52., 53.), np.arange(-33.5, 34.))
    world = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    masks = []
    for f in frames:
        size = image_size(f)
        xy = project(world, f["K"], f["w2c"], f["dist_coeffs"])
        masks.append(((world @ f["w2c"][2, :3] + f["w2c"][2, 3]) > 0) & ((xy >= 0) & (xy < size)).all(1))
    return masks


def overlap_pairs(frames):
    masks = footprints(frames)
    ids = [int(f["index"]) for f in frames]
    info, chosen = {}, set()
    for i0, j0 in combinations(range(len(frames)), 2):
        i, j = (i0, j0) if ids[i0] < ids[j0] else (j0, i0)
        axes = [frames[k]["w2c"][2, :3] for k in (i, j)]
        angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(*axes)), np.dot(*axes)))
        common = int((masks[i] & masks[j]).sum())
        a, b = (common / max(1, int(masks[k].sum())) for k in (i, j))
        info[i, j] = dict(look_angle_deg=float(angle), field_overlap_i=a, field_overlap_j=b,
                          field_iou=common / max(1, int((masks[i] | masks[j]).sum())),
                          partial=bool(min(a, b) >= .10 and max(a, b) <= .90 and angle >= 3.))
    for i, j, _ in camera_neighbor_pairs(frames, 3, 5.):
        chosen.add((i, j))
    for k in range(len(frames)):
        incident = [edge for edge, d in info.items() if k in edge and d["partial"]]
        # Several amounts of shared turf, in both directions of pan; retain a
        # second candidate per band in case players or weak texture spoil one.
        for direction in (-1, 1):
            side = [e for e in incident if direction * (frames[e[0]+e[1]-k]["pan_deg"] - frames[k]["pan_deg"]) >= 0]
            for target in (.25, .48, .67):
                by_overlap = sorted(side, key=lambda e: (abs(info[e]["field_iou"] - target), ids[e[0]], ids[e[1]]))
                chosen.update(by_overlap[:2])
    return [(i, j, info[i, j]) for i, j in sorted(chosen, key=lambda e: (ids[e[0]], ids[e[1]]))], info


def balanced_inliers(xy0, xy1, scores, size0, size1, max_points):
    ids0, ids1 = cells(xy0, size0), cells(xy1, size1)
    counts0, counts1 = np.zeros(GRID.prod(), int), np.zeros(GRID.prod(), int)
    active = np.ones(len(scores), bool)
    kept = []
    while active.any() and len(kept) < max_points:
        # Prefer the worst-covered of the TWO endpoints, using confidence on ties.
        penalty = np.maximum(counts0[ids0], counts1[ids1]) + .25*(counts0[ids0]+counts1[ids1])
        idx = int(np.argmax(np.where(active, -penalty + .1*scores, -np.inf)))
        kept.append(idx)
        counts0[ids0[idx]] += 1
        counts1[ids1[idx]] += 1
        active &= ((np.linalg.norm(xy0-xy0[idx], axis=1) >= 8.) &
                   (np.linalg.norm(xy1-xy1[idx], axis=1) >= 8.))
    return np.array(kept, dtype=int)


def verify_pair(first, second, xy0, xy1, scores, max_points, threshold, prior):
    if len(scores) < 10:
        return None
    p0, p1 = [undistort_2d_points(xy, f["K"], f["dist_coeffs"]) for xy, f in [(xy0, first), (xy1, second)]]
    valid = np.flatnonzero(camera_gate(first, second, p0, p1, prior))
    if len(valid) < 10:
        return None
    H, inliers = cv2.findHomography(p0[valid], p1[valid], cv2.USAC_MAGSAC, threshold, maxIters=5000, confidence=.999)
    if H is None or inliers is None or np.linalg.matrix_rank(H) != 3:
        return None
    error = np.maximum(warp_error(H, p0[valid], p1[valid]), warp_error(np.linalg.inv(H), p1[valid], p0[valid]))
    valid = valid[(inliers.ravel() != 0) & (error <= threshold)]
    sizes = [image_size(f) for f in (first, second)]
    kept = valid[balanced_inliers(xy0[valid], xy1[valid], scores[valid], *sizes, max_points)]
    if len(kept) < 10:
        return None
    for xy, size in zip([xy0, xy1], sizes):
        pts = xy[kept]
        if len(np.unique(cells(pts, size))) < 4 or cv2.contourArea(cv2.convexHull(pts)) < .007 * size.prod():
            return None
    errors = np.maximum(warp_error(H, p0[kept], p1[kept]), warp_error(np.linalg.inv(H), p1[kept], p0[kept]))
    return kept, errors


def select_graph(records, frames):
    # Preserve strong bridges across otherwise disjoint regions and allocate
    # a modest number of near, intermediate and wide baselines to each camera.
    graph = nx.Graph()
    graph.add_nodes_from(int(f["index"]) for f in frames)
    for r in records:
        a, b = r["frame_id_i"], r["frame_id_j"]
        graph.add_edge(a, b, weight=r["num_matches"] + r["cell_support"] * 2 - np.median(r["symmetric_error_px"]), record=r)
    selected = {tuple(sorted(e)) for e in nx.maximum_spanning_edges(graph, data=False)}
    for fid in graph.nodes:
        adjacent = [graph.edges[fid, mate]["record"] for mate in graph.neighbors(fid)]
        for target, n in [(1., 2), (.55, 2), (.28, 2)]:
            candidates = [r for r in adjacent if (not r["partial"] if target == 1. else r["partial"])]
            quality = lambda r: (abs(target-r["field_iou"]) + .09 * (1 - min(1., r["num_matches"]/48.))
                                  - .002 * r["cell_support"], -r["num_matches"], r["frame_id_i"], r["frame_id_j"])
            for r in sorted(candidates, key=quality)[:n]:
                selected.add((r["frame_id_i"], r["frame_id_j"]))
    return [r for r in records if (r["frame_id_i"], r["frame_id_j"]) in selected]


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(193)
    torch.set_num_threads(2)
    frames = load_warmup_data(args.data_dir)
    masks = frame_occlusions(frames, resolve_mask_dir(args.data_dir, args.sift_mask_dir))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pools, origins, feature_stats = [], [], []
    for frame in tqdm(frames, desc="Measuring full-frame pitch features"):
        path = find_frame_path(args.frame_dir, frame["index"])
        if path is None:
            raise FileNotFoundError(f"No original for frame {frame['index']}")
        feat, origin, stats = feature_pool(frame, cv2.imread(path), device, blocked=masks[int(frame["index"])],
                                           supplement=not getattr(args, "no_supplement", False))
        pools.append(feat)
        origins.append(origin)
        feature_stats.append(stats)
    candidates, overlap = overlap_pairs(frames)
    matcher = LightGlue(features="sift").eval().to(device)
    records = []
    for i, j, meta in tqdm(candidates, desc="Matching overlapping pitch views"):
        if not (len(origins[i]) and len(origins[j])):
            continue
        result = matcher({"image0": pools[i], "image1": pools[j]})
        indices = result["matches"][0].cpu().numpy()
        scores = result["scores"][0].cpu().numpy()
        xy0, xy1 = [pools[k]["keypoints"][0].cpu().numpy()[idx] for k, idx in [(i, indices[:,0]), (j, indices[:,1])]]
        verified = verify_pair(frames[i], frames[j], xy0, xy1, scores, args.max_per_edge, args.ransac_px, args.prior_px)
        if verified is None:
            continue
        kept, errors = verified
        cell_count = min(len(np.unique(cells(xy[kept], pools[k]["image_size"][0].cpu().numpy())))
                         for k, xy in ((i, xy0), (j, xy1)))
        records.append(dict(frame_id_i=int(frames[i]["index"]), frame_id_j=int(frames[j]["index"]), **meta,
                            num_raw_matches=len(scores), num_matches=len(kept),
                            pts_cur=xy0[kept], pts_nb=xy1[kept], scores=scores[kept],
                            native_i=origins[i][indices[kept,0]], native_j=origins[j][indices[kept,1]],
                            symmetric_error_px=errors, cell_support=cell_count))
    records = clean_match_records(records, masks, min_matches=10)
    selected = select_graph(records, frames)
    if not selected:
        raise RuntimeError("No distributed pitch matches passed geometry and support checks")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(dir=args.output.parent, suffix=".npy", delete=False) as stage:
        temp = Path(stage.name)
    try:
        np.save(temp, np.asarray(selected, dtype=object))
        temp.replace(args.output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"{len(selected)} edges / {sum(r['num_matches'] for r in selected)} observations saved to {args.output}", flush=True)
    from analysis.spatial_match_quality import report
    report(frames, selected, overlap, args, feature_stats, len(candidates), len(records))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--frame-dir", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--reference", type=Path, required=True, help="Existing matching result for side-by-side diagnostics")
    p.add_argument("--sift-mask-dir", type=Path, help="Additional native occlusion PNGs, nonzero pixels are blocked.")
    p.add_argument("--max-per-edge", type=int, default=48)
    p.add_argument("--ransac-px", type=float, default=3.)
    p.add_argument("--prior-px", type=float, default=80.)
    p.add_argument("--no-supplement", action="store_true",
                   help="Use existing full-frame cached SIFT only; skip OpenCV feature extraction.")
    args = p.parse_args()
    if args.output.resolve() == args.reference.resolve():
        p.error("Use a separate path for the new graph")
    if args.max_per_edge < 10 or not 0 < args.ransac_px <= args.prior_px:
        p.error("Require >=10 matches per edge and positive geometry thresholds")
    run(args)


if __name__ == "__main__":
    main()
