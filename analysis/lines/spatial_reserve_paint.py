"""Freeze reserve paint readings from original photos alone, then score explicitly named fits."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analysis.lines.lower_line_transects import read_stripe

DATA = Path("D:/work_data/virtualAds_data")
BASE = DATA / "joint_refine_result_corners_v4"
OUT = DATA / "joint_refine_result_spatial_width"
NEAR = "Side line bottom"
CIRCLE = "Middle circle"
LEFT = "Big rect. left bottom"
RIGHT = "Big rect. right bottom"

# Approximate guides were traced by eye on the native photos, never on fitted overlays.
# Only the center of actual raw RGB paint can produce a final observation.
GUIDES = {
    (39934, NEAR): [(0,1014), (960,1019), (1920,1046)],
    (52006, NEAR): [(0,925), (960,957), (1920,1022)],
    (52038, NEAR): [(0,889), (960,934), (1920,1010)],
    (52055, NEAR): [(0,874), (960,925), (1920,1018)],
    (52104, NEAR): [(0,840), (960,908), (1920,1024)],
    (39934, CIRCLE): [(800,465), (990,500), (1240,516), (1470,506), (1640,480)],
    (8442, CIRCLE): [(790,760), (1000,789), (1240,796), (1470,790), (1700,752)],
    (52104, LEFT): [(0,618), (166,635)],
    (12124, LEFT): [(0,772), (121,781)],
    (65567, LEFT): [(20,785), (470,819)],
    (13777, LEFT): [(20,599), (470,645)],
    (8773, RIGHT): [(1535,942), (1850,918)],
    (152657, RIGHT): [(1830,686), (1910,676)],
    (14344, RIGHT): [(1335,788), (1880,733)],
    (14414, RIGHT): [(1020,913), (1830,831)],
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def original_points(base, out):
    previous, sift = defaultdict(list), defaultdict(list)
    for name in ["straight_points", "circle_points", "global_points", "corner_points"]:
        with (base/"comparison"/f"{name}.csv").open(encoding="utf-8-sig") as stream:
            for r in csv.DictReader(stream):
                previous[int(r["frame_id"])].append((float(r["x"]), float(r["y"])))
    cache = np.load(base/"analysis/solver_benchmark/problem.npy", allow_pickle=True).item()
    kw = cache["estimate_kwargs"]
    for i, fid in enumerate(cache["frame_ids"]):
        previous[fid].extend(kw["gb_matching_dict"]["pts2d"][i])
        for mark in kw["paired_lines_lst"][i].values():
            previous[fid].extend(mark["2d_pts"])
    for path in [base.parent/"warmup_matching_result/match_result.npy",out/"matching/match_result.npy"]:
        for r in np.load(path, allow_pickle=True):
            if r["num_matches"] >= 10:
                sift[r["frame_id_i"]].extend(r["pts_cur"])
                sift[r["frame_id_j"]].extend(r["pts_nb"])
    return {fid:(cKDTree(previous[fid]),cKDTree(sift[fid])) for fid in previous}


def read_candidate(rgb, x, expected_y):
    # A thin continuous white stripe with both edges facing grass. Independently
    # compare half-height center vs opposing-gradient midpoint on five scanlines.
    hint = int(round(expected_y))
    column = np.median(rgb[hint-18:hint+19,x-3:x+4].min(axis=2), axis=1)
    seed = hint - 18 + int(np.argmax(gaussian_filter1d(column.astype(float), .65)))
    reads = np.array([read_stripe(rgb, x+off, seed) for off in (-6,-3,0,3,6)])
    half, grad, width = np.median(reads, axis=0)
    spread = np.ptp(reads[:,0])
    method_delta = abs(half-grad)
    if abs(half-hint) > 16 or spread > 2.6 or method_delta > .95:
        raise ValueError("ambiguous continuity or method")
    return dict(x=float(x), y=float(half), gradient_y=float(grad), width_px=float(width),
                five_scan_spread_px=float(spread), method_delta_px=float(method_delta))


def freeze(data, out):
    dest = out/"reserve"
    dest.mkdir(parents=True, exist_ok=True)
    frozen = dest/"frozen_sites.json"
    if frozen.exists():
        raise FileExistsError(f"Already frozen: {frozen}")
    exclusions = original_points(data/BASE.name, out)
    ids = {key[0] for key in GUIDES}
    boxes = {}
    for path in (data/"warmup_frames_dir").glob("*.npy"):
        f = np.load(path, allow_pickle=True).item()
        if f["index"] in ids:
            boxes[f["index"]] = np.array(f.get("bboxes", [])).reshape(-1,4)
    output, audits, images, hashes = [], [], {}, {}
    for (fid,label), guide in GUIDES.items():
        path = data/"warmup_frames"/f"{fid:05d}.png"
        if fid not in images:
            images[fid] = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            hashes[fid] = digest(path)
        rgb = images[fid]
        h,w = rgb.shape[:2]
        old,new = exclusions[fid]
        failure = Counter()
        candidates = []
        guide_x, guide_y = np.array(guide).T
        for x in range(max(24, guide_x[0]+12),min(w-20,guide_x[-1]-12),12):
            expect = float(np.interp(x,guide_x,guide_y))
            try:
                obs = read_candidate(rgb,x,expect)
            except ValueError as e:
                failure[str(e)] += 1
                continue
            y = obs["y"]
            if any(l-12<=x<=r+12 and t-12<=y<=b+12 for l,t,r,b in boxes[fid]):
                failure["player"] += 1
                continue
            if .77*w < x and .70*h < y < .935*h:
                failure["broadcast overlay exclusion"] += 1
                continue
            dpaint,dsift = (float(tree.query([x,y])[0]) for tree in (old,new))
            if min(dpaint,dsift) < 64:
                failure["within 64 px of existing paint/global or SIFT endpoint"] += 1
                continue
            candidates.append(dict(frame_id=fid,label=label,**obs,min_paint_global_px=dpaint,min_sift_px=dsift))
        accepted = []
        # Prefer the greatest separation from any existing constraint, then the
        # clearest reproducible center. Permit at most two stations per marking.
        for row in sorted(candidates, key=lambda r:(-min(r["min_paint_global_px"],r["min_sift_px"]),r["method_delta_px"],r["x"])):
            if all(np.hypot(row["x"]-q["x"],row["y"]-q["y"]) >= 160 for q in accepted):
                accepted.append(row)
            if len(accepted) == 2:
                break
        output.extend(accepted)
        audits.append(dict(frame_id=fid,label=label,surviving_candidates=len(candidates),
                           accepted=len(accepted),rejected=dict(failure)))
    spec = dict(protocol="Visual guides traced on unannotated photos. Scan every 12 px. Max 16 px from raw guide. "
                         "Bilateral grass contrast >12; stripe width 1.25–12 px; five-column spread <=2.6 px; "
                         "half-height versus edge-gradient center <=0.95 px; player, graphics exclusions; "
                         ">=64 px to all previous paint, original global and either fitted SIFT graph's endpoints, "
                         ">=160 px between chosen sites on each frame/mark. Rank by clearance; no candidate camera.",
                source_sha256=hashes, points=output, audit=audits)
    frozen.write_text(json.dumps(spec,indent=2,ensure_ascii=False),encoding="utf-8")
    (dest/"frozen_sites.sha256").write_text(digest(frozen)+"  frozen_sites.json\n",encoding="ascii")
    tiles = []
    for r in output:
        x,y = int(r["x"]),int(round(r["y"]))
        im = images[r["frame_id"]]
        raw = im[max(0,y-20):min(im.shape[0],y+21),x-60:x+61].copy()
        crop = cv2.resize(raw,(363,123),interpolation=cv2.INTER_NEAREST)
        label = f"{r['frame_id']} {r['label']}  ({x},{r['y']:.1f})"
        title = np.zeros((26,363,3),np.uint8)
        cv2.putText(title,label,(4,18),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
        # Keep the center of the raw stripe visible between two margin ticks.
        py = round((r["y"]-max(0,y-20)+.5)*123/raw.shape[0]-.5)
        cv2.line(crop,(0,py),(12,py),(255,215,0),1)
        cv2.line(crop,(350,py),(362,py),(255,215,0),1)
        tiles.append(np.concatenate((title,crop)))
    if tiles:
        while len(tiles)%3:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.concatenate([np.concatenate(tiles[i:i+3],axis=1) for i in range(0,len(tiles),3)])
        cv2.imwrite(str(dest/"raw_transects.jpg"),cv2.cvtColor(sheet,cv2.COLOR_RGB2BGR))
    print("Frozen",len(output),digest(frozen))
    print([(r["frame_id"],r["label"],r["accepted"],r["surviving_candidates"]) for r in audits])


def score(data, out, tags):
    from analysis.geometry.score_geometry_probe import circle_curve
    from joinestimate.geometry.pitch_result import ResultPitch
    from analysis.lines.straight_projection_errors import ProjectedSegment

    dest = out/"reserve"
    frozen = dest/"frozen_sites.json"
    checksum = (dest/"frozen_sites.sha256").read_text().split()[0]
    if checksum != digest(frozen):
        raise ValueError("Reserve pixels changed after freezing")
    selection = out/"scoring/selection.json"
    selection_sha = digest(selection)
    chosen = json.loads(selection.read_text())
    challenger = chosen.get("candidate") or chosen["diagnostic_if_no_winner"]
    if not tags:
        tags = ["old_fixed68","old_fixed65","h10_fixed65",challenger]
    spec = json.loads(frozen.read_text(encoding="utf-8"))
    for fid, sha in spec["source_sha256"].items():
        if digest(data/"warmup_frames"/f"{int(fid):05d}.png") != sha:
            raise ValueError(f"Source photo {fid} changed after freezing")
    cache = np.load(data/BASE.name/"analysis/solver_benchmark/problem.npy", allow_pickle=True).item()
    geometry = {}
    for marks in cache["estimate_kwargs"]["paired_lines_lst"]:
        for label, mark in marks.items():
            if label in [NEAR,LEFT,RIGHT]:
                geometry[label] = mark["3d_line"]
            elif label == CIRCLE:
                geometry[label] = mark["3d_circle"]
    rows, summary = [], {}
    for tag in tags:
        summary[tag] = {}
        for condition in ("full","held"):
            folder = out/"fits"/tag/condition
            model = json.loads((folder/"model.json").read_text())
            pitch = ResultPitch.read(model)
            paths = np.load(folder/"refined_frames.npy",allow_pickle=True)
            cameras = {r["frame_id"]:r for r in paths}
            scored = []
            for obs in spec["points"]:
                fid, label, xy = obs["frame_id"], obs["label"], np.array([obs["x"],obs["y"]])
                if label == CIRCLE:
                    curve = circle_curve(cameras[fid], pitch, label, geometry, model)
                    signed, u, v, _ = curve.nearest(xy)
                    error = abs(signed)
                else:
                    world = pitch.segment(geometry[label])
                    hit = ProjectedSegment(cameras[fid],world).nearest(xy)
                    if hit["endpoint"] or not hit["in_image"]:
                        raise RuntimeError("Reserve reading projects beyond the visible physical segment")
                    u,v,error = hit["x"],hit["y"],hit["dist_px"]
                scored.append(dict(tag=tag,condition=condition,frame_id=fid,label=label,x=xy[0],y=xy[1],
                                   proj_x=float(u),proj_y=float(v),error_px=float(error),dy_px=float(v-xy[1])))
            rows.extend(scored)
            groups = {"39934":[r for r in scored if r["frame_id"]==39934 and r["label"]==NEAR],
                      "52k_near":[r for r in scored if r["frame_id"]//1000==52 and r["label"]==NEAR],
                      "arc_8442":[r for r in scored if r["label"]==CIRCLE],
                      "right_box_14414":[r for r in scored if r["label"]==RIGHT]}
            result = {}
            for group, subset in groups.items():
                fids = sorted(set(r["frame_id"] for r in subset))
                result[group] = dict(readings=len(subset),frames=len(fids))
                for key in ("error_px","dy_px"):
                    result[group][key] = float(np.mean([np.mean([r[key] for r in subset if r["frame_id"]==fid])
                                                        for fid in fids]))
            summary[tag][condition] = result
    with (dest/"per_site_errors.csv").open("w",encoding="utf-8-sig",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output = dict(frozen_sites_sha256=checksum,selection_sha256=selection_sha,
                  aggregation="Equal-frame arithmetic mean of nearest physical projection distances in original pixels; dy=projection minus measured stripe center.",
                  caveats="The 39k/52k near rows are removed as whole marks in held fits. Arc and 14414 box remain auxiliary previously unseen locations on marks that may have other same-frame training sites.",
                  results=summary)
    (dest/"scores.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
    for tag in tags:
        print(tag,[(cond,[round(v["error_px"],3) for v in groups.values()]) for cond,groups in summary[tag].items()])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["freeze","score"])
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--tags",nargs="+")
    args=parser.parse_args()
    if args.stage=="freeze":
        freeze(args.data,args.out)
    else:
        score(args.data,args.out,args.tags)
