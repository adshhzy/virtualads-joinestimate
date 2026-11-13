"""Render the actual old/new full-fit camera, global, SIFT and line observations for all 52 frames."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from joinestimate.solver.calibration_cache import CACHE_PATH
from analysis.geometry.geometry_probe_common import DATA, json_default
from joinestimate.visualization.render_joint_frames import solver_matches
from analysis.visualization.render_width_pair import (VIEWS, LAYER_SUFFIXES, SIDES, field_segments, outfield_guides,
                                        render_views, load_fit, relative_path)
from joinestimate.visualization.sift_pair_gallery import write_pair_gallery
from joinestimate.geometry.pitch_result import ResultPitch
from utils import project
from joinestimate.visualization.overlays import camera_readout


def render_pair_view(folder, cache, pairs, hybrid):
    ids=cache["frame_ids"]
    folder.mkdir(parents=True,exist_ok=True)
    images={fid:relative_path(DATA/"warmup_frames"/f"{fid:05d}.png",folder) for fid in ids}
    size=None
    if hybrid:
        pos={int(fid):i for i,fid in enumerate(ids)}
        size=tuple(reversed(cache["estimate_kwargs"]["resolution"]))
        pairs=[dict(p,residual_weights=cache["loc_residual_weights"][pos[p["frame_id_i"]],pos[p["frame_id_j"]]])
               for p in pairs]
    write_pair_gallery(folder,pairs,images,hybrid_size=size)
    nav=folder/"sift_pairs.html"
    html=nav.read_text(encoding="utf-8").replace('href="index.html"', 'href="../index.html"').replace(
        '"index.html"+(activeFrame', '"../index.html"+(activeFrame')
    nav.write_text(html,encoding="utf-8")


def render(base, candidate, out, compare_dimensions=False, model_labels=None):
    folders=[base, candidate]
    caches=[np.load(f/CACHE_PATH,allow_pickle=True).item() for f in folders]
    ids=caches[0]["frame_ids"]
    assert ids == caches[1]["frame_ids"] and len(ids) == 52
    pitches = []
    for folder in folders:
        with np.load(folder / 'refined_result.npz') as params:
            model = json.loads((folder / 'model.json').read_text(encoding='utf-8'))
            pitches.append(ResultPitch.read(model, params))
    widths = [pitch.width_m for pitch in pitches]
    lengths = [pitch.length_m if pitch.version else None for pitch in pitches]
    models=[load_fit(f,ids) for f in folders]
    fields=[(field_segments(p.width_m, p), outfield_guides(p.width_m, p)) for p in pitches]
    matches=[solver_matches(c,set(ids)) for c in caches]
    data=[c["estimate_kwargs"] for c in caches]
    if compare_dimensions:
        graphs = [d["loc_matching_dict"] for d in data]
        if graphs[0].keys() != graphs[1].keys():
            raise ValueError("Dimension comparisons require the same SIFT edges.")
        for edge, (p, q) in graphs[0].items():
            np.testing.assert_array_equal(p, graphs[1][edge][0])
            np.testing.assert_array_equal(q, graphs[1][edge][1])
            np.testing.assert_array_equal(caches[0]["loc_residual_weights"][edge],
                                          caches[1]["loc_residual_weights"][edge])
    out.mkdir(parents=True,exist_ok=True)
    eligible=defaultdict(set)
    legacy=defaultdict(set)
    with (out/"match_weights.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("frame_i","frame_j","x_i","y_i","x_j","y_j","residual_multiplier","information_multiplier"))
        for key,(p,q) in data[1]["loc_matching_dict"].items():
            a,b=(ids[i] for i in key)
            weights=caches[1]["loc_residual_weights"][key]
            for x,y,mult in zip(p,q,weights,strict=True):
                group=legacy if mult == 1. else eligible
                group[a].add(tuple(x)); group[b].add(tuple(y))
                writer.writerow((a,b,*x,*y,float(mult),float(mult**2)))
    for view in VIEWS:
        for suffix in LAYER_SUFFIXES: (out/(view+suffix)).mkdir(exist_ok=True)
    if compare_dimensions:
        render_pair_view(out/"pairs",caches[0],matches[0][0],hybrid=True)
    else:
        for (pairs,_),name,cache in zip(matches,("old","new"),caches,strict=True):
            render_pair_view(out/name,cache,pairs,hybrid=(name=="new"))
    rows=[]
    for i,fid in enumerate(ids):
        image=cv2.imread(str(DATA/"warmup_frames"/f"{fid:05d}.png"))
        if image is None: raise FileNotFoundError(fid)
        obs=data[0]["gb_matching_dict"]["pts2d"][i]
        np.testing.assert_array_equal(obs,data[1]["gb_matching_dict"]["pts2d"][i])
        lines=data[0]["paired_lines_lst"][i]
        assert lines.keys() == data[1]["paired_lines_lst"][i].keys()
        marks={key:m["2d_pts"] for key,m in lines.items() if m["2d_pts"] is not None}
        for key,v in marks.items(): np.testing.assert_array_equal(v,data[1]["paired_lines_lst"][i][key]["2d_pts"])
        arc=sum(len(v) for k,v in marks.items() if "circle" in k)
        counts=dict(straight=sum(map(len,marks.values()))-arc,arc=arc,global_count=len(obs))
        row=dict(frame_id=fid,**counts,camera_info={},sift={})
        worlds,locations,details=[],{},{}
        active_marks = {}
        for side,j in zip(SIDES,(0,1),strict=True):
            pix=matches[j][1][fid]
            allpts=np.concatenate(pix) if pix else np.empty((0,2))
            locations[side]=np.unique(allpts,axis=0)
            details[side]=dict(counts,sift_unique=len(locations[side]),sift_observations=len(allpts))
            active_marks[side] = {}
            for label, pts in marks.items():
                item = data[j]['paired_lines_lst'][i][label]
                weights = item.get('straight_weights')
                active_marks[side][label] = pts if weights is None else pts[np.asarray(weights) > 0]
            details[side]['straight'] = sum(len(pts) for label, pts in active_marks[side].items() if 'circle' not in label)
            row["sift"][side]=dict(unique=len(locations[side]),endpoints=len(allpts),edges=len(pix))
            cam,tripod,poly=models[j]
            camera=cam[fid]
            gb=data[j]["gb_matching_dict"]
            world=pitches[j].anchors(gb['pts3d'][i], gb['kpidx'][i] if 'kpidx' in gb else None)
            worlds.append(world)
            pred=project(world,camera["K"],camera["w2c"],camera["dist_coeffs"])
            row[side+"_px"]=float(np.mean(np.linalg.norm(obs-pred,axis=1)))
            row["camera_info"][side]=camera_readout(camera["K"],camera["camera_params"],camera["dist_coeffs"],tripod,poly)
        both=np.concatenate(list(locations.values()))
        extra=np.array(sorted(eligible[fid]-legacy[fid]),dtype=float).reshape(-1,2)
        row["supplemental_only_locations"]=len(extra)
        render_views(image,out,row,models,obs,worlds,marks,both,fields,widths=widths,lengths=lengths,side_points=locations,
                     side_counts=details,model_labels=(model_labels or (("FIXED L","SHARED L,W") if compare_dimensions
                                                       else ("ORIGINAL SIFT","HYBRID SIFT"))),
                     supplemental=dict(before=extra if compare_dimensions else np.empty((0,2)),after=extra),
                     side_markings=active_marks)
        row['active_straight'] = {side: details[side]['straight'] for side in SIDES}
        rows.append(row)
    rows.sort(key=lambda r:r["frame_id"])
    manifest=dict(before=str(base),after=str(candidate),widths_m=widths,frames=rows,
                  compare_dimensions=compare_dimensions, model_labels=model_labels)
    if any(p.version for p in pitches):
        manifest.update(lengths_m=[p.length_m for p in pitches], pitch_geometry_versions=[p.version for p in pitches])
    (out/"frames.json").write_text(json.dumps(manifest,ensure_ascii=False,default=json_default,indent=2),encoding="utf-8")
    template=Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    blob=json.dumps(manifest,ensure_ascii=False,default=json_default).replace("<",r"\u003c")
    (out/"index.html").write_text(template.replace("__SPATIAL_FRAMES__",blob),encoding="utf-8")
    print("Rendered",len(rows),"frames with separate measured SIFT locations.",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--compare-dimensions",action="store_true",
                   help="Label fixed and shared length fits and verify their SIFT graph is identical.")
    a=p.parse_args()
    render(a.base,a.candidate,a.out,a.compare_dimensions)
