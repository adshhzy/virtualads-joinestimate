"""Audit both native endpoints of every original and rebuilt SIFT correspondence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import cv2
from analysis.geometry.geometry_probe_common import DATA
from joint_refine_estimate import load_warmup_data
from joinestimate.matching.sift_occlusions import frame_occlusions, resolve_mask_dir


def check(path, masks, boxes_only):
    records=np.load(path,allow_pickle=True)
    accepted=[r for r in records if r["num_matches"]>=10]
    dropped=[]
    total=0
    below_minimum=0
    bbox_hits=0
    for r in accepted:
        a,b=int(r["frame_id_i"]),int(r["frame_id_j"])
        p,q=np.asarray(r["pts_cur"]),np.asarray(r["pts_nb"])
        assert len(p)==len(q)==int(r["num_matches"])
        hits=[]
        person_hits=[]
        for pts, fid in ((p,a),(q,b)):
            m=masks[fid]
            h,w=m.shape
            assert np.all((pts>=0)&(pts<[w,h])) and np.isfinite(pts).all()
            i,j=np.clip(np.rint(pts).astype(np.int64),0,[w-1,h-1]).T
            hits.append(m[j,i])
            person_hits.append(boxes_only[fid][j,i])
        invalid=hits[0]|hits[1]
        in_box=person_hits[0]|person_hits[1]
        assert not np.any(in_box & ~invalid)
        bbox_hits+=int(in_box.sum())
        for i in np.flatnonzero(invalid):
            dropped.append(dict(frame_i=a,frame_j=b,x_i=float(p[i,0]),y_i=float(p[i,1]),
                                x_j=float(q[i,0]),y_j=float(q[i,1]),blocked_i=bool(hits[0][i]),
                                blocked_j=bool(hits[1][i]), hits_npy_box=bool(in_box[i])))
        if (~invalid).sum()<10:
            below_minimum+=1
        total+=len(p)
    return dict(file=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),frame_pairs=len(accepted),
                matches=total,masked_matches=len(dropped),matches_in_npy_boxes=bbox_hits,masked_endpoints=sum(int(r["blocked_i"])+int(r["blocked_j"])
                for r in dropped),edges_below_10_after_removal=below_minimum), dropped


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=DATA/"joint_refine_result_spatial_width/bbox_checked")
    p.add_argument("--historical-only",action="store_true")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    base=DATA/"joint_refine_result_spatial_width/matching"
    paths=dict(original=DATA/"warmup_matching_result/match_result.npy", spatial=base/"match_result.npy",
               hybrid=base/"hybrid/h10.npy")
    if not args.historical_only:
        paths.update(rebuilt_original=args.out/"legacy/match_result.npy",rebuilt_spatial=args.out/"spatial/match_result.npy",
                     rebuilt_hybrid=args.out/"hybrid/h10.npy")
    warmup=DATA/"warmup_frames_dir"
    mask_dir=resolve_mask_dir(warmup)
    frames=load_warmup_data(str(warmup))
    masks=frame_occlusions(frames,mask_dir)
    assert mask_dir and all((mask_dir/f"{fid:05d}.png").is_file() for fid in masks)
    boxes_only={}
    box_count=0
    for frame in frames:
        fid=int(frame["index"])
        layer=np.zeros_like(masks[fid],dtype=np.uint8)
        boxes=np.asarray(frame.get("bboxes",frame.get("bbox"))).reshape(-1,4)
        box_count+=len(boxes)
        for box in boxes:
            x0,y0,x1,y1=np.rint(box+[-7,-7,7,7]).astype(int)
            cv2.rectangle(layer,(x0,y0),(x1,y1),1,-1)
        boxes_only[fid]=layer.astype(bool)
    manifest=mask_dir/"manifest.json"
    summary=dict(frames=len(masks),person_mask_source="warmup frame NPY bboxes (bbox alias), native xyxy; 7 px margin",
                 recorded_box_count=box_count,additional_graphic_masks=str(mask_dir),
                 mask_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),inputs={})
    blocked=[]
    for name,path in paths.items():
        result,rows=check(path,masks,boxes_only)
        if name.startswith("rebuilt") and rows:
            raise ValueError(f"{name} still has masked correspondences.")
        summary["inputs"][name]=result
        blocked += [dict(source=name,**r) for r in rows]
    if blocked:
        with (args.out/"excluded_matches.csv").open("w",encoding="utf-8-sig",newline="") as fp:
            writer=csv.DictWriter(fp,fieldnames=list(blocked[0]))
            writer.writeheader()
            writer.writerows(blocked)
    (args.out/"audit.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print({k:(v["frame_pairs"],v["matches"],v["masked_matches"]) for k,v in summary["inputs"].items()})


if __name__=="__main__":
    main()
