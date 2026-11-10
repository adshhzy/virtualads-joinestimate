"""Keep the legacy SIFT graph at unit precision and add disjoint spatial correspondences."""
import hashlib
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from spatial_pair_transfer import DEST, OLD, NEW, read_graph
from geometry_probe_common import DATA
from joint_refine_estimate import load_warmup_data
from sift_occlusions import clean_match_records, frame_occlusions, resolve_mask_dir


def select_added(base, extra):
    if base is None:
        return np.ones(extra["num_matches"], bool)
    distances=[cKDTree(base[k]).query(extra[k])[0] for k in ("pts_cur","pts_nb")]
    return (distances[0] > 2.) & (distances[1] > 2.)


def build(old_file=OLD, new_file=NEW, out=None, data_dir=None, mask_dir=None):
    import json
    data_dir = Path(data_dir or DATA/"warmup_frames_dir")
    mask_dir = resolve_mask_dir(data_dir, mask_dir)
    masks = frame_occlusions(load_warmup_data(str(data_dir)), mask_dir)
    graphs=[]
    rejected=[]
    for path in (old_file, new_file):
        original=read_graph(path)
        filtered=clean_match_records(original.values(), masks, min_matches=10)
        graphs.append({(int(r["frame_id_i"]),int(r["frame_id_j"])):r for r in filtered})
        rejected.append(sum(r["num_matches"] for r in original.values())-sum(r["num_matches"] for r in filtered))
    old,new=graphs
    out=Path(out or DEST/"matching/hybrid")
    out.mkdir(parents=True,exist_ok=True)
    near_repeats=added=0
    selected={}
    for k in sorted(old.keys()|new.keys()):
        base,extra=old.get(k),new.get(k)
        if extra is not None:
            keep=select_added(base,extra)
            added+=int(keep.sum())
            near_repeats+=int((~keep).sum())
        selected[k]=(base,extra,keep if extra is not None else None)
    summary=dict(old_edges=len(old),old_matches=sum(r["num_matches"] for r in old.values()),added=added,
                 new_edges=len(new.keys()-old.keys()),hybrid_edges=len(selected),removed_duplicate_endpoints=near_repeats,
                 de_duplication="For overlapping edges reject added matches with either endpoint within 2 px of any legacy endpoint.",
                 mask_dir=str(mask_dir) if mask_dir else None, removed_after_masks_and_pair_threshold=dict(old=rejected[0],new=rejected[1]))
    for label,gain in (("h10",.10),("h125",.125),("h25",.25),("h40",.40),("h60",.60)):
        records=[]
        for k,(base,extra,keep) in selected.items():
            pts=[[] for _ in range(4)]
            for r,mask,weight in ((base,None,1.),(extra,keep,gain)):
                if r is None:
                    continue
                take=slice(None) if mask is None else mask
                p,q=(np.asarray(r[key])[take] for key in ("pts_cur","pts_nb"))
                for arr,v in zip(pts,(p,q,r["scores"][take],np.full(len(p),weight)),strict=True):
                    arr.append(v)
            p,q,s,w=[np.concatenate(seq) for seq in pts]
            rec=dict(frame_id_i=k[0],frame_id_j=k[1],look_angle_deg=(base or extra)["look_angle_deg"],
                     num_matches=len(p),pts_cur=p,pts_nb=q,scores=s,residual_weights=w)
            assert len(p)>=10
            if base is not None:
                n=base["num_matches"]
                np.testing.assert_array_equal(p[:n],base["pts_cur"])
                np.testing.assert_array_equal(q[:n],base["pts_nb"])
                assert (w[:n]==1.).all()
            records.append(rec)
        dst=out/(label+".npy")
        np.save(dst,np.array(records,dtype=object),allow_pickle=True)
        summary[label]=dict(new_residual=gain,new_information=gain**2,
                            sha256=hashlib.sha256(dst.read_bytes()).hexdigest())
    (out/"manifest.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old",type=Path,default=OLD)
    p.add_argument("--new",type=Path,default=NEW)
    p.add_argument("--out",type=Path)
    p.add_argument("--data-dir",type=Path,default=DATA/"warmup_frames_dir")
    p.add_argument("--sift-mask-dir",type=Path)
    args=p.parse_args()
    build(args.old,args.new,args.out,args.data_dir,args.sift_mask_dir)
