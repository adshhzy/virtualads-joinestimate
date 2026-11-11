"""Keep the legacy SIFT graph at unit precision and add disjoint spatial correspondences."""
import hashlib
import argparse
from pathlib import Path

import numpy as np
from joinestimate.matching.hybrid import hybrid_records, select_hybrid_edges


def build(old_file=None, new_file=None, out=None, data_dir=None, mask_dir=None):
    import json
    from analysis.matching.spatial_pair_transfer import DEST, OLD, NEW, read_graph
    from analysis.geometry.geometry_probe_common import DATA
    from joint_refine_estimate import load_warmup_data
    from joinestimate.matching.sift_occlusions import clean_match_records, frame_occlusions, resolve_mask_dir

    data_dir = Path(data_dir or DATA/"warmup_frames_dir")
    mask_dir = resolve_mask_dir(data_dir, mask_dir)
    masks = frame_occlusions(load_warmup_data(str(data_dir)), mask_dir)
    graphs=[]
    rejected=[]
    for path in (old_file or OLD, new_file or NEW):
        original=read_graph(path)
        filtered=clean_match_records(original.values(), masks, min_matches=10)
        graphs.append({(int(r["frame_id_i"]),int(r["frame_id_j"])):r for r in filtered})
        rejected.append(sum(r["num_matches"] for r in original.values())-sum(r["num_matches"] for r in filtered))
    old,new=graphs
    out=Path(out or DEST/"matching/hybrid")
    out.mkdir(parents=True,exist_ok=True)
    selected,added,near_repeats=select_hybrid_edges(old,new)
    summary=dict(old_edges=len(old),old_matches=sum(r["num_matches"] for r in old.values()),added=added,
                 new_edges=len(new.keys()-old.keys()),hybrid_edges=len(selected),removed_duplicate_endpoints=near_repeats,
                 de_duplication="For overlapping edges reject added matches with either endpoint within 2 px of any legacy endpoint.",
                 mask_dir=str(mask_dir) if mask_dir else None, removed_after_masks_and_pair_threshold=dict(old=rejected[0],new=rejected[1]))
    for label,gain in (("h10",.10),("h125",.125),("h25",.25),("h40",.40),("h60",.60)):
        records=hybrid_records(selected,gain)
        for record in records:
            assert record["num_matches"] >= 10
            base = old.get((record["frame_id_i"], record["frame_id_j"]))
            if base is not None:
                n = base["num_matches"]
                for name in ("pts_cur", "pts_nb"):
                    np.testing.assert_array_equal(record[name][:n], base[name])
                assert (record["residual_weights"][:n] == 1.).all()
        dst=out/(label+".npy")
        np.save(dst,np.array(records,dtype=object),allow_pickle=True)
        summary[label]=dict(new_residual=gain,new_information=gain**2,
                            sha256=hashlib.sha256(dst.read_bytes()).hexdigest())
    (out/"manifest.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old",type=Path)
    p.add_argument("--new",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--data-dir", type=Path, help="Directory containing the per-frame warmup records")
    p.add_argument("--sift-mask-dir",type=Path)
    args=p.parse_args()
    build(args.old,args.new,args.out,args.data_dir,args.sift_mask_dir)
