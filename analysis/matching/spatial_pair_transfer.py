"""Measure pitch-overlap coverage and predict withheld pairs using equally sized SIFT graphs."""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, laplacian, shortest_path
from scipy.spatial import cKDTree

from analysis.geometry.geometry_probe_common import DATA, json_default
import joint_refine_estimate as entry
import utils

DEST = DATA / "joint_refine_result_spatial_width"
OUT = DEST / "propagation"
OLD = DATA / "warmup_matching_result/match_result.npy"
NEW = DEST / "matching/match_result.npy"


def save(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/name).write_text(json.dumps(value, default=json_default, allow_nan=False, indent=2), encoding="utf-8")


def read_graph(path):
    result = {}
    for original in np.load(path,allow_pickle=True):
        if original["num_matches"] < 10:
            continue
        r = dict(original)
        a, b = int(r["frame_id_i"]), int(r["frame_id_j"])
        if a > b:
            a,b = b,a
            r["frame_id_i"],r["frame_id_j"] = a,b
            r["pts_cur"],r["pts_nb"] = r["pts_nb"],r["pts_cur"]
        if a == b or (a,b) in result or len(r["pts_cur"]) != r["num_matches"] or len(r["pts_nb"]) != r["num_matches"]:
            raise ValueError(f"Bad graph record {a,b}")
        result[a,b] = r
    return result


def visible_cells(frames):
    x,y = np.meshgrid(np.arange(-52.25,52.5,.5),np.arange(-33.75,34.,.5))
    pitch = np.column_stack((x.ravel(),y.ravel(),np.zeros(x.size)))
    cells={}
    for fid,f in frames.items():
        w,h=np.round(2*f["K"][:2,2]).astype(int)
        uv=utils.project(pitch,f["K"],f["w2c"],f["dist_coeffs"])
        depth=(pitch @ f["w2c"][2,:3]+f["w2c"][2,3])
        cells[fid]=np.all((uv >= 0) & (uv < [w,h]),axis=1) & (depth>0)
    return cells


def graph_structure(ids, graph):
    index = {fid:i for i,fid in enumerate(ids)}
    adj=np.zeros((len(ids),len(ids)))
    for a,b in graph:
        adj[index[a],index[b]]=adj[index[b],index[a]]=1.
    n,component=connected_components(csr_matrix(adj),directed=False)
    d=shortest_path(csr_matrix(adj),directed=False,unweighted=True)
    dist=d[np.isfinite(d) & (d>0)]
    eig=np.linalg.eigvalsh(laplacian(adj,normed=True))
    return dict(components=int(n),components_by_id=dict(zip(ids,map(int,component))),
                component_sizes=sorted(np.bincount(component).tolist(),reverse=True),
                min_degree=int(adj.sum(axis=1).min()),median_degree=float(np.median(adj.sum(axis=1))),
                mean_hops_reachable=float(dist.mean()) if len(dist) else None,
                max_hops_reachable=float(dist.max()) if len(dist) else None,
                algebraic_connectivity=float(max(eig[1],0.)) if n == 1 else 0.)


def summarize(graph, frames, cells):
    ids=sorted(frames)
    report=graph_structure(ids,graph)
    endpoints=defaultdict(list)
    edges=[]
    for (a,b),r in graph.items():
        p,q = np.asarray(r["pts_cur"]),np.asarray(r["pts_nb"])
        endpoints[a].append(p)
        endpoints[b].append(q)
        inter=np.count_nonzero(cells[a] & cells[b])
        cover=inter / max(1,np.count_nonzero(cells[a] | cells[b]))
        ray0,ray1=frames[a]["w2c"][2,:3],frames[b]["w2c"][2,:3]
        angle=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(ray0,ray1)),ray0@ray1))
        edges.append(dict(a=a,b=b,matches=len(p),angle_deg=float(angle),pitch_iou=cover))
    outer=on=both=total=0
    for f in ids:
        if not endpoints[f]:
            continue
        p=np.concatenate(endpoints[f])
        raw=frames[f]
        norm=p/(2*raw["K"][:2,2])
        border=((norm<.2)|(norm>.8)).any(axis=1)
        xyz,front=utils.unproject(p,raw["K"],raw["w2c"],raw["dist_coeffs"],grounding=True)
        field=front & np.all(abs(xyz[:,:2]) <= [52.5,34.],axis=1)
        outer+=int(border.sum()); on+=int(field.sum()); both+=int((field & border).sum()); total+=len(p)
    report.update(num_edges=len(graph),matches=total//2,outer_endpoints=outer,onpitch_endpoints=on,
                  onpitch_outer_endpoints=both,onpitch_outer_rate=both/on if on else None,
                  edges_over_5deg=sum(e["angle_deg"]>5 for e in edges),
                  partial_edges=sum(0<e["pitch_iou"]<.65 for e in edges),edges=edges)
    return report


def old_stats():
    frames={int(r["index"]):r for r in entry.load_warmup_data(str(DATA/"warmup_frames_dir"))}
    return frames,visible_cells(frames)


def choose_pairs(old, new, old_report, new_report):
    ids=list(old_report["components_by_id"])
    by_group=defaultdict(list)
    for r in new_report["edges"]:
        k=(r["a"],r["b"])
        if r["matches"] < 16 or r["pitch_iou"] <= 0:
            continue
        if k in old:
            group="common"
        elif r["pitch_iou"] < .65:
            group="new_partial"
        else:
            group="new_large_overlap"
        by_group[group].append(r)
    picked={}
    old_left,new_left=dict(old),dict(new)
    # Select by support and geometric footprint only. Do not create isolated frames or
    # disconnect the remaining graphs. Reference pairs are absent in both fits.
    rng=np.random.default_rng(340052)
    for name,limit in (("new_partial",10),("common",6),("new_large_overlap",4)):
        pool=by_group[name]
        for rank in rng.permutation(len(pool)):
            r=pool[rank]; k=(r["a"],r["b"])
            ng={key:v for key,v in new_left.items() if key!=k}
            og={key:v for key,v in old_left.items() if key!=k}
            if (graph_structure(ids,ng)["components"] != new_report["components"] or
                    graph_structure(ids,og)["components"] != old_report["components"]):
                continue
            picked[k]=dict(r,group=name)
            old_left,new_left=og,ng
            if sum(p["group"]==name for p in picked.values()) >= limit:
                break
    if not picked:
        raise ValueError("No eligible held-out frame pairs.")
    return picked,old_left,new_left


def balance(graph, budget):
    count=np.array([r["num_matches"] for r in graph.values()],int)
    if count.sum() == budget:
        return graph
    if budget < 10*len(count) or budget > count.sum():
        raise ValueError("An equal-size graph cannot retain all accepted edges.")
    spare=count-10
    target=(budget-10*len(count))*spare/spare.sum()
    quotas=10+np.floor(target).astype(int)
    quotas[np.argsort(-(target-np.floor(target)),kind="stable")[:budget-quotas.sum()]]+=1
    result={}
    for (k,r),slots,n in zip(graph.items(),quotas,count,strict=True):
        rng=np.random.default_rng([340052,*k])
        keep=np.sort(rng.choice(n,size=slots,replace=False))
        sub=dict(r,pts_cur=r["pts_cur"][keep],pts_nb=r["pts_nb"][keep],num_matches=int(slots))
        if "scores" in r and len(r["scores"])==n:
            sub["scores"]=r["scores"][keep]
        result[k]=sub
    return result


def write_graph(name, graph):
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT/name, np.array(list(graph.values()),dtype=object), allow_pickle=True)


def prepare():
    frames,cells=old_stats()
    old,new=read_graph(OLD),read_graph(NEW)
    old_report,new_report=(summarize(g,frames,cells) for g in (old,new))
    component=old_report["components_by_id"]
    new_report["edges_across_old_components"]=sum(component[a]!=component[b] for a,b in new)
    save("graph_comparison.json",dict(original=old_report,spatial=new_report))
    held,old_train,new_train=choose_pairs(old,new,old_report,new_report)
    n=min(sum(r["num_matches"] for r in g.values()) for g in (old_train,new_train))
    old_train,new_train=(balance(g,n) for g in (old_train,new_train))
    write_graph("old_train.npy",old_train)
    write_graph("new_train.npy",new_train)
    # An additional subset requires spatial separation from either training graph.
    endpoints=defaultdict(list)
    for g in (old_train,new_train):
        for (a,b),r in g.items():
            endpoints[a].append(r["pts_cur"])
            endpoints[b].append(r["pts_nb"])
    trees={f:cKDTree(np.concatenate(p)) for f,p in endpoints.items()}
    test={}
    for (a,b),meta in held.items():
        r=new[a,b]
        p,q=r["pts_cur"],r["pts_nb"]
        disjoint=(trees[a].query(p)[0]>2) & (trees[b].query(q)[0]>2)
        test[a,b]=dict(r,subset_disjoint=disjoint,group=meta["group"])
        meta["both_endpoints_novel_2px"]=int(disjoint.sum())
    write_graph("test.npy",test)
    save("pair_test.json",dict(equal_training_matches=n,old_edges=len(old_train),new_edges=len(new_train),held=list(held.values())))
    print("Frozen pair test", n, "training matches in each graph;",len(test),"held pairs.",flush=True)


def prepare_hybrid(labels):
    manifest=np.load(OUT/"test.npy",allow_pickle=True)
    held={(r["frame_id_i"],r["frame_id_j"]) for r in manifest}
    for label in labels:
        combined=read_graph(DEST/"matching/hybrid"/(label+".npy"))
        if not held.issubset(combined):
            raise ValueError("Missing held pairs.")
        write_graph(label+"_train.npy",{k:v for k,v in combined.items() if k not in held})


def evaluate(extra=()):
    test=np.load(OUT/"test.npy",allow_pickle=True)
    answer={}
    for tag in ("old","new",*extra):
        fitted=OUT/f"{tag}_fit"
        cams={int(r["frame_id"]):r for r in np.load(fitted/"refined_frames.npy",allow_pickle=True)}
        groups=defaultdict(list)
        extra_trees={}
        if tag in extra:
            coords=defaultdict(list)
            for (a,b),record in read_graph(OUT/(tag+"_train.npy")).items():
                coords[a].append(record["pts_cur"])
                coords[b].append(record["pts_nb"])
            extra_trees={fid:cKDTree(np.concatenate(values)) for fid,values in coords.items()}
        for r in test:
            a,b=int(r["frame_id_i"]),int(r["frame_id_j"])
            errors=[]
            for i,j,p,q in ((a,b,r["pts_cur"],r["pts_nb"]),(b,a,r["pts_nb"],r["pts_cur"])):
                c,s=cams[i],cams[j]
                W0,W1=c["w2c"].copy(),s["w2c"].copy()
                W0[:3,3]=0.; W1[:3,3]=0.
                world,_=utils.unproject(p,c["K"],W0,c["dist_coeffs"])
                e=np.linalg.norm(utils.project(world,s["K"],W1,s["dist_coeffs"])-q,axis=1)
                errors.append(e)
            both=np.mean(errors,axis=0)
            mask=r["subset_disjoint"].copy()
            if tag in extra:
                mask &= (extra_trees[a].query(r["pts_cur"])[0]>2) & (extra_trees[b].query(r["pts_nb"])[0]>2)
            groups[r["group"]].append(dict(a=a,b=b,n=len(both),mae=float(both.mean()),
                median=float(np.median(both)),disjoint_n=int(mask.sum()),
                disjoint_mae=float(both[mask].mean()) if mask.any() else None))
        answer[tag]={}
        for group,rows in dict(groups,all=sum(groups.values(),[])).items():
            den=sum(r["disjoint_n"] for r in rows)
            answer[tag][group]=dict(edges=len(rows),matched=sum(r["n"] for r in rows),
                equal_edge_mae=np.mean([r["mae"] for r in rows]),disjoint=den,
                disjoint_point_mae=sum(r["disjoint_mae"]*r["disjoint_n"] for r in rows if r["disjoint_n"])/den if den else None,
                rows=rows)
    save("held_pair_errors.json",answer)
    print({k:{g:round(v["equal_edge_mae"],3) for g,v in row.items()} for k,row in answer.items()})


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("baseline","prepare","prepare-hybrid","evaluate"))
    p.add_argument("--hybrid",nargs="*",default=[])
    a=p.parse_args()
    if a.stage=="prepare":
        prepare()
    elif a.stage=="prepare-hybrid":
        prepare_hybrid(a.hybrid)
    elif a.stage=="baseline":
        frames,cells=old_stats()
        save("original_graph.json",summarize(read_graph(OLD),frames,cells))
    else:
        evaluate(a.hybrid)
