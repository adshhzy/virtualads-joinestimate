"""Combine verified optical-axis and pitch-overlap correspondences."""
import numpy as np
from scipy.spatial import cKDTree


def select_added(base, extra):
    if base is None:
        return np.ones(extra["num_matches"], bool)
    distances=[cKDTree(base[k]).query(extra[k])[0] for k in ("pts_cur","pts_nb")]
    return (distances[0] > 2.) & (distances[1] > 2.)


def select_hybrid_edges(old, new):
    """Join two verified graphs with ascending frame-ID endpoints."""
    near_repeats=added=0
    selected={}
    for k in sorted(old.keys()|new.keys()):
        base,extra=old.get(k),new.get(k)
        if extra is not None:
            keep=select_added(base,extra)
            added+=int(keep.sum())
            near_repeats+=int((~keep).sum())
        selected[k]=(base,extra,keep if extra is not None else None)
    return selected, added, near_repeats


def hybrid_records(selected, gain=.10):
    """Keep legacy endpoints first, followed by disjoint spatial endpoints at the given weight."""
    records = []
    for (a,b),(base,extra,keep) in selected.items():
        columns = {name: [] for name in ("pts_cur", "pts_nb", "scores", "residual_weights")}
        for record, take, weight in ((base, slice(None), 1.), (extra, keep, gain)):
            if record is None:
                continue
            for name in ("pts_cur", "pts_nb", "scores"):
                columns[name].append(record[name][take])
            columns["residual_weights"].append(np.full(len(columns["pts_cur"][-1]), weight))
        points = {name: np.concatenate(parts) for name, parts in columns.items()}
        records.append(dict(frame_id_i=a, frame_id_j=b, look_angle_deg=(base or extra)["look_angle_deg"],
                            num_matches=len(points["pts_cur"]), **points))
    return records
