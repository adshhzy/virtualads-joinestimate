"""Verify and tabulate the actual global 3D landmarks used in the corrected 52-frame fit."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from joinestimate.solver.calibration_cache import CACHE_PATH
from analysis.circle.refit_circle_normal import identical
from utils import CENTER_CIRCLE_RADIUS_M, keypoint_world_coords_2D, project


def audit(old, new):
    old_cache, cache = (np.load(p/CACHE_PATH, allow_pickle=True).item() for p in (old,new))
    identical(old_cache["estimate_kwargs"], cache["estimate_kwargs"])
    identical(old_cache["loc_residual_weights"], cache["loc_residual_weights"])
    assert cache["frame_ids"] == old_cache["frame_ids"]
    ids = cache["frame_ids"]
    kw = cache["estimate_kwargs"]["gb_matching_dict"]
    model = json.loads((new/"model.json").read_text(encoding="utf8"))
    old_model = json.loads((old/"model.json").read_text(encoding="utf8"))
    assert model["length_m"] == 105. and old_model["width_mode"] == model["width_mode"] == "joint"
    assert old_model["match_sha256"] == model["match_sha256"]
    cams = [{int(c["frame_id"]):c for c in np.load(p/"refined_frames.npy",allow_pickle=True)} for p in (old,new)]
    with np.load(new/"refined_result.npz") as z:
        np.testing.assert_array_equal(z["gb_frame_ids"], np.repeat(ids, list(map(len,kw["kpidx"]))))
        np.testing.assert_array_equal(z["gb_kpidx"], np.concatenate([np.asarray(k).ravel() for k in kw["kpidx"]]))
        xyz = z["gb_world_xyz"]
    radius = CENTER_CIRCLE_RADIUS_M
    width = model["width_m"]
    nominal_angles = np.arcsin(2 * radius / np.array([68.,width]))
    tangent_keys = {37,38,41,42}
    rows = []
    for i,fid in enumerate(ids):
        start=len(rows)
        anchor_ids=kw["kpidx"][i].ravel()
        raw=kw["pts3d"][i]
        physical=xyz[start:start+len(raw)]
        old_world=raw.copy()
        old_side=np.isclose(abs(raw[:,1]),34.,rtol=0,atol=1e-8)
        old_world[old_side,1]=np.sign(raw[old_side,1])*old_model["width_m"]/2
        pics=[]
        for c,w in zip(cams,(old_world,physical),strict=True):
            frame=c[fid]
            pics.append(project(w,frame["K"],frame["w2c"],frame["dist_coeffs"]))
        for j,k in enumerate(anchor_ids):
            kind="fixed"
            if old_side[j]:
                kind="sideline"
                np.testing.assert_allclose(physical[j],[raw[j,0],np.sign(raw[j,1])*width/2,raw[j,2]],atol=1e-10)
            elif k in tangent_keys:
                sign=np.sign(keypoint_world_coords_2D[k])
                if np.allclose(raw[j,:2],keypoint_world_coords_2D[k],atol=1e-6,rtol=0):
                    kind="tangent_template"
                    # The radius to the tangent point is orthogonal to the tangent line.
                    p=physical[j,:2]
                    ext=np.array([0.,sign[1]*width/2])
                    np.testing.assert_allclose(np.linalg.norm(p),radius,atol=1e-9)
                    np.testing.assert_allclose(p @ (ext - p),0.,atol=1e-9)
                else:
                    kind="tangent_adjusted"
                    p,q=raw[j,:2],physical[j,:2]
                    rotation=np.arctan2(p[0]*q[1]-p[1]*q[0],p @ q)
                    np.testing.assert_allclose(rotation,np.prod(sign)*(nominal_angles[1]-nominal_angles[0]),atol=1e-9)
                    np.testing.assert_allclose(np.linalg.norm(p),np.linalg.norm(q),atol=1e-9)
            else:
                np.testing.assert_array_equal(raw[j],physical[j])
            np.testing.assert_equal(physical[j,2],raw[j,2])
            paint=kw["pts2d"][i][j]
            row=dict(frame_id=int(fid),kpidx=int(k),rule=kind)
            for label,v in (("nominal",raw[j]),("previous_fit",old_world[j]),("corrected_fit",physical[j])):
                row.update({f"{label}_{axis}_m":float(x) for axis,x in zip("xyz",v,strict=True)})
            row.update(observed_u=float(paint[0]),observed_v=float(paint[1]),
                       previous_error_px=float(np.linalg.norm(pics[0][j]-paint)),
                       corrected_error_px=float(np.linalg.norm(pics[1][j]-paint)))
            rows.append(row)
    if len(rows)!=823 or len(ids)!=52:
        raise ValueError("Unexpected observations")
    for label,m in (("previous",old_model),("corrected",model)):
        np.testing.assert_allclose(np.mean([r[label+"_error_px"] for r in rows]),m["global_reprojection_px"],atol=1e-8,rtol=0)
    out=new.parent
    with (out/"global_points.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        wr=csv.DictWriter(stream,fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)
    print({k:sum(r["rule"]==k for r in rows) for k in sorted({r["rule"] for r in rows})}, flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before",type=Path,required=True)
    p.add_argument("--after",type=Path,required=True)
    a=p.parse_args()
    audit(a.before,a.after)
