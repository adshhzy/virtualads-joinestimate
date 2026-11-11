"""Read-only audit of observed Middle circle locations against raw pixels and physical projections."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks

from analysis.lsd_audit.audit_stripes import measure, sample_normals


OFFSETS = np.arange(-23, 23.01, .25)
TANGENTS = np.array([-8., -4., 0., 4., 8.])


def gradient_peak_location(values, index):
    left, center, right = values[index-1:index+2]
    curvature = left - 2*center + right
    shift = 0. if abs(curvature) < 1.e-9 else np.clip(.5*(left-right)/curvature, -.5, .5)
    return OFFSETS[index] + shift * .25


def edge_pair(profile):
    # Pair rising and falling transitions on either side of the candidate stripe.
    white = gaussian_filter1d(np.min(profile, axis=1).astype(float), .8/.25)
    gradient = np.gradient(white, .25)
    rising = find_peaks(gradient, height=1.4, prominence=1.4)[0]
    falling = find_peaks(-gradient, height=1.4, prominence=1.4)[0]
    candidates = []
    for a in rising:
        for b in falling:
            left = gradient_peak_location(gradient, a)
            right = gradient_peak_location(-gradient, b)
            width, center = right-left, (left+right)*.5
            if not (1.5 <= width <= 14 and abs(center) <= 14):
                continue
            flanks = []
            for lo, hi in [(left-7,left-3), (right+3,right+7)]:
                indices = (OFFSETS >= lo) & (OFFSETS <= hi)
                if indices.sum() >= 7:
                    flanks.append(np.median(profile[indices],axis=0))
            if len(flanks) != 2:
                continue
            grass = min(float(g - (r+b)/2) for r,g,b in flanks)
            contrast = float(np.max(white[a:b+1]) - max(np.min(flank) for flank in flanks))
            if grass < 5 or contrast < 10:
                continue
            strength = contrast * np.sqrt(gradient[a] * -gradient[b])
            candidates.append((float(strength), float(center), float(width), contrast, grass))
    if not candidates:
        return "no_grass_flanked_edge_pair", None
    candidates.sort(reverse=True)
    best = candidates[0]
    if any(c[0]>=.75*best[0] and abs(c[1]-best[1])>max(3.,best[2]/2) for c in candidates[1:]):
        return "competing_stripes", None
    return "ok", best


def edge_measure(image, point, normal, boxes, on_screen):
    """Independent of camera projections and half-height peak-center estimator."""
    default = dict(edge_status="", valid_scans=0, edge_offset_px=None, edge_spread_px=None,
                   edge_width_px=None, edge_contrast=None, edge_offset_candidate_px=None)
    if on_screen != "other":
        return dict(default,edge_status="graphic_region")
    def inside_box(xy):
        return bool(len(boxes) and ((xy >= boxes[:,:2]) & (xy <= boxes[:,2:])).all(axis=1).any())
    if inside_box(point):
        return dict(default,edge_status="masked_sample_center")
    tangent = [-normal[1], normal[0]]
    coords = point + OFFSETS[None,:,None]*normal + TANGENTS[:,None,None]*tangent
    if np.any(coords < 0) or np.any(coords > np.array(image.shape[1::-1])-1):
        return dict(default,edge_status="window_outside")
    scan = cv2.remap(image, coords.astype(np.float32), None, cv2.INTER_LINEAR).astype(np.float32)
    used, reasons = [], Counter()
    for i, row in enumerate(scan):
        status, feature = edge_pair(row)
        if feature is None:
            reasons[status] += 1
            continue
        # Mask both flanks as well as the candidate paint, not just its center.
        in_band = np.abs(OFFSETS - feature[1]) <= feature[2]/2 + 7
        xy = coords[i,in_band,None,:]
        if len(boxes) and ((xy >= boxes[None,:,:2]) & (xy <= boxes[None,:,2:])).all(axis=2).any():
            reasons["occluded_scan"] += 1
            continue
        used.append(feature)
    default["valid_scans"] = len(used)
    if len(used) < 3:
        return dict(default, edge_status=reasons.most_common(1)[0][0] if reasons else "insufficient_scans")
    features = np.asarray(used)
    offset = float(np.median(features[:,1]))
    spread = float(np.ptp(features[:,1]))
    default.update(edge_offset_candidate_px=offset, edge_spread_px=spread,
                   edge_width_px=float(np.median(features[:,2])), edge_contrast=float(np.median(features[:,3])))
    if spread > 3:
        return dict(default,edge_status="inconsistent_centers")
    if inside_box(point+offset*normal):
        return dict(default,edge_status="masked_paint_center")
    return dict(default,edge_status="supported",edge_offset_px=offset)


class PhysicalCircle:
    """Brown-distorted image curve of a ground circle. Distances use original pixels."""
    def __init__(self, camera, center, radius, *, angle_bounds=None):
        self.center, self.radius = np.asarray(center,dtype=float), float(radius)
        self.K = np.asarray(camera["K"],dtype=float)
        self.W = np.asarray(camera["w2c"],dtype=float)
        distortion = np.asarray(camera["dist_coeffs"]).ravel()
        self.d = np.zeros(5); self.d[:len(distortion)]=distortion
        depth_mid = self.W[2,:3] @ self.center + self.W[2,3]
        nearest_depth = depth_mid - self.radius * np.linalg.norm(self.W[2,:2])
        if angle_bounds is not None and nearest_depth <= 1.e-6:
            lo, hi = angle_bounds
            far_side = lo + (np.arctan2(self.W[2,1], self.W[2,0]) + np.pi - lo) % (2*np.pi)
            angles = [lo, hi, far_side] if far_side <= hi else [lo, hi]
            directions = np.column_stack((np.cos(angles), np.sin(angles)))
            nearest_depth = depth_mid + self.radius * np.min(directions @ self.W[2,:2])
        if nearest_depth <= 1.e-6:
            raise ValueError("Physical circle crosses or passes behind the camera.")
        self.step = 2*np.pi/1024
        self.angle_bounds = angle_bounds
        self.angles = np.arange(1024)*self.step
        if angle_bounds is not None:
            lo, hi = angle_bounds
            self.angles = np.linspace(lo, hi, int(np.ceil((hi-lo)/self.step)) + 1)
        self.grid = self.xy(self.angles)

    def xy(self, angle, radius=None):
        a = np.atleast_1d(angle)
        ring = np.column_stack((np.cos(a),np.sin(a),np.zeros(len(a))))
        world = self.center + (self.radius if radius is None else radius) * ring
        camera = world @ self.W[:3,:3].T + self.W[:3,3]
        return cv2.projectPoints(camera,np.zeros(3),np.zeros(3),self.K,self.d)[0].reshape(-1,2)

    def nearest(self, observation):
        initial = self.angles[np.argmin(np.sum((self.grid-observation)**2,axis=1))]
        def squared(a):
            delta = self.xy(a)[0]-observation
            return float(delta @ delta)
        lo, hi = initial - self.step, initial + self.step
        if self.angle_bounds is not None:
            lo, hi = max(lo, self.angle_bounds[0]), min(hi, self.angle_bounds[1])
        result = minimize_scalar(squared,method="bounded",bounds=(lo, hi),
                                 options={"xatol":1.e-12})
        if not result.success:
            raise ValueError("Failed to refine the nearest point on the projected circle.")
        a = min((result.x, lo, hi), key=squared) if self.angle_bounds is not None else result.x
        p = self.xy(a)[0]
        tangent = self.xy(a+1.e-5)[0] - self.xy(a-1.e-5)[0]
        n = np.array([-tangent[1], tangent[0]])
        outward = self.xy(a,self.radius+1.e-4)[0]-p
        if outward @ n < 0:
            n = -n
        delta = observation-p
        signed = np.copysign(np.linalg.norm(delta),delta @ n)
        return float(signed), float(p[0]), float(p[1]), float(np.degrees(a) % 360)


def describe(values):
    a = np.asarray([x for x in values if x is not None],dtype=float)
    if not a.size:
        return {"n":0}
    return dict(n=a.size,mean_signed=float(a.mean()),abs_mean=float(abs(a).mean()),
                abs_median=float(np.median(abs(a))),abs_p90=float(np.percentile(abs(a),90)),
                abs_p95=float(np.percentile(abs(a),95)),abs_max=float(abs(a).max()))


def write_csv(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)


def frame_resampling(frames, rows, seed=20261109, n_boot=10000):
    """Descriptive sensitivity to resampling whole frames, not individual pseudo-observations."""
    rng = np.random.default_rng(seed)
    ret = {"seed":seed, "draws":n_boot}
    for name in ("sample","paint"):
        frame_ids = [fr["frame_id"] for fr in frames if fr["observations"] and (name=="sample" or fr["edge_supported"])]
        count, sums = [], []
        before,after = "initial_"+name+"_signed_px","refined_"+name+"_signed_px"
        for fid in frame_ids:
            selected = [r for r in rows if r["frame_id"]==fid and r[after] is not None]
            difference = [abs(r[before])-abs(r[after]) for r in selected]
            count.append(len(difference)); sums.append(sum(difference))
        count,sums = np.asarray(count),np.asarray(sums)
        idx=rng.integers(len(count),size=(n_boot,len(count)))
        distribution=sums[idx].sum(axis=1)/count[idx].sum(axis=1)
        ret[name] = {"frame_count":len(frame_ids),"mean_improvement_px":float(sums.sum()/count.sum()),
                     "percentiles_2p5_50_97p5":np.quantile(distribution,[.025,.5,.975]).tolist(),
                     "frames_improved":int((sums>0).sum()),
                     "equal_frame_mean_improvement_px":float(np.mean(sums/count))}
    return ret


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args=parser.parse_args();data=args.data
    result=data/"joint_refine_result";audit=result/"analysis"
    out=audit/"center_circle_review";out.mkdir(parents=True,exist_ok=True)
    saved=np.load(audit/"solver_benchmark"/"problem.npy",allow_pickle=True).item()
    kwargs=saved["estimate_kwargs"]
    with (audit/"lsd_audit"/"confidence_rows.csv").open(encoding="utf-8-sig") as f:
        prior={(int(row["frame"]),int(row["sample"])):row for row in csv.DictReader(f) if row["marking"]=="Middle circle"}
    raw={}; refined={int(v["frame_id"]):v for v in np.load(result/"refined_frames.npy",allow_pickle=True)}
    for path in sorted((data/"warmup_frames_dir").glob("*.npy")):
        rec=np.load(path,allow_pickle=True).item();raw[int(rec["index"])]=rec
    rows=[];frames=[]
    for fid,markings in zip(saved["frame_ids"],kwargs["paired_lines_lst"]):
        marking=markings.get("Middle circle")
        frame_rows=[]
        if marking:
            points=marking["2d_pts"]
            normals=sample_normals(None,"Middle circle",marking,points)
            rgb=cv2.cvtColor(cv2.imread(str(data/"warmup_frames"/f"{fid:05d}.png")),cv2.COLOR_BGR2RGB)
            boxes=np.asarray(raw[fid]["bboxes"],dtype=float).reshape(-1,4)
            circles=[PhysicalCircle(c,*marking["3d_circle"]) for c in [raw[fid],refined[fid]]]
            for index,(p,n) in enumerate(zip(points,normals)):
                old=prior[fid,index]
                if not np.allclose(p,[float(old["x"]),float(old["y"])],atol=1.e-6,rtol=0):
                    raise ValueError("Observed sample differs from the prior photometric audit.")
                photo=measure(rgb,p,n)
                if photo["status"] != old["status"]:
                    raise ValueError("Raw-image normal scan disagrees with stored screening.")
                edge=edge_measure(rgb,p,n,boxes,old["screen_zone"])
                row=dict(frame_id=fid,sample_index=index,x_px=float(p[0]),y_px=float(p[1]),
                         nx=float(n[0]),ny=float(n[1]),prior_status=photo["status"],
                         prior_tier=old["tier"],prior_reason=old["reason"],prior_offset_px=photo["offset_px"],
                         prior_contrast=photo["contrast"],prior_width_px=photo["width_px"],
                         prior_flank_green=photo["flank_green"],prior_agreement_px=photo["agreement_px"],
                         inside_box=old["inside_box"],screen_zone=old["screen_zone"],
                         nearest_source_px=float(old["raw_nearest_px"]),nearest_source_angle_deg=float(old["nearest_degrees"]),
                         edge_and_peak_difference_px=None,**edge)
                if edge["edge_offset_px"] is not None and photo["status"]=="supported":
                    row["edge_and_peak_difference_px"]=float(edge["edge_offset_px"]-photo["offset_px"])
                for side,curve in zip(["initial","refined"],circles):
                    dist,x,y,a=curve.nearest(p)
                    row.update({side+"_sample_signed_px":dist,side+"_curve_x":x,side+"_curve_y":y,side+"_theta_deg":a})
                    row[side+"_paint_signed_px"]=None if edge["edge_offset_px"] is None else curve.nearest(p+n*edge["edge_offset_px"])[0]
                rows.append(row);frame_rows.append(row)
        fr={"frame_id":fid,"observations":len(frame_rows),
            "edge_supported":sum(r["edge_status"]=="supported" for r in frame_rows)}
        for col in ("edge_offset_px","initial_sample_signed_px","refined_sample_signed_px",
                    "initial_paint_signed_px","refined_paint_signed_px"):
            stat=describe([r[col] for r in frame_rows])
            for name in ("mean_signed","abs_mean","abs_median","abs_p90","abs_max"):
                fr[col+"_"+name]=stat.get(name)
        frames.append(fr)
    if len(rows)!=len(prior):
        raise ValueError("The photometric source or sample identity set changed.")
    write_csv(out/"center_circle_points.csv",rows);write_csv(out/"center_circle_frames.csv",frames)
    focus={
        "all":rows,"image_edge_supported":[r for r in rows if r["edge_status"]=="supported"],
        "both_methods_supported":[r for r in rows if r["edge_and_peak_difference_px"] is not None],
        "prior_high":[r for r in rows if r["prior_tier"]=="high"],
    }
    cols=("edge_offset_px","edge_and_peak_difference_px","initial_sample_signed_px","refined_sample_signed_px",
          "initial_paint_signed_px","refined_paint_signed_px")
    summ={k:{col:describe([r[col] for r in subset]) for col in cols} for k,subset in focus.items()}
    meta=dict(fingerprint=saved["fingerprint"],observations=len(rows),
              frames_with_circle=sum(f["observations"]>0 for f in frames),
              frames_with_measured_paint=sum(f["edge_supported"]>0 for f in frames),
              edge_statuses=dict(Counter(r["edge_status"] for r in rows)),
              old_tiers=dict(Counter(r["prior_tier"] for r in rows)),by_subset=summ,
              frame_block_sensitivity=frame_resampling(frames,rows),
              definition="edge_offset is along the outward normal of the fitted image ellipse; physical-circle distance is nearest Euclidean pixels, positive toward larger ground-circle radius. All pixels are original/distorted. Image estimates use real RGB data and fixed sample/normal, not new manual labels.")
    (out/"center_circle_metrics.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    print(f"Written {len(rows)} observations in {meta['frames_with_circle']} frames, {meta['edge_statuses']}")


if __name__=="__main__":
    main()
