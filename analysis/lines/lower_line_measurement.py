"""Audit lower-field image observations and try native paint-supported sampling without fitting cameras."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import soccer_lsd
from joinestimate.detection.center_circle_sampling import visible_circle_samples
from analysis.circle.center_circle_sample_audit import screen_zone
from analysis.circle.holdout_circle_arcs import image_reading
import analysis.circle.holdout_circle_arcs as holdout_circle_arcs
from analysis.lines.straight_paint_review import fitted_normal
from analysis.lines.straight_projection_errors import ProjectedSegment

LABELS = ("Side line bottom", "Big rect. left bottom", "Big rect. right bottom")
# Fixed x stations and rough y values picked directly on the original native crops, without camera projections.
# No coarse overlay exclusion here: check flanks individually and visually inspect actual crop.
MANUAL = {
    151645: [(1280,980), (1380,977), (1450,975)],
    39934: [(400,1015), (700,1015), (1000,1020)],
    151438: [(840,946), (1060,929), (1300,914)],
}


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def raw_center(rgb, x, seed_y, slope):
    """Read five local vertical stripe widths and centers from independently seeded fixed abscissae."""
    offsets = np.arange(-20, 20.01, .25)
    x_offsets = np.array([-6.,-3.,0.,3.,6.])
    locations = np.empty((len(x_offsets),len(offsets),2), np.float32)
    locations[:,:,0] = x+x_offsets[:,None]
    locations[:,:,1] = seed_y + slope*x_offsets[:,None] + offsets
    scans = cv2.remap(rgb, locations, None, cv2.INTER_LINEAR).astype(float)
    centers, widths, contrasts = [], [], []
    for scan in scans:
        lum = scan.min(axis=1)
        peaks,_ = find_peaks(lum, prominence=8)
        peaks = peaks[abs(offsets[peaks]) <= 7]
        if not len(peaks):
            raise ValueError(("no ridge",x,seed_y))
        peak = max(peaks,key=lambda k:lum[k])
        yy = offsets[peak]
        left, right = (offsets>yy-10)&(offsets<yy-6), (offsets>yy+6)&(offsets<yy+10)
        sides = [np.median(scan[m],axis=0) for m in (left,right)]
        assert all(g-b>5 and g-(r+b)/2>5 for r,g,b in sides), (x,yy,sides)
        base=max(s.min() for s in sides)
        contrast = float(lum[peak]-base)
        assert contrast>=13, (x,yy,contrast)
        half=[(s.min()+lum[peak])/2 for s in sides]
        i=np.flatnonzero(lum[:peak] <= half[0])[-1]
        j=np.flatnonzero(lum[peak+1:] <= half[1])[0]+peak+1
        a=np.interp(half[0],lum[i:i+2],offsets[i:i+2])
        b=np.interp(half[1],lum[j-1:j+1][::-1],offsets[j-1:j+1][::-1])
        centers.append(seed_y+(a+b)/2)
        widths.append(b-a)
        contrasts.append(contrast)
    assert np.ptp(centers)<2 and min(widths)>1 and max(widths)<14, (x,centers,widths)
    return np.median(centers), np.ptp(centers), np.median(widths), min(contrasts)


class NativeCrop(soccer_lsd.SoccerLSD):
    @classmethod
    def inverse_transform(cls, lines, rotation, center, size):
        return super().inverse_transform(lines, rotation, center, np.asarray(size,dtype=int)-1)


def local_segments(detector,rgb,raw,label,use_distortion):
    output=[]
    kwargs = (raw["K"], raw["w2c"], raw["dist_coeffs"])
    current_project = soccer_lsd.project
    def project_with_lens(p,k,w,ignored=None):
        return current_project(p,k,w,raw["dist_coeffs"])
    for name in detector.line_names:
        if not name.startswith(label+" "):
            continue
        with patch.object(soccer_lsd,"project",project_with_lens if use_distortion else current_project):
            selected,_,_ = detector._lsd_ocv_backend(rgb, detector.lines_dict_3d[name], *kwargs,name)
        if selected is not None:
            output.extend(selected)
    return np.asarray(output).reshape(-1,4)


def sample_variants(rgb, raw, label, detector, cached):
    variants={"cached_poly":np.asarray(cached.get("2d_pts", np.empty((0,2))))}
    photo_geometry = detector.lines_dict_3d[label]
    for correct in (False,True):
        current = detector if correct else soccer_lsd.SoccerLSD()
        segments = local_segments(current,rgb,raw,label,correct)
        name = "distorted" if correct else "legacy"
        if len(segments)==0:
            variants[name+"_paint"]=np.empty((0,2))
            if correct:
                variants["distorted_poly"]=np.empty((0,2))
            continue
        if correct:
            mid_samples = current._line_sampling(segments)
            boxes = raw["bboxes"]
            if boxes is not None and len(boxes):
                inside = ((mid_samples[:,None,:] > boxes[:,:2])&(mid_samples[:,None,:]<boxes[:,2:])).all(axis=2)
                mid_samples = mid_samples[~inside.any(axis=1)]
            try:
                curve,_ = current.line_fitting(mid_samples)
                curve = current._uniform_downsample(curve) if current._line_bend_metric(curve)<=current.max_line_bend_ratio else np.empty((0,2))
                curve = current.filter_sample_points(curve,(0,0,rgb.shape[1],rgb.shape[0]))
                info={"2d_pts":curve,"3d_line":photo_geometry}
                if not current._line_reliable(label,info,raw["K"],raw["w2c"],raw["dist_coeffs"],rgb.shape[1],rgb.shape[0]):
                    curve = np.empty((0,2))
            except (ValueError, IndexError, TypeError, np.linalg.LinAlgError):
                curve=np.empty((0,2))
            variants["distorted_poly"]=np.asarray(curve).reshape(-1,2)
        world=np.linspace(*photo_geometry,3001)
        prior=soccer_lsd.project(world,raw["K"],raw["w2c"],raw["dist_coeffs"])
        # The separator disables the closing chord in visible_circle_samples.
        prior=np.vstack((prior,np.full((1,2),np.nan)))
        centers,_=visible_circle_samples(rgb,segments,prior,raw["bboxes"],None,
                                        current.line_sample_density,current.line_min_points,
                                        current.line_sample_points_max,current.line_extend/2)
        variants[name+"_paint"]=centers
    return variants


def metrics(rows):
    good=[r for r in rows if r["independent_offset_px"] is not None]
    off=np.array([abs(r["independent_offset_px"]) for r in good])
    within=int(np.count_nonzero(off<=2))
    all_offsets = [abs(r["pixel_only_offset_px"]) for r in rows if r["pixel_only_offset_px"] is not None]
    return dict(n=len(rows),frames=len({r["frame"] for r in rows}),confirmed=len(good),within_2=within,
                outside_graphic_frames=len({r["frame"] for r in good}),
                local_color_profile_n=len(all_offsets),
                local_color_profile_median_px=float(np.median(all_offsets)) if all_offsets else None,
                offset_median=float(np.median(off)) if len(off) else None,
                offset_p90=float(np.percentile(off,90)) if len(off) else None,
                focus_dist_px={str(fid):float(np.mean([r["new_error_px"] for r in rows if r["frame"]==fid]))
                               for fid in MANUAL if any(r["frame"]==fid for r in rows)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("D:/work_data/virtualAds_data"))
    args=p.parse_args()
    normal=args.data/"joint_refine_result_circle_normal"
    old=args.data/"joint_refine_result_circle_v2"
    out=normal/"lower_line_diagnosis/measurement"
    out.mkdir(parents=True,exist_ok=True)
    cams=[{r["frame_id"]:r for r in np.load(root/"refined_frames.npy",allow_pickle=True)} for root in [old,normal]]
    saved=np.load(normal/"analysis/solver_benchmark/problem.npy",allow_pickle=True).item()
    marks=dict(zip(saved["frame_ids"],saved["estimate_kwargs"]["paired_lines_lst"],strict=True))
    pts, stations, legacy_support=[],[],[]
    detector=NativeCrop()
    for path in sorted((args.data/"warmup_frames_dir").glob("*.npy")):
        raw=np.load(path,allow_pickle=True).item()
        raw["bboxes"]=np.asarray(raw["bboxes"] if raw["bboxes"] is not None else []).reshape(-1,4)
        fid=int(raw["index"])
        rgb=cv2.cvtColor(cv2.imread(str(args.data/"warmup_frames"/f"{fid:05}.png")),cv2.COLOR_BGR2RGB)
        for label in LABELS:
            cached=marks[fid].get(label,{})
            variants=sample_variants(rgb,raw,label,detector,cached)
            xyz=detector.lines_dict_3d[label]
            if not any(len(v) for v in variants.values()):
                continue
            lines=[ProjectedSegment(c[fid],xyz) for c in cams]
            physical_prior=ProjectedSegment(raw,xyz)
            for variant, points in variants.items():
                for i,point in enumerate(points):
                    # Image-only orientation evaluated independently from each emitted point cloud.
                    # Sort along its dominant axis to find a stable neighboring tangent.
                    order=np.argsort(points[:,np.argmax(np.ptp(points,axis=0))])
                    direction=fitted_normal(points[order],int(np.where(order==i)[0][0]))
                    reading=image_reading(rgb,point,direction,raw["bboxes"]) if direction is not None else None
                    pixel_only = reading
                    if direction is not None and screen_zone(*point)!="other":
                        # Keep the coarse positional warning as a separate field; evidence here is local RGB only.
                        with patch.object(holdout_circle_arcs,"screen_zone",lambda *xy:"other"):
                            pixel_only = image_reading(rgb,point,direction,raw["bboxes"])
                    projected=[c.nearest(point) for c in lines]
                    pts.append(dict(frame=fid,label=label,variant=variant,idx=i,x=point[0],y=point[1],
                                    image_zone=screen_zone(*point),
                                    independent_offset_px=(reading["gradient_offset"]+reading["halfheight_offset"])/2 if reading else None,
                                    pixel_only_offset_px=(pixel_only["gradient_offset"]+pixel_only["halfheight_offset"])/2 if pixel_only else None,
                                    old_error_px=projected[0]["dist_px"],new_error_px=projected[1]["dist_px"],
                                    new_projection_minus_fit_y_px=projected[1]["y"]-point[1]))
                    if variant=="cached_poly":
                        supports=cached["selected_points"]
                        gap=cKDTree(supports).query(point)[0]
                        u=cached["2d_pts_ori"]
                        legacy_support.append(dict(frame=fid,label=label,idx=i,x=point[0],y=point[1],
                                                   dist_selected_lsd_px=gap,dist_candidate_lsd_px=cKDTree(u).query(point)[0],
                                                   dist_init_projected_px=physical_prior.nearest(point)["dist_px"],
                                                   old_delta_y_px=projected[0]["y"]-point[1],new_delta_y_px=projected[1]["y"]-point[1],
                                                   error_px=projected[1]["dist_px"]))
            if fid in MANUAL and label==LABELS[0]:
                und=ProjectedSegment({**raw,"dist_coeffs":np.zeros(1)},xyz)
                for x,seed in MANUAL[fid]:
                    slope={151645:-.04,39934:.012,151438:-.078}[fid]
                    y,spread,width,contrast=raw_center(rgb,x,seed,slope)
                    values={}
                    for tag,seg in zip(["init_nolens","init","old","new"],[und,physical_prior,*lines],strict=True):
                        nearest=seg.nearest([x,y])
                        values[tag+"_px"]=nearest["dist_px"]
                        values[tag+"_dy_px"]=nearest["y"]-y
                    points=variants["cached_poly"]
                    detected_y=np.interp(x,points[:,0],points[:,1])
                    stations.append(dict(frame=fid,x=x,paint_y=y,scan_spread_px=spread,width_px=width,
                                         min_contrast=contrast,cached_y=detected_y,
                                         cached_minus_paint_y=detected_y-y,**values))
    write_rows(out/"samples.csv",pts)
    write_rows(out/"raw_stations.csv",stations)
    write_rows(out/"legacy_support.csv",legacy_support)
    groups={}
    for label in LABELS:
        groups[label]={}
        for variant in ("cached_poly","distorted_poly","legacy_paint","distorted_paint"):
            groups[label][variant]=metrics([r for r in pts if r["label"]==label and r["variant"]==variant])
    (out/"summary.json").write_text(json.dumps(groups,indent=2))
    print(json.dumps(groups))
    print(stations)
    station_figure(args.data, out, stations, marks, cams)


def station_figure(data, out, stations, marks, cameras):
    selected = [(151645,1380),(39934,700),(151438,1060)]
    width, height = 338, 128
    font_dir=Path("C:/Windows/Fonts")
    regular=ImageFont.truetype(str(font_dir/"msyh.ttc"),18)
    bold=ImageFont.truetype(str(font_dir/"msyhbd.ttc"),22)
    canvas=Image.new("RGB",(1058,110+len(selected)*196+18),"#f6f8f6")
    draw=ImageDraw.Draw(canvas)
    draw.text((18,12),"近侧边线：原图白漆、旧采样与两版相机",font=bold,fill="#203837")
    for col,text,color in [(0,"固定原图截线","#203837"),(1,"参与拟合的直线采样曲线","#9c3768"),(2,"旧投影（橙）/ 新投影（青）","#197877")]:
        draw.text((18+col*(width+5),57),text,font=regular,fill=color)
    for j,(fid,x) in enumerate(selected):
        r=next(row for row in stations if row["frame"]==fid and row["x"]==x)
        y=r["paint_y"]
        mid=(y+min(float(r["cached_y"]),y))/2
        x0=int(np.clip(x-width//2,0,1920-width))
        y0=int(np.clip(mid-height/2,0,1080-height))
        field=Image.open(data/"warmup_frames"/f"{fid:05}.png").convert("RGB")
        raw=np.asarray(field.crop((x0,y0,x0+width,y0+height))).copy()
        ink=raw.copy(); both=raw.copy()
        obs=marks[fid][LABELS[0]]
        points=np.asarray(obs["2d_pts"])
        local=points-[x0,y0]
        cv2.polylines(ink,[np.rint(local*16).astype(np.int32)],False,(206,61,129),1,cv2.LINE_AA,shift=4)
        for ix,cam in enumerate(cameras):
            seg=ProjectedSegment(cam[fid],obs["3d_line"])
            curve=seg.cv_at(np.linspace(0,1,1001))-[x0,y0]
            color=[(239,140,57),(24,199,197)][ix]
            cv2.polylines(both,[np.rint(curve*16).astype(np.int32)],False,color,1,cv2.LINE_AA,shift=4)
        row_y=89+196*j
        draw.text((18,row_y),f"{fid:05}   x = {x} px   漆心 y = {y:.2f} px",font=regular,fill="#263a38")
        for i,panel in enumerate([raw,ink,both]):
            left=18+i*(width+5)
            canvas.paste(Image.fromarray(panel),(left,row_y+32))
            sx=left+x-x0;sy=row_y+32+y-y0
            for xx in [left,left+width-5]:
                draw.line((xx,sy,xx+4,sy),fill="#ffe654",width=1)
            draw.line((sx,row_y+32,sx,row_y+36),fill="#ffe654",width=1)
        bottom=row_y+163
        draw.text((18,bottom),f"五条剖面中心跨度 {r['scan_spread_px']:.2f} px",font=regular,fill="#415d56")
        draw.text((18+width+5,bottom),f"采样曲线相对漆心 Δy {r['cached_minus_paint_y']:+.1f} px",font=regular,fill="#9c3768")
        draw.text((18+2*(width+5),bottom),f"最近投影相对漆心 Δy {r['old_dy_px']:+.1f} → {r['new_dy_px']:+.1f} px",font=regular,fill="#145f62")
    canvas.save(out/"native_stations.png")


if __name__=="__main__":
    main()
