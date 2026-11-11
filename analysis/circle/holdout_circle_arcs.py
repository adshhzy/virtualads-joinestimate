"""Freeze visible paint stations using only previous cameras and original RGB, then score a new calibration."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analysis.circle.center_circle_metrics import PhysicalCircle, edge_pair, edge_measure, write_csv
from analysis.circle.center_circle_sample_audit import screen_zone
from analysis.circle.compare_circle_calibrations import FOCUS, RADIUS, focus_plate, painted, read_rows, visible_paths


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cameras(root):
    return {int(row["frame_id"]): row for row in np.load(root / "refined_frames.npy", allow_pickle=True)}


class Ring:
    """Arc-length coordinates in native pixels on the previous camera's continuous projected circle."""
    def __init__(self, camera):
        self.circle = PhysicalCircle(camera, np.zeros(3), RADIUS)
        self.phase = np.linspace(0, 2*np.pi, 8193)
        self.p = self.circle.xy(self.phase)
        self.s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.p, axis=0), axis=1))]

    def locate(self, p):
        _, _, _, angle = self.circle.nearest(p)
        a = np.deg2rad(angle)
        s = np.interp(a, self.phase, self.s)
        tangent = (self.circle.xy(a + 1e-4) - self.circle.xy(a - 1e-4))[0]
        n = np.array([-tangent[1], tangent[0]])
        n /= np.linalg.norm(n)
        return float(s), n

    def separations(self, s, arc):
        gap = abs(s - np.asarray(arc))
        return np.minimum(gap, self.s[-1] - gap)


class FitInputs:
    def __init__(self, kwargs, i, ring):
        marks = kwargs["paired_lines_lst"][i]
        self.circle = np.asarray(marks["Middle circle"]["2d_pts"])
        self.support = np.asarray(marks["Middle circle"]["selected_points"])
        self.global_points = np.asarray(kwargs["gb_matching_dict"]["pts2d"][i])
        self.straight = np.concatenate([row["2d_pts"] for label, row in marks.items()
                                        if label != "Middle circle" and row["2d_pts"] is not None])
        self.sift = np.vstack([points[pair.index(i)] for pair, points in kwargs["loc_matching_dict"].items()
                               if i in pair])
        self.s = [ring.locate(p)[0] for p in self.circle]

    def gaps(self, p, ring, s):
        return {name: float(np.min(np.linalg.norm(xy-p, axis=1))) for name, xy in (
            ("circle_euclidean", self.circle), ("ancillary_lsd", self.support), ("global", self.global_points),
            ("straight", self.straight), ("sift", self.sift))} | {
                "circle_arc": float(ring.separations(s,self.s).min())}


# 62 px exceeds the sum of the worst-case training and checking patch radii:
# LSD center shift <=8, training support sqrt(9^2+24^2), check sqrt(8^2+23^2), interpolation.
GAPS = {"circle_euclidean": 62., "circle_arc": 50., "ancillary_lsd": 18.,
        "global": 32., "straight": 32., "sift": 32.}


def clearance(gaps):
    return all(gaps[k] >= threshold for k,threshold in GAPS.items())


def image_reading(rgb, p, n, boxes):
    """Read independent gradient-edge and half-height stripe centers at five parallel transects."""
    health = edge_measure(rgb, p, n, boxes, screen_zone(*p))
    if health["edge_status"] != "supported":
        return None
    v = np.arange(-23., 23.01, .25)
    t = np.array([-8., -4., 0., 4., 8.])
    xy = p + n*v[None,:,None] + np.array([-n[1],n[0]])*t[:,None,None]
    if np.any(xy < 0) or np.any(xy > np.array(rgb.shape[1::-1])-1):
        return None
    if len(boxes) and np.any(((xy[:,:,None,:] >= boxes[:,:2]) & (xy[:,:,None,:] <= boxes[:,2:])).all(axis=3)):
        return None
    scans = cv2.remap(rgb,xy.astype("f"),None,cv2.INTER_LINEAR).astype(float)
    edges, halves, widths = [], [], []
    for profile in scans:
        reason, feature = edge_pair(profile)
        if reason != "ok":
            return None
        _, center, width, _, _ = feature
        left=(v>=center-width/2-7)&(v<=center-width/2-3)
        right=(v>=center+width/2+3)&(v<=center+width/2+7)
        flanks=[np.median(profile[mask],axis=0) for mask in (left,right)]
        if any(f[1]-f[2]<5 for f in flanks):
            return None
        white = profile.min(axis=1)
        middle = np.flatnonzero(abs(v-center) <= width/2)
        peak=middle[np.argmax(white[middle])]
        heights = [(white[peak] + f.min())/2 for f in flanks]
        lo = np.flatnonzero(white[:peak] <= heights[0])
        hi = np.flatnonzero(white[peak+1:] <= heights[1])
        if not len(lo) or not len(hi):
            return None
        i, j = lo[-1], hi[0]+peak+1
        x0 = np.interp(heights[0],white[i:i+2],v[i:i+2])
        x1 = np.interp(heights[1],white[j-1:j+1][::-1],v[j-1:j+1][::-1])
        edges.append(center)
        halves.append(float((x0+x1)/2))
        widths.append(float(x1-x0))
    e,h=np.median(edges),np.median(halves)
    # Variation among parallel readings and alternative edge definition are an image-scale sensitivity.
    spread=float(max(np.ptp(edges),np.ptp(halves)))
    if spread > 2 or abs(e-h)>1 or min(widths)<1.25 or max(widths)>14:
        return None
    return dict(gradient_offset=float(e),halfheight_offset=float(h),scan_spread_px=spread,
                method_difference_px=float(abs(e-h)),width_px=float(np.median(widths)),
                contrast=float(health["edge_contrast"]))


def scan_candidates(rgb,ring,fit,boxes):
    candidates=[]
    for s in np.arange(0,ring.s[-1],16):
        xy = ring.circle.xy(np.interp(s,ring.s,ring.phase))[0]
        if np.any(xy<26) or np.any(xy>np.array(rgb.shape[1::-1])-27):
            continue
        if np.min(ring.separations(s,fit.s)) < GAPS["circle_arc"]:
            continue
        _,n=ring.locate(xy)
        matches=[]
        for shift in (0.,-12.,12.):
            seed = xy + n*shift
            first=image_reading(rgb,seed,n,boxes)
            if not first:
                continue
            p=seed+n*first["gradient_offset"]
            check=image_reading(rgb,p,n,boxes)
            if check:
                matches.append((p+n*check["gradient_offset"],check))
        if not matches or any(np.linalg.norm(p-matches[0][0])>1.5 for p,_ in matches):
            continue
        p,quality=matches[0]
        pos,n=ring.locate(p)
        gaps=fit.gaps(p,ring,pos)
        if clearance(gaps):
            candidates.append(dict(x=float(p[0]),y=float(p[1]),arc_s=pos,gaps=gaps,quality=quality))
    return candidates


def samples_sheet(out, roots, records):
    font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",15)
    rows=[]
    for fid in FOCUS:
        raw=Image.open(roots/f"{fid:05d}.png").convert("RGB")
        subset=[r for r in records if r["frame_id"]==fid and r["primary"]]
        for row in subset:
            cx,cy=np.rint([row["x"],row["y"]]).astype(int)
            patch=raw.crop((cx-60,cy-32,cx+60,cy+32)).resize((300,160),Image.Resampling.NEAREST)
            rows.append((row,patch))
    sheet=Image.new("RGB",(3*305, ((len(rows)+2)//3)*198),"#17282b")
    draw=ImageDraw.Draw(sheet)
    for idx,(r,patch) in enumerate(rows):
        x,y=305*(idx%3),198*(idx//3)
        draw.text((x+4,y+2),f"{r['frame_id']:05d}  ({r['x']:.1f}, {r['y']:.1f})",font=font,fill="white")
        sheet.paste(patch,(x+2,y+24))
        draw.line((x+152,y+20,x+152,y+23),fill="yellow")
        draw.line((x+152,y+184,x+152,y+188),fill="yellow")
        draw.text((x+4,y+182),f"{r['key']} / min circle {r['gaps']['circle_euclidean']:.0f} px",font=font,fill="#ddeada")
    sheet.save(out/"stations_raw.png")


def freeze(data,old,out):
    out.mkdir(parents=True,exist_ok=True)
    cache=old/"analysis/solver_benchmark/problem.npy"
    problem=np.load(cache,allow_pickle=True).item()
    raw={}
    for path in (data/"warmup_frames_dir").glob("*.npy"):
        frame=np.load(path,allow_pickle=True).item()
        if int(frame["index"]) in FOCUS:
            raw[int(frame["index"])]=frame
    legacy=data/"joint_refine_result/analysis/center_circle_review/independent_transects.csv"
    historical=read_rows(legacy)
    records=[]
    for fid in FOCUS:
        bgr=cv2.imread(str(data/"warmup_frames"/f"{fid:05d}.png"))
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        ring=Ring(cameras(old)[fid])
        fit=FitInputs(problem["estimate_kwargs"],problem["frame_ids"].index(fid),ring)
        boxes=np.asarray(raw[fid]["bboxes"]).reshape(-1,4)
        frame=[]
        for idx,r in enumerate(historical):
            if int(r["frame"])!=fid:
                continue
            p=np.array([float(r["paint_x"]),float(r["paint_y"])])
            s,n=ring.locate(p)
            gaps=fit.gaps(p,ring,s)
            quality=image_reading(rgb,p,n,boxes)
            frame.append(dict(key=f"H{idx+1}",frame_id=fid,x=float(p[0]),y=float(p[1]),arc_s=s,gaps=gaps,
                              source="prior_manual",quality=quality,
                              primary=bool(quality and clearance(gaps) and abs(quality["gradient_offset"])<=1.)))
        candidates=scan_candidates(rgb,ring,fit,boxes)
        chosen=[r["arc_s"] for r in frame if r["primary"]]
        # Prefer well-separated, image-supported regions. Fit movements and errors never enter ranking.
        for k in range(8-len(chosen)):
            remaining=[r for r in candidates if not chosen or ring.separations(r["arc_s"],chosen).min()>90]
            if not remaining:
                break
            def priority(r):
                sep=min(r["gaps"]["circle_euclidean"],min(r["gaps"][k] for k in ("global","sift","straight"))*2)
                spread=min(200,ring.separations(r["arc_s"],chosen).min()) if chosen else 200
                return spread + min(120,sep) + min(45,r["quality"]["contrast"]) * .3
            pick=max(remaining,key=priority)
            frame.append(pick|dict(key=f"A{k+1}",frame_id=fid,primary=True,source="pre_fit_rgb"))
            chosen.append(pick["arc_s"])
        records.extend(frame)
        print(fid,"candidates",len(candidates),"primary",[(r["key"],round(r["x"]),round(r["y"])) for r in frame if r["primary"]])
    if any(not any(r["frame_id"]==fid and r["primary"] for r in records) for fid in FOCUS):
        raise ValueError("No independent measurement in a focus frame")
    manifest=dict(protocol=dict(minimum_clearances_native_px=GAPS,new_sites_same_frame_minimum_arclength_px=90,
                                required_parallel_transects=5,maximum_scan_spread_px=2,
                                maximum_edge_vs_halfheight_difference_px=1,
                                source="Initial ROI and normals use V2. Centers from original RGB, historical coordinates frozen. "
                                       "Clearance from SIFT refers to fitted endpoint locations, not full descriptor footprints."),
                  evidence_sha256={str(p):digest(p) for p in [cache,old/"refined_frames.npy",legacy,
                                      *[data/"warmup_frames"/f"{fid:05d}.png" for fid in FOCUS]]},
                  records=records)
    blob=(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n").encode()
    destination=out/"manifest.json"
    if destination.is_file() and destination.read_bytes()!=blob:
        raise ValueError("The frozen manifest differs; retain it and specify another output for development.")
    destination.write_bytes(blob)
    samples_sheet(out,data/"warmup_frames",records)
    print("frozen",digest(destination))


def extend(data,old,out):
    """Trace neighboring white-paint stations around each already frozen strict site."""
    original=json.loads((out/"manifest.json").read_text())
    cache=np.load(old/"analysis/solver_benchmark/problem.npy",allow_pickle=True).item()
    source={}
    for path in (data/"warmup_frames_dir").glob("*.npy"):
        row=np.load(path,allow_pickle=True).item()
        if int(row["index"]) in FOCUS:
            source[int(row["index"])]=row
    all_rows=[]
    for site in (row for row in original["records"] if row["primary"]):
        fid=site["frame_id"]
        ring=Ring(cameras(old)[fid])
        fit=FitInputs(cache["estimate_kwargs"],cache["frame_ids"].index(fid),ring)
        boxes=np.asarray(source[fid]["bboxes"]).reshape(-1,4)
        rgb=cv2.cvtColor(cv2.imread(str(data/"warmup_frames"/f"{fid:05d}.png")),cv2.COLOR_BGR2RGB)
        p0=np.array([site["x"],site["y"]])
        baseline0=ring.circle.xy(np.interp(site["arc_s"],ring.s,ring.phase))[0]
        correction=p0-baseline0
        for offset in [-24,-16,-8,0,8,16,24]:
            record=dict(frame_id=fid,key=site["key"],offset_px=offset,accepted=False)
            if offset==0:
                all_rows.append(record|dict(accepted=True,x=site["x"],y=site["y"],gaps=site["gaps"],quality=site["quality"]))
                continue
            s=(site["arc_s"]+offset)%ring.s[-1]
            seed=ring.circle.xy(np.interp(s,ring.s,ring.phase))[0]+correction
            _,n=ring.locate(seed)
            q=image_reading(rgb,seed,n,boxes)
            if q is None or abs(q["gradient_offset"])>4:
                all_rows.append(record|{"reason":"no_consistent_local_paint"})
                continue
            p=seed+n*q["gradient_offset"]
            s,n=ring.locate(p)
            gaps=fit.gaps(p,ring,s)
            if not clearance(gaps):
                all_rows.append(record|{"reason":"training_clearance","gaps":gaps})
                continue
            quality=image_reading(rgb,p,n,boxes)
            if quality is None or abs(quality["gradient_offset"])>1:
                all_rows.append(record|{"reason":"paint_reread"})
                continue
            all_rows.append(record|dict(accepted=True,x=float(p[0]),y=float(p[1]),quality=quality,gaps=gaps))
    tracings=dict(primary_manifest_sha256=digest(out/"manifest.json"),offsets_px=[-24,-16,-8,0,8,16,24],
                  protocol="V2 projected arc lengths around frozen primary centers. Seed = original center plus "
                           "predicted relative motion along V2 arc. Snap to unmarked native RGB using the same strict "
                           "two-readout and independence gates. Satellites grouped by original patch, not independent replicates.",
                  records=all_rows)
    blob=(json.dumps(tracings,indent=2)+"\n").encode()
    target=out/"arc_manifest.json"
    if target.is_file() and target.read_bytes()!=blob:
        raise ValueError("Existing extension differs; preserve it and pass another output for development.")
    target.write_bytes(blob)
    for fid,key in dict.fromkeys((r["frame_id"],r["key"]) for r in all_rows):
        print(fid,key,[r["offset_px"] for r in all_rows if r["frame_id"]==fid and r["key"]==key and r["accepted"]])
    print("arc manifest",digest(target))


LABELS={
    151438:{"H1":"右弧","H2":"上弧","A1":"上弧"},
    8442:{"H3":"左弧","H4":"上弧","H5":"下弧","A1":"下弧","A2":"右下弧"},
    39934:{"H6":"左弧","H7":"上弧","H8":"下弧","H9":"右弧","A1":"右下弧"},
}


def scored(rows,old_cameras,new_cameras):
    circles=[{k:PhysicalCircle(c[k],np.zeros(3),RADIUS) for k in FOCUS} for c in (old_cameras,new_cameras)]
    result=[]
    for r in rows:
        p=np.array([r["x"],r["y"]])
        q={"frame_id":r["frame_id"],"key":r["key"],"arc_location":LABELS[r["frame_id"]][r["key"]],
           "x":float(p[0]),"y":float(p[1]),"primary":r.get("primary",True),"offset_px":r.get("offset_px",0)}
        for name,group in zip(("old","new"),circles):
            d,x,y,_=group[r["frame_id"]].nearest(p)
            if not (0<=x<1920 and 0<=y<1080):
                raise ValueError(f"Nearest projected point off screen for {r}")
            q.update({name+"_signed_px":d,name+"_nearest_x":x,name+"_nearest_y":y,name+"_abs_px":abs(d)})
        q["new_minus_old_abs_px"]=q["new_abs_px"]-q["old_abs_px"]
        for key,v in r["gaps"].items():
            q["nearest_"+key+"_px"]=v
        quality=r.get("quality") or {}
        q["scan_spread_px"]=quality.get("scan_spread_px")
        q["method_difference_px"]=quality.get("method_difference_px")
        q["passes_spatial_clearances"]=clearance(r["gaps"])
        q["strict_image_confirmation"]=bool(quality and abs(quality["gradient_offset"])<=1)
        failed=[f"{name}={r['gaps'][name]:.1f}<{minimum:.0f}" for name,minimum in GAPS.items()
                if r["gaps"][name]<minimum]
        if not q["strict_image_confirmation"]:
            failed.append("strict_image_read")
        q["eligibility"]="|".join(failed) if failed else "eligible"
        result.append(q)
    return result


def average(rows):
    return dict(n=len(rows),old_mae_px=float(np.mean([r["old_abs_px"] for r in rows])),
                new_mae_px=float(np.mean([r["new_abs_px"] for r in rows])),
                improved=sum(r["new_abs_px"]<r["old_abs_px"] for r in rows))


def contact(out,data,metrics,oldcams,newcams):
    width=1050
    canvas=Image.new("RGB",(width,742),"#f0f4f0")
    draw=ImageDraw.Draw(canvas)
    def font(size):
        return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",size)
    draw.text((15,6),"三帧中圈投影与原图白漆",font=font(26),fill="#173331")
    draw.text((15,47),"每组左为原图，右为叠加。橙色虚线为地面残差版，青色实线为像素法向残差版。刻线指向测得的漆心。",font=font(16),fill="#365555")
    draw.text((15,80),"严格留出弧段上的读数",font=font(20),fill="#123a36")
    draw.text((535,80),"此前固定的重点截线",font=font(20),fill="#123a36")
    for ri,(fid,second) in enumerate(((151438,"H1"),(8442,"H5"),(39934,"H8"))):
        raw=cv2.imread(str(data/"warmup_frames"/f"{fid:05d}.png"))
        paths=[visible_paths(c[fid],raw.shape[1::-1])[0] for c in (oldcams,newcams)]
        overlay=painted(raw,*paths,{"old","new"})
        for j,key in enumerate(("A1",second)):
            row=next(r for r in metrics if r["frame_id"]==fid and r["key"]==key)
            x=15+j*520
            y=119+ri*204
            draw.text((x,y),f"{fid:05d}  {row['arc_location']}   {row['old_abs_px']:.2f} → {row['new_abs_px']:.2f} px",font=font(19),fill="#1c403d")
            p=np.array([row["x"],row["y"]])
            cx,cy=np.rint(p).astype(int)
            x0=int(np.clip(cx-50,0,raw.shape[1]-100));y0=int(np.clip(cy-27,0,raw.shape[0]-54))
            for k,img in enumerate((raw,overlay)):
                tile=Image.fromarray(cv2.cvtColor(img[y0:y0+54,x0:x0+100],cv2.COLOR_BGR2RGB))
                tile=tile.resize((246,133),Image.Resampling.NEAREST)
                xx=x+k*251;yy=y+35
                canvas.paste(tile,(xx,yy))
                tx=xx+(p[0]-x0+.5)*246/100
                ty=yy+(p[1]-y0+.5)*133/54
                draw.line((tx,yy-3,tx,yy-1),fill="#e0b61e",width=2)
                draw.line((xx-4,ty,xx-1,ty),fill="#e0b61e",width=2)
                draw.line((tx,yy+133,tx,yy+135),fill="#e0b61e",width=2)
            draw.text((x,y+170),f"漆心 ({row['x']:.1f}, {row['y']:.1f})",font=font(14),fill="#416360")
    canvas.save(out/"focus_three.png")


def report(out,metrics,summary):
    lines=[
        "# 预先冻结的中圈验证弧段","",
        "两种相机在同一原图上的物理圆半径均为 9.15 m。下表以每条短弧为单位，在固定白漆中心到各自带畸变投影圆的最近位置量取像素距离。",
        "",
        "| 帧和弧段 | 跨度 | 漆心截线数 | 地面残差版 MAE | 像素法向版 MAE |",
        "|---|---:|---:|---:|---:|",
    ]
    for a in summary["arc_segments"]:
        lines.append(f"| {a['frame_id']:05d} {a['arc_location']} | {a['span_px']:.0f} px | {a['n']} | "
                     f"{a['old_mae_px']:.2f} px | {a['new_mae_px']:.2f} px |")
    ea=summary["equal_arc_mae"]
    lines.extend(["",f"三条有多条有效截线的连续弧段各自等权后，平均距离为 "
                  f"{ea['old_mae_px']:.2f} → {ea['new_mae_px']:.2f} px。08442 右下方的第四处只通过一个截面，单列。"
                  "同一条弧上的截线相邻，不能当作独立帧计数。",
                  "", "严格验证位置与实际中圈观测至少相距 62 px，沿旧版投影圆的弧长至少相距 50 px，与已保留的辅助 LSD 支撑位置至少相距 18 px。"
                  "与全局点、SIFT 匹配端点、直线点均至少相距 32 px。SIFT 间距按匹配坐标衡量，描述子本身可能使用较大图像窗口。"
                  "每处须在原图的五条相邻剖面读出一致的双侧漆边，同时通过半高读数校验。旧版相机仅提供搜索区域和读数方向，白漆定位取自原图。",
                  "", "此前固定的九条截线在两版之间也完全相同。下表给出每一处的空间间距和独立图像检查。", "",
                  "| 帧和位置 | 漆心坐标 | 最近中圈点 | 最近全局点 | 最近 SIFT | 通过全部空间条件 | 通过严格原图检查 | 两版误差 px |",
                  "|---|---|---:|---:|---:|---|---|---|"])
    for r in metrics:
        if r["primary"]:
            continue
        tf=lambda condition: "是" if condition else "否"
        lines.append(f"| {r['frame_id']:05d} {r['arc_location']} | ({r['x']:.1f}, {r['y']:.1f}) | "
                     f"{r['nearest_circle_euclidean_px']:.1f} | {r['nearest_global_px']:.1f} | "
                     f"{r['nearest_sift_px']:.1f} | {tf(r['passes_spatial_clearances'])} | "
                     f"{tf(r['strict_image_confirmation'])} | {r['old_abs_px']:.2f} → {r['new_abs_px']:.2f} |")
    lines.extend(["","[四处验证位置原图](./stations_raw.png) · [重点位置投影叠加](./focus_three.png) · "
                  "[逐点空间间距](./metrics.csv) · [逐截线误差](./arc_metrics.csv) · [冻结清单](./manifest.json)"])
    (out/"review.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def score(data,old,new,out):
    manifest=json.loads((out/"manifest.json").read_text())
    for path,sha in manifest["evidence_sha256"].items():
        if digest(Path(path))!=sha:
            raise ValueError(f"Frozen source changed: {path}")
    traced=json.loads((out/"arc_manifest.json").read_text())
    if traced["primary_manifest_sha256"]!=digest(out/"manifest.json"):
        raise ValueError("Primary record and arc evidence differ")
    oldcams,newcams=cameras(old),cameras(new)
    metrics=scored(manifest["records"],oldcams,newcams)
    arcs=scored([r for r in traced["records"] if r["accepted"]],oldcams,newcams)
    write_csv(out/"metrics.csv",metrics)
    write_csv(out/"arc_metrics.csv",arcs)
    groups=[]
    for fid,key in dict.fromkeys((r["frame_id"],r["key"]) for r in arcs):
        local=[r for r in arcs if r["frame_id"]==fid and r["key"]==key]
        span=max(r["offset_px"] for r in local)-min(r["offset_px"] for r in local)
        groups.append(dict(frame_id=fid,key=key,arc_location=LABELS[fid][key],span_px=span,**average(local)))
    multi=[g for g in groups if g["span_px"]>0]
    summary=dict(manifest_sha256=digest(out/"manifest.json"),arc_manifest_sha256=digest(out/"arc_manifest.json"),
                 new_solution_sha256=digest(new/"refined_frames.npy"),
                 primary_stations=average([r for r in metrics if r["primary"]]),
                 historical_stations=average([r for r in metrics if not r["primary"]]),
                 arc_segments=groups,equal_arc_mae=dict(arc_count=len(multi),transect_count=sum(r["n"] for r in multi),
                             old_mae_px=float(np.mean([g["old_mae_px"] for g in multi])),
                             new_mae_px=float(np.mean([g["new_mae_px"] for g in multi])),
                             improved_arcs=sum(g["new_mae_px"]<g["old_mae_px"] for g in multi)),
                 scope="Three focus frames share cameras with the fitted data. Primary arc locations have no nearby "
                       "fitted circle/global/SIFT/straight endpoints. Transects on one arc are correlated. "
                       "Historical locations were selected on source images, with varying clearance from fitting observations.",
                 by_frame={str(fid):{k:average([r for r in metrics if r["frame_id"]==fid and r["primary"]==primary])
                           for k,primary in (("primary",True),("historical",False))} for fid in FOCUS})
    (out/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    for fid in FOCUS:
        frame=cv2.imread(str(data/"warmup_frames"/f"{fid:05d}.png"))
        a,b=[visible_paths(c[fid],frame.shape[1::-1])[0] for c in (oldcams,newcams)]
        focus_plate(fid,frame,painted(frame,a,b,{"old"}),painted(frame,a,b,{"new"}),
                    sorted([r for r in metrics if r["frame_id"]==fid],key=lambda r:not r["primary"]),out/f"{fid:05d}.png")
    contact(out,data,metrics,oldcams,newcams)
    report(out,metrics,summary)
    print(json.dumps({k:summary[k] for k in ("primary_stations","historical_stations","arc_segments","equal_arc_mae")},ensure_ascii=True))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["freeze","extend","score"])
    parser.add_argument("--data",type=Path,default=Path("D:/work_data/virtualAds_data"))
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--new",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    old=args.baseline or args.data/"joint_refine_result_circle_v2"
    new=args.new or args.data/"joint_refine_result_circle_normal"
    out=args.out or new/"holdout"
    if args.mode=="freeze":
        freeze(args.data,old,out)
    elif args.mode=="extend":
        extend(args.data,old,out)
    else:
        score(args.data,old,new,out)


if __name__=="__main__":
    main()
