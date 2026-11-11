"""Compare two final calibrations on the same unmarked source images and frozen paint measurements."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analysis.circle.center_circle_metrics import PhysicalCircle, write_csv


RADIUS = 9.15
OLD = (37, 137, 255)  # orange in the original BGR images
NEW = (222, 235, 30)  # cyan
FOCUS = (151438, 8442, 39934)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_solution(path, ids):
    frames = list(np.load(path / "refined_frames.npy", allow_pickle=True))
    result = {int(row["frame_id"]): row for row in frames}
    if len(result) != len(frames) or set(result) != set(ids):
        raise ValueError(f"Final camera records do not match input frame IDs: {path}")
    with np.load(path / "refined_result.npz") as z:
        if set(map(int, z["frame_ids"])) != set(ids):
            raise ValueError(f"NPZ frame IDs differ at {path}")
    return result


def solver_circle_samples(path, ids):
    cache=np.load(path/"analysis/solver_benchmark/problem.npy",allow_pickle=True).item()
    cache_ids=list(map(int,cache["frame_ids"]))
    markings=cache["estimate_kwargs"]["paired_lines_lst"]
    if len(cache_ids)!=len(markings) or len(cache_ids)!=len(ids) or set(cache_ids)!=set(ids):
        raise ValueError(f"Solver observation IDs do not match final frames at {path}")
    observations={}
    for fid,frame in zip(cache_ids,markings):
        pts=frame.get("Middle circle",{}).get("2d_pts")
        arr=np.empty((0,2)) if pts is None else np.asarray(pts,dtype=float)
        if arr.ndim!=2 or arr.shape[1]!=2 or not np.isfinite(arr).all():
            raise ValueError(f"Invalid actual circle observation at frame {fid} in {path}")
        observations[fid]=arr
    return observations


def visible_paths(camera, size, intervals=8192):
    """Clip projected circle segments in native pixels; never join through hidden regions."""
    w, h = size
    theta = np.linspace(0., 2*np.pi, intervals+1)
    world = np.column_stack((RADIUS*np.cos(theta), RADIUS*np.sin(theta), np.zeros_like(theta)))
    W = camera["w2c"]
    xyz = world @ W[:3,:3].T + W[:3,3]
    d = np.zeros(5); d[:len(camera["dist_coeffs"])] = camera["dist_coeffs"]
    pixels = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), camera["K"], d)[0].reshape(-1,2)
    p, v = pixels[:-1], np.diff(pixels,axis=0)
    good = ((xyz[:-1,2] > 1.e-6) & (xyz[1:,2] > 1.e-6) & np.isfinite(p).all(axis=1)
            & np.isfinite(v).all(axis=1))
    t0,t1 = np.zeros(intervals),np.ones(intervals)
    for axis, limit in enumerate((w-1,h-1)):
        parallel = abs(v[:,axis])<1.e-12
        good &= ~(parallel & ((p[:,axis]<0) | (p[:,axis]>limit)))
        indices = ~parallel & good
        t_low = -p[indices,axis]/v[indices,axis]
        t_high = (limit-p[indices,axis])/v[indices,axis]
        t0[indices]=np.maximum(t0[indices],np.minimum(t_low,t_high))
        t1[indices]=np.minimum(t1[indices],np.maximum(t_low,t_high))
    on = np.flatnonzero(good & (t1>t0))
    paths=[]
    for run in np.split(on,np.flatnonzero(np.diff(on)!=1)+1):
        if run.size:
            start = p[run[0]] + t0[run[0]] * v[run[0]]
            ends = p[run] + t1[run,None]*v[run]
            paths.append(np.vstack([start,ends]))
    length=sum(float(np.linalg.norm(np.diff(x,axis=0),axis=1).sum()) for x in paths)
    return paths, length, float((t1[on]-t0[on]).sum()/intervals)


def dashes(paths):
    dashed=[]
    for path in paths:
        cum=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
        for start in np.arange(0.,cum[-1],24.):
            end = min(start+13.,cum[-1])
            idx=(cum>start)&(cum<end)
            endpoints=np.array([[np.interp(t,cum,path[:,axis]) for axis in (0,1)] for t in (start,end)])
            dashed.append(np.vstack([endpoints[0],path[idx],endpoints[1]]))
    return dashed


def stroke(rgb, paths, color, thick):
    curves = [np.rint(line*16).astype(np.int32) for line in paths if len(line)>=2]
    if curves:
        cv2.polylines(rgb,curves,False,color,thick,cv2.LINE_AA,shift=4)


def painted(frame, old_paths, new_paths, modes):
    out=frame.copy()
    if "new" in modes:
        stroke(out,new_paths,(33,33,33),5)
        stroke(out,new_paths,NEW,3)
    if "old" in modes:
        dashed=dashes(old_paths)
        stroke(out,dashed,(35,35,35),4)
        stroke(out,dashed,OLD,2)
    return out


def mark_samples(image, before, after):
    h,w=image.shape[:2]
    for points,color,radius,is_previous in [(before,OLD,8,True),(after,NEW,5,False)]:
        for p in points:
            x,y=np.rint(p).astype(int)
            if not (0<=x<w and 0<=y<h):
                continue
            if is_previous:
                vertices=np.array([[x-radius,y-radius],[x+radius,y-radius],[x+radius,y+radius],[x-radius,y+radius]])
            else:
                vertices=np.array([[x,y-radius],[x+radius,y],[x,y+radius],[x-radius,y]])
            for ink,thick in [((33,33,33),4),(color,2)]:
                cv2.polylines(image,[vertices.astype(np.int32)],True,ink,thick,cv2.LINE_AA)


def nearest_observation(camera,point,size):
    # Re-use the independently verified near-continuous distance estimator for
    # front-facing physical circles. Out-of-image nearest points are identified.
    if camera is None:
        return None,None,None,None
    dist,x,y,_=camera.nearest(point)
    return dist,x,y,bool(0<=x<size[0] and 0<=y<size[1])


def metrics(pairs):
    if not pairs:
        return dict(n=0,old_mae_px=None,new_mae_px=None,old_median_px=None,new_median_px=None,
                    old_p90_px=None,new_p90_px=None,improved_count=0,old_mean_signed_px=None,new_mean_signed_px=None)
    values=np.asarray(pairs,dtype=float)
    a,b=np.abs(values.T)
    return dict(n=len(a),old_mae_px=float(a.mean()),new_mae_px=float(b.mean()),
                old_median_px=float(np.median(a)),new_median_px=float(np.median(b)),
                old_p90_px=float(np.percentile(a,90)),new_p90_px=float(np.percentile(b,90)),
                improved_count=int(np.count_nonzero(b<a)),
                old_mean_signed_px=float(values[:,0].mean()),new_mean_signed_px=float(values[:,1].mean()))


def observations(review):
    detected=read_rows(review/"center_circle_points.csv")
    by_frame={}
    for row in detected:
        fid=int(row["frame_id"])
        src=by_frame.setdefault(fid,[])
        xy=np.array([float(row["x_px"]),float(row["y_px"])])
        n=np.array([float(row["nx"]),float(row["ny"])])
        src.append(("old_samples", row["sample_index"],xy,None))
        if row["edge_status"]=="supported":
            src.append(("common_paint",row["sample_index"],xy+n*float(row["edge_offset_px"]),None))
    stations=read_rows(review/"independent_transects.csv")
    for i,row in enumerate(stations):
        p=np.array([float(row["paint_x"]),float(row["paint_y"])])
        by_frame.setdefault(int(row["frame"]),[]).append(("heldout",str(i),p,row))
    counts={label:sum(group==label for records in by_frame.values() for group,*_ in records)
            for label in ("old_samples","common_paint","heldout")}
    if counts!={"old_samples":321,"common_paint":204,"heldout":9}:
        raise ValueError(f"Frozen baseline evidence changed: {counts}")
    if set(map(int,(row["frame"] for row in stations))) != set(FOCUS):
        raise ValueError("The frozen transect frame IDs do not match the review.")
    return by_frame


def focus_plate(fid, raw, old_view, new_view, stations, destination):
    w,h=raw.shape[1],raw.shape[0]
    tile_w,tile_h=321,180  # 107×60 original pixels enlarged by exactly three
    img=Image.new("RGB",(3*tile_w+40,70+len(stations)*(tile_h+40)+40),"#192327")
    draw=ImageDraw.Draw(img)
    font_file=Path("C:/Windows/Fonts/arial.ttf")
    font=ImageFont.truetype(str(font_file),17) if font_file.exists() else ImageFont.load_default()
    draw.text((12,9),f"FRAME {fid:05d}  /  fixed measured stripe centers",font=font,fill="white")
    for j,title in enumerate(["Raw image", "Previous calibration | dashed", "New calibration | solid"]):
        draw.text((12+j*(tile_w+7),41),title,font=font,fill=("white","#ff982f","#3ee8e4")[j])
    for k,station in enumerate(stations):
        p=np.array([station["x"],station["y"]])
        x0=int(np.clip(np.rint(p[0])-int(tile_w/6),0,w-int(tile_w/3)))
        y0=int(np.clip(np.rint(p[1])-int(tile_h/6),0,h-int(tile_h/3)))
        srcw,srch=int(tile_w/3),int(tile_h/3)
        y=69+k*(tile_h+40)
        for j,frame in enumerate((raw,old_view,new_view)):
            crop=frame[y0:y0+srch,x0:x0+srcw].copy()
            if j:
                # Preserve the photographed paint itself at the measured center;
                # the curve remains visible on both sides of this small aperture.
                yy,xx=np.ogrid[y0:y0+srch,x0:x0+srcw]
                core=(xx-p[0])**2+(yy-p[1])**2<=3.5**2
                crop[core]=raw[y0:y0+srch,x0:x0+srcw][core]
            tile=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
            tile=tile.resize((tile_w,tile_h),Image.Resampling.NEAREST)
            x=12+j*(tile_w+7);img.paste(tile,(x,y))
            # Ticks live around the crop; do not paint over the reference stripe.
            px=x+int((p[0]-x0+.5)*tile_w/srcw);py=y+int((p[1]-y0+.5)*tile_h/srch)
            draw.line((px,y-5,px,y-1),fill="#ffec70",width=2);draw.line((x-5,py,x-1,py),fill="#ffec70",width=2)
            if j:
                side=("old","new")[j-1]
                nx,ny=station[side+"_nearest_x"],station[side+"_nearest_y"]
                if nx is not None:
                    target_x=x+(nx-x0+.5)*tile_w/srcw;target_y=y+(ny-y0+.5)*tile_h/srch
                    color=("#ff982f","#3ee8e4")[j-1]
                    if x+4<target_x<x+tile_w-4 and y+4<target_y<y+tile_h-4:
                        draw.line((target_x,y+tile_h,target_x,y+tile_h+3),fill=color,width=2)
                        draw.line((x+tile_w,target_y,x+tile_w+3,target_y),fill=color,width=2)
                        if np.linalg.norm(np.array([nx,ny])-p)>5:
                            draw.ellipse((target_x-3,target_y-3,target_x+3,target_y+3),outline=color,width=2)
        draw.text((12,y+tile_h+5),f"paint ({p[0]:.2f}, {p[1]:.2f}) px",font=font,fill="#f9ed8d")
        for j,side in enumerate(("old","new"),start=1):
            error=station[side+"_signed_px"]
            draw.text((12+j*(tile_w+7),y+tile_h+5),
                      f"signed normal gap {error:+.2f} px" if error is not None else "circle behind camera",
                      font=font,fill="white")
    draw.text((12,img.height-29),"3x original pixels. Top/left ticks locate paint; bottom/right ticks locate the nearest projection.",
              font=font,fill="#b0c4c7")
    img.save(destination)


def gallery(out,rows,summary):
    payload=json.dumps(rows,ensure_ascii=True,separators=(",",":")).replace("<","\\u003c")
    pooled=json.dumps(summary["groups"],ensure_ascii=True,separators=(",",":")).replace("<","\\u003c")
    page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>中圈标定前后对照</title><style>
body{max-width:1400px;margin:auto;padding:20px;font:16px system-ui;color:#20333b;background:#f5f7f7}h1{font-size:1.5em}
nav,.legend{display:flex;align-items:center;flex-wrap:wrap;gap:10px;margin:12px 0}button,select{font:inherit;padding:5px 12px}button{cursor:pointer}
figure{margin:0}img{width:100%;height:auto;display:block}.legend span{padding:2px 7px;background:white}.orange{border-left:6px dashed #f68225}.cyan{border-left:6px solid #00b5bf}
#focusimg{max-width:1100px;margin-top:7px}p{line-height:1.5}.hidden{display:none}a{color:#006775}
table{border-collapse:collapse;width:min(100%,940px);margin:10px 0}th,td{padding:5px 10px;text-align:left;border-bottom:1px solid #cfdbd9}
</style><h1>原图上的物理中圈投影</h1><nav><button id="prev">上一帧</button><select id="frame" aria-label="帧"></select><button id="next">下一帧</button><label><input id="raw" type="checkbox">只看未标注原图</label><label><input id="samples" type="checkbox">显示旧 / 新求解器实际中圈采样点</label></nav>
<nav>独立测线帧 <button data-fid="151438">151438</button><button data-fid="8442">08442</button><button data-fid="39934">39934</button></nav>
<div class="legend"><span class="orange">橙色虚线 · 旧标定完成值</span><span class="cyan">青色实线 · 新标定完成值</span><span id="samplelegend" hidden>橙色大方框 · 旧采样点　青色小菱形 · 新采样点</span></div>
<figure><a id="full"><img id="main" alt="原图上的投影对照"></a></figure><p id="detail"></p>
<p>图上曲线是半径 9.15 m 的物理中圈在原始畸变像素中的投影。漆带误差只在有固定图像测量的位置统计。点数为零的帧没有相应的测量。</p>
<table><thead><tr><th>固定证据</th><th>本帧点数</th><th>本帧均值，旧 → 新（px）</th><th>全部点数</th><th>全体均值，旧 → 新（px）</th></tr></thead><tbody id="metrics"></tbody></table>
<section id="focus" class="hidden"><b>同一漆带中心的局部对照</b><a id="focuslink"><img id="focusimg" alt="原始、旧和新在固定测线处的放大图"></a></section>
<p><a href="comparison_summary.json">统计摘要</a> · <a href="frame_metrics.csv">逐帧结果</a> · <a href="point_metrics.csv">逐点结果</a></p>
<script>const rows=PAYLOAD,all=POOLED;const e=id=>document.getElementById(id),f=e('frame');for(const q of rows)f.add(new Option(String(q.frame_id).padStart(5,'0'),q.frame_id));
function show(){const q=rows[f.selectedIndex],raw=e('raw').checked,points=!raw&&e('samples').checked,url=raw?q.raw:(points?q.sample_overlay:q.overlay);e('samples').disabled=raw;e('samplelegend').hidden=!points;
e('main').src=url;e('full').href=url;e('detail').textContent='可见中圈投影旧 / 新 '+q.old_visible_px.toFixed(0)+' / '+q.new_visible_px.toFixed(0)+' px；求解器实际采样旧 / 新 '+q.old_solver_samples+' / '+q.new_solver_samples+'。'+(!q.old_visible_px&&!q.new_visible_px?' 两个相机的中圈都未进入此画面。':'');
const b=e('metrics');b.replaceChildren();const fmt=(a,z)=>a==null||z==null?'—':a.toFixed(2)+' → '+z.toFixed(2);for(const [k,v] of Object.entries({old_samples:'原标定固定中圈样本',common_paint:'相同图像估计漆心',heldout:'独立测线漆心'})){const row=b.insertRow();for(const val of [v,q[k+'_input_n'],fmt(q[k+'_old_mae_px'],q[k+'_new_mae_px']),all[k].n,fmt(all[k].old_mae_px,all[k].new_mae_px)])row.insertCell().textContent=val;}
e('focus').classList.toggle('hidden',!q.focus);if(q.focus){e('focusimg').src=q.focus;e('focuslink').href=q.focus;}
e('prev').disabled=f.selectedIndex===0;e('next').disabled=f.selectedIndex===rows.length-1;location.hash='frame='+q.frame_id;}
e('prev').onclick=()=>{f.selectedIndex--;show()};e('next').onclick=()=>{f.selectedIndex++;show()};f.onchange=e('raw').onchange=e('samples').onchange=show;
for(const btn of document.querySelectorAll('[data-fid]'))btn.onclick=()=>{f.value=btn.dataset.fid;show()};
const target=new URLSearchParams(location.hash.slice(1)).get('frame');f.value=rows.some(q=>String(q.frame_id)===target)?target:'151438';show();</script></html>"""
    (out/"index.html").write_text(page.replace("PAYLOAD",payload).replace("POOLED",pooled),encoding="utf-8")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--old",type=Path)
    ap.add_argument("--new",type=Path)
    ap.add_argument("--output",type=Path)
    args=ap.parse_args();data=args.data.resolve()
    old=(args.old or data/"joint_refine_result").resolve()
    new=(args.new or data/"joint_refine_result_circle_v2").resolve()
    out=(args.output or new/"center_circle_comparison").resolve()
    if old==new:
        raise ValueError("Select two distinct final calibrations.")
    cache=np.load(old/"analysis/solver_benchmark/problem.npy",allow_pickle=True).item()
    ids=list(map(int,cache["frame_ids"]))
    previous,current=load_solution(old,ids),load_solution(new,ids)
    frozen=observations(old/"analysis/center_circle_review")
    actual={"old":solver_circle_samples(old,ids),"new":solver_circle_samples(new,ids)}
    for directory in ("images","with_samples","focus"):
        (out/directory).mkdir(parents=True,exist_ok=True)
    reviewed=[];point_rows=[];gallery_rows=[];actual_points=[]
    for fid in sorted(ids):
        path=data/"warmup_frames"/f"{fid:05d}.png"
        frame=cv2.imread(str(path))
        if frame is None:raise FileNotFoundError(path)
        size=frame.shape[1::-1]
        states={"old":previous[fid],"new":current[fid]}
        row={"frame_id":fid}
        paths={};curves={}
        for side,camera in states.items():
            paths[side],length,fraction=visible_paths(camera,size)
            row[side+"_visible_px"]=length
            row[side+"_visible_world_arc_fraction"]=fraction
            if fid in frozen:
                # Measurements can remain in bounds even if the fitted arc moves
                # outside the image. Preserve and flag that case in the point CSV.
                W=camera["w2c"]
                entirely_front=W[2,3]-RADIUS*np.linalg.norm(W[2,:2])>1.e-6
                curves[side]=PhysicalCircle(camera,np.zeros(3),RADIUS) if entirely_front else None
        overlay=painted(frame,paths["old"],paths["new"],{"old","new"})
        filename=f"images/{fid:05d}.jpg"
        if not cv2.imwrite(str(out/filename),overlay,[cv2.IMWRITE_JPEG_QUALITY,96]):
            raise OSError(out/filename)
        marked=overlay.copy()
        mark_samples(marked,actual["old"][fid],actual["new"][fid])
        marked_file=f"with_samples/{fid:05d}.jpg"
        if not cv2.imwrite(str(out/marked_file),marked,[cv2.IMWRITE_JPEG_QUALITY,96]):
            raise OSError(out/marked_file)
        for side,observed in actual.items():
            row[side+"_solver_samples"]=len(observed[fid])
            for i,(x,y) in enumerate(observed[fid]):
                actual_points.append(dict(frame_id=fid,calibration=side,sample_index=i,x_px=x,y_px=y))
        stations=[]
        for group,key,xy,station in frozen.get(fid,[]):
            if not np.all((xy>=0)&(xy<np.array(size))):
                raise ValueError(f"Frozen reference lies outside its source: {fid} {group} {key}")
            item=dict(frame_id=fid,group=group,point_key=key,x=float(xy[0]),y=float(xy[1]))
            for name in ("coordinate_read","fixed_coordinate","visual_seed","stripe_width_on_transect_px"):
                item[name]=None if station is None else station[name]
            for side,curve in curves.items():
                dist,x,y,inside=nearest_observation(curve,xy,size)
                item.update({side+"_signed_px":dist,side+"_nearest_x":x,side+"_nearest_y":y,side+"_nearest_in_image":inside})
            if station and (item["old_signed_px"] is None or
                            abs(abs(item["old_signed_px"]) - float(station["refined_normal_distance_px"]))>.01):
                raise ValueError(f"Previous refined solution does not reproduce fixed transect {fid}, {key}")
            point_rows.append(item)
            if group=="heldout":stations.append(item)
        for group in ("old_samples","common_paint","heldout"):
            records=[r for r in point_rows if r["frame_id"]==fid and r["group"]==group]
            row[group+"_input_n"]=len(records)
            valid=[(r["old_signed_px"],r["new_signed_px"]) for r in records
                   if r["old_signed_px"] is not None and r["new_signed_px"] is not None]
            for key,val in metrics(valid).items():row[group+"_"+key]=val
        reviewed.append(row)
        focus=None
        if stations:
            focus=f"focus/{fid:05d}.png"
            focus_plate(fid,frame,painted(frame,paths["old"],[],{"old"}),
                        painted(frame,[],paths["new"],{"new"}),stations,out/focus)
        gallery_rows.append(dict(**row,overlay=filename,sample_overlay=marked_file,focus=focus,raw=quote(os.path.relpath(path,out).replace(os.sep,"/"),safe="/")))
    summ=dict(frames=len(ids),radius_m=RADIUS,previous=str(old),new=str(new),groups={},
              frame_ids_with_no_visible_old_arc=[r["frame_id"] for r in reviewed if r["old_visible_px"]==0],
              frame_ids_with_no_visible_new_arc=[r["frame_id"] for r in reviewed if r["new_visible_px"]==0],
              coverage_definition="Positive-depth physical circle paths clipped against original native image extent; lengths are projected visible arc pixels, not observed paint.",
              group_definition={"old_samples":"Frozen 321 fitted samples from old estimator, not an independent reference.",
                                "common_paint":"Fixed edge-based paint centers attached to old samples; same 204 coordinates, not independent of site selection.",
                                "heldout":"Nine manually preselected scan locations on unannotated originals of three frames; frozen paint centers from the prior review, not population ground truth."})
    summ["sha256"]={}
    for label,path in (("old_final_frames",old/"refined_frames.npy"),("new_final_frames",new/"refined_frames.npy"),
                       ("old_solver_observations",old/"analysis/solver_benchmark/problem.npy"),
                       ("new_solver_observations",new/"analysis/solver_benchmark/problem.npy"),
                       ("baseline_sample_paint_table",old/"analysis/center_circle_review/center_circle_points.csv"),
                       ("fixed_independent_transects",old/"analysis/center_circle_review/independent_transects.csv")):
        with path.open("rb") as stream:
            summ["sha256"][label]=hashlib.file_digest(stream,"sha256").hexdigest()
    for group in ("old_samples","common_paint","heldout"):
        records=[r for r in point_rows if r["group"]==group]
        valid=[r for r in records if r["old_signed_px"] is not None and r["new_signed_px"] is not None]
        summ["groups"][group]=dict(**metrics([(r["old_signed_px"],r["new_signed_px"]) for r in valid]),
                                   input_n=len(records),frames=len({r["frame_id"] for r in records}),
                                   old_nearest_outside=sum(not r["old_nearest_in_image"] for r in valid),
                                   new_nearest_outside=sum(not r["new_nearest_in_image"] for r in valid))
        frame_maes=[(r[group+"_old_mae_px"],r[group+"_new_mae_px"]) for r in reviewed if r[group+"_n"]]
        summ["groups"][group]["frames_improved_by_mae"]=sum(b<a for a,b in frame_maes)
        common_visible=[(r["old_signed_px"],r["new_signed_px"]) for r in valid
                        if r["old_nearest_in_image"] and r["new_nearest_in_image"]]
        summ["groups"][group]["both_nearest_points_in_image"]=metrics(common_visible)
    write_csv(out/"frame_metrics.csv",reviewed)
    write_csv(out/"point_metrics.csv",point_rows)
    write_csv(out/"actual_solver_circle_points.csv",actual_points)
    summ["actual_solver_samples"]={
        side:dict(count=sum(map(len,observed.values())),frames=sum(bool(len(points)) for points in observed.values()))
        for side,observed in actual.items()}
    (out/"comparison_summary.json").write_text(json.dumps(summ,indent=2)+"\n",encoding="utf-8")
    gallery(out,gallery_rows,summ)
    print(json.dumps(summ["groups"],indent=2))


if __name__=="__main__":
    main()
