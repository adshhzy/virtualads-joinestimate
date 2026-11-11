"""Score two published fits at the same native paint positions and render the corresponding RGB crops."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analysis.circle.compare_circle_objectives import evaluate_frames, paired_stats, load_solution, CACHE
from analysis.circle.holdout_circle_arcs import scored
from analysis.lines.straight_projection_errors import ProjectedSegment, write_csv
from analysis.lines.run_lower_refit import TARGETS, verify


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def distances(rows):
    return paired_stats([r["old_px"] for r in rows], [r["new_px"] for r in rows])


def score_lines(old, new, a, b, out):
    raw = old/"lower_line_diagnosis/raw_transects/transects.csv"
    fit = read_csv(old/"straight_line_review/points.csv")
    sites = [("strict", int(r["frame_id"]), r["label"], float(r["paint_x"]), float(r["paint_y"]))
             for r in fit if r["paint_status"] == "supported"]
    sites += [("manual", int(r["frame"]), r["label"], float(r["x"]), float(r["paint_y"])) for r in read_csv(raw)]
    caches = [np.load(path/CACHE, allow_pickle=True).item() for path in (old, new)]
    ids = caches[0]["frame_ids"]
    marksets = [cache["estimate_kwargs"]["paired_lines_lst"] for cache in caches]
    geometry = {name:m["3d_line"] for marks in marksets[0] for name,m in marks.items() if "circle" not in name}
    rows = []
    for group, fid, label, x, y in sites:
        point = np.array([x,y])
        row = dict(group=group, frame_id=fid, label=label, x=x, y=y)
        i = ids.index(fid)
        for key, camera, marks in zip(("old","new"), (a[fid],b[fid]), marksets, strict=True):
            hit = ProjectedSegment(camera, geometry[label]).nearest(point)
            samples = marks[i].get(label,{}).get("2d_pts")
            row.update({key+"_px":hit["dist_px"], key+"_x":hit["x"], key+"_y":hit["y"],
                        key+"_nearest_fit_sample_px":None if samples is None else
                            float(np.min(np.linalg.norm(samples-point,axis=1)))})
            row[key+"_sample_y_minus_paint_at_x"] = None
            if samples is not None and group == "manual":
                sequence = np.asarray(samples)[np.argsort(np.asarray(samples)[:,0])]
                interval = np.searchsorted(sequence[:,0],x)
                if 0 < interval < len(sequence) and sequence[interval,0]-sequence[interval-1,0] < 300:
                    row[key+"_sample_y_minus_paint_at_x"] = float(np.interp(x,sequence[:,0],sequence[:,1])-y)
        rows.append(row)
    write_csv(out/"fixed_paint.csv",rows)
    summary = {}
    for group in ("strict","manual"):
        all_rows = [r for r in rows if r["group"] == group]
        target = [r for r in all_rows if r["label"] in TARGETS]
        summary[group] = dict(all_straight=distances(all_rows), lower=distances(target),
                              by_marking={k:distances([r for r in target if r["label"]==k]) for k in sorted(TARGETS)},
                              by_frame={fid:distances([r for r in target if r["frame_id"]==fid])
                                        for fid in sorted({r["frame_id"] for r in target})})
    coverage = {}
    for label in sorted(TARGETS):
        coverage[label] = {}
        for key, marks in zip(("old","new"), marksets, strict=True):
            counts = {fid:len(mark[label]["2d_pts"]) for fid,mark in zip(ids,marks,strict=True)
                      if label in mark and mark[label].get("2d_pts") is not None}
            coverage[label][key] = dict(points=sum(counts.values()),frames=len(counts),by_frame=counts)
    summary["coverage"] = coverage
    return rows, geometry, summary


def circle_scores(previous, old, new, out):
    frozen = json.loads((previous/"holdout/arc_manifest.json").read_text(encoding="utf8"))
    rows = scored([r for r in frozen["records"] if r["accepted"]],old,new)
    write_csv(out/"fixed_circle.csv",rows)
    by_arc = defaultdict(list)
    for r in rows:
        by_arc[r["frame_id"],r["key"]].append(r)
    a,b = [],[]
    summary = []
    for (fid,key),group in by_arc.items():
        before,after = (np.mean([r[k+"_abs_px"] for r in group]) for k in ("old","new"))
        span = max(r["offset_px"] for r in group)-min(r["offset_px"] for r in group)
        summary.append(dict(frame=fid,key=key,n=len(group),span_px=span,old_px=before,new_px=after))
        if span > 0:
            a.append(before)
            b.append(after)
    return dict(per_arc=summary,equal_arc_old_px=float(np.mean(a)),equal_arc_new_px=float(np.mean(b)))


def plate(data,out,rows,geometry,cameras):
    focus = [(151645,1289),(39934,804),(151438,1100),(52104,135),(152657,1850)]
    manual = {(r["frame_id"],r["x"]):r for r in rows if r["group"]=="manual"}
    canvas = Image.new("RGB",(1000,92+139*len(focus)),"#f4f6f2")
    draw = ImageDraw.Draw(canvas)
    f = lambda n: ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",n)
    def title(x,y,s,n=17,c="#1a352b"): draw.text((x,y),s,font=f(n),fill=c,anchor="lm")
    title(12,27,"近侧边线和禁区下边的固定漆心",26)
    for j,t in enumerate(("原图白漆","上一版相机","本次相机")):
        title(12+j*330,66,t,19)
    for i,(fid,x) in enumerate(focus):
        row=manual[fid,x]
        raw=cv2.imread(str(data/"warmup_frames"/f"{fid:05d}.png"))
        y=row["y"]
        x0=min(max(int(x)-65,0),raw.shape[1]-130)
        y0=min(max(int(y)-21,0),raw.shape[0]-45)
        top=89+i*139
        line_name = {"Side line bottom":"近侧边线","Big rect. left bottom":"左禁区下边",
                     "Big rect. right bottom":"右禁区下边"}[row["label"]]
        title(12,top+7,f"{fid:05d}   {line_name}   ({x:.0f}, {y:.1f})")
        for j in range(3):
            img=raw[y0:y0+45,x0:x0+130].copy()
            if j:
                curve=ProjectedSegment(cameras[j-1][fid],geometry[row["label"]])
                xy=curve.cv_at(np.linspace(0,1,1001))-[x0,y0]
                cv2.polylines(img,[np.rint(16*xy).astype(np.int32)],False,((37,137,255),(222,235,30))[j-1],
                              1,cv2.LINE_AA,shift=4)
            tile=Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)).resize((304,88),Image.Resampling.NEAREST)
            xx=12+330*j
            canvas.paste(tile,(xx,top+23))
            py=top+23+int((y-y0+.5)*88/45); px=xx+int((x-x0+.5)*304/130)
            draw.line((xx,py,xx+6,py),fill="#f0cd37",width=2)
            draw.line((px,top+23,px,top+28),fill="#f0cd37",width=2)
            if j: title(xx,top+125,f"距漆心 {row[('old_px','new_px')[j-1]]:.2f} px",16)
    canvas.save(out/"focus.png")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("D:/work_data/virtualAds_data"))
    p.add_argument("--new",type=Path)
    args=p.parse_args()
    old=args.data/"joint_refine_result_circle_normal"
    new=args.new or args.data/"joint_refine_result_lower_v3"
    out=new/"comparison"
    out.mkdir(exist_ok=True)
    base,cache=(np.load(root/CACHE,allow_pickle=True).item() for root in (old,new))
    counts=verify(base,cache)
    cameras=[load_solution(root,cache["frame_ids"]) for root in (old,new)]
    frames,pairs,_,common,_=evaluate_frames(cache,*cameras)
    write_csv(out/"frame_metrics.csv",frames)
    write_csv(out/"sift_pair_metrics.csv",pairs)
    for source,root in (("old",old),("new",new)):
        summary=json.loads((root/"summary.json").read_text())
        for name,k in (("anchors","reprojection_error_after_px"),("sift","loc_rotation_only_reproj_error_after_px")):
            np.testing.assert_allclose(common[name][source]["mean"],summary[k],atol=1e-7)
    rows,geometry,lines=score_lines(old,new,*cameras,out)
    circle=circle_scores(old,*cameras,out)
    report=dict(baseline=str(old),candidate=str(new),counts=counts,training_scores=common,
                fixed_straight_paint=lines,frozen_circle=circle,
                evaluation="These full-fit reference scores can overlap the training images and locations. "
                           "The time-blocked scores in validation omit target observations for the evaluated groups.")
    (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    plate(args.data,out,rows,geometry,cameras)
    print("All-frame comparison written to",out)


if __name__=="__main__":
    main()
