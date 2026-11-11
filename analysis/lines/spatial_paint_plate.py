"""Native RGB evidence for 39934 and the four other near-touchline frames."""
import argparse

import cv2
import numpy as np
from PIL import Image, ImageDraw
from analysis.geometry.geometry_probe_common import DATA, load_cache
from analysis.geometry.score_geometry_probe import read_csv
from joinestimate.geometry.pitch_result import ResultPitch
from analysis.visualization.render_width_paint import label
from analysis.lines.straight_projection_errors import ProjectedSegment
from analysis.matching.spatial_pair_transfer import DEST
import json


def render(tag, condition):
    colors=("#c46a2e","#147c68","#4d68b0")
    tags=("old_fixed65",tag,"new_joint_high")
    titles=("原图白漆","旧匹配 · 固定 65.5 m","保留旧匹配并补外围点","全部采用新匹配")
    image=Image.new("RGB",(1240,986),"#f5f6f2")
    d=ImageDraw.Draw(image)
    flag="全量相机" if condition=="full" else "39、52 时段近侧边线留出"
    label(d,18,8,"相同原图位置的近侧边线　·　"+flag,26,bold=True)
    label(d,18,51,"刻度对准实测白漆。数字为该漆心到投影线的原图距离，单位为像素。",16)
    x0s=(15,324,633,942)
    for j,t in enumerate(titles): label(d,x0s[j],84,t,18,["#21362f",*colors][j],True)
    cache=load_cache("full")
    geom=next(m["Side line bottom"]["3d_line"] for m in cache["estimate_kwargs"]["paired_lines_lst"] if "Side line bottom" in m)
    cams=[]; pitches=[]
    for t in tags:
        p=DEST/"fits"/t/condition
        cams.append({int(c["frame_id"]):c for c in np.load(p/"refined_frames.npy",allow_pickle=True)})
        pitches.append(ResultPitch.read(json.loads((p/"model.json").read_text())))
    refs=read_csv(DATA/"joint_refine_result_corners_v4/comparison/straight_points.csv")
    for j,fid in enumerate((39934,52006,52038,52055,52104)):
        source="new_station" if fid==39934 else "strict"
        r=min((r for r in refs if r["group"]==source and int(r["frame_id"])==fid and r["label"]=="Side line bottom"),
              key=lambda row:float(row["x"]))
        x,y=float(r["x"]),float(r["y"])
        raw=cv2.imread(str(DATA/"warmup_frames"/f"{fid:05d}.png"))
        cx=int(np.clip(round(x)-75,0,raw.shape[1]-150)); cy=int(np.clip(round(y)-28,0,raw.shape[0]-56))
        pure=raw[cy:cy+56,cx:cx+150].copy()
        top=117+j*174
        label(d,15,top,f"{fid:05d}　({x:.0f}, {y:.1f})",17)
        panels=[(pure,None)]
        for cc,pitch,c in zip(cams,pitches,colors,strict=True):
            seg=ProjectedSegment(cc[fid],pitch.segment(geom))
            hit=seg.nearest((x,y)); piece=pure.copy()
            curves=np.rint(16*(seg.cv_at(np.linspace(0,1,2501))-[cx,cy])).astype(np.int32)
            bgr=tuple(int(c[n:n+2],16) for n in (5,3,1))
            cv2.polylines(piece,[curves],False,bgr,1,cv2.LINE_AA,shift=4)
            panels.append((piece,hit))
        for col,(p,hit) in enumerate(panels):
            tx=x0s[col]; ty=top+26
            patch=Image.fromarray(cv2.cvtColor(p,cv2.COLOR_BGR2RGB)).resize((284,106),Image.Resampling.NEAREST)
            image.paste(patch,(tx,ty))
            px=tx+(x-cx+.5)*284/150; py=ty+(y-cy+.5)*106/56
            d.line((px,ty,px,ty+6),fill="#ffdc48",width=2)
            d.line((tx,py,tx+7,py),fill="#ffdc48",width=2)
            if hit: label(d,tx,ty+109,f'{hit["dist_px"]:.2f} px　垂直 {hit["y"]-y:+.2f}',15,colors[col-1])
    image.save(DEST/f"focus_{condition}.png")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    a=p.parse_args()
    for cond in ("full","held"): render(a.tag,cond)
