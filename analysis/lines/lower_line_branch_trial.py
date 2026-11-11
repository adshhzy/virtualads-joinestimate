"""Targeted touchline-only pilot on three raw images, no changes to existing observations or fit."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analysis.lines.lower_line_measurement import LABELS, MANUAL, NativeCrop, local_segments, soccer_lsd, visible_circle_samples
from analysis.lines.straight_projection_errors import ProjectedSegment


def winning_branch(points, prior):
    """Compare linearly drifting offsets from the lens-aware prior, supported across independent x bins."""
    if len(points) < 4:
        return np.empty((0,2))
    signed = np.asarray([prior.nearest(p)["normal_px"] for p in points])
    x = points[:,0]
    best, winning = None, []
    for a,b in combinations(range(len(x)), 2):
        if abs(x[a]-x[b]) < 120:
            continue
        slope = (signed[a]-signed[b])/(x[a]-x[b])
        if abs(slope)>.14:
            continue
        predicted = signed[a]+slope*(x-x[a])
        keep = abs(signed-predicted) <= 4
        if keep.sum()<4 or np.ptp(x[keep])<120:
            continue
        # Rank by horizontal coverage before count so a dense patch does not dominate.
        score=(len(np.unique(np.floor(x[keep]/80))),int(keep.sum()),-np.median(abs(signed[keep]-predicted[keep])))
        if best is None or score>best:
            best, winning = score, keep
    return points[winning]


def render(data, out, results):
    cases=[(39934,60,25,960),(151438,60,765,875),(151645,160,1190,915)]
    w,h=440,116
    canvas=Image.new("RGB",(1358,131+len(cases)*167),"#f6f8f6")
    draw=ImageDraw.Draw(canvas)
    reg=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",19)
    bold=ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc",24)
    draw.text((16,12),"近侧连续边线和外侧平行白色虚线",font=bold,fill="#213b36")
    for x,heading in zip([16,464,912],["原始画面","有白漆支撑的 LSD 候选（橙）","通过同一条线连续性检查（青）"]):
        draw.text((x,60),heading,font=reg,fill="#2c594c")
    for j,(fid,width,x,y) in enumerate(cases):
        d=results[fid][width]
        image=Image.open(data/"warmup_frames"/f"{fid:05}.png").convert("RGB")
        crop=np.array(image.crop((x,y,x+w,y+h)))
        row=98+j*167
        draw.text((16,row),f"{fid:05}   搜索半宽 ±{width//2} px   整帧候选 {len(d['candidate_points'])}   保留 {len(d['branch'])}",font=reg,fill="#263d39")
        for i,(key,color) in enumerate([(None,None),("candidate_points",(245,157,56)),("branch",(42,207,191))]):
            rendered=crop.copy()
            if key:
                for px,py in d[key]:
                    xx,yy=int(round(px-x)),int(round(py-y))
                    if -3<=xx<w+3 and -3<=yy<h+3:
                        cv2.circle(rendered,(xx,yy),4,(24,45,40),3,cv2.LINE_AA)
                        cv2.circle(rendered,(xx,yy),4,color,1,cv2.LINE_AA)
            canvas.paste(Image.fromarray(rendered),(16+i*448,row+32))
    canvas.save(out/"parallel_branch.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("D:/work_data/virtualAds_data"))
    data=p.parse_args().data
    out=data/"joint_refine_result_circle_normal/lower_line_diagnosis/measurement"
    output={}
    for file in sorted((data/"warmup_frames_dir").glob("*.npy")):
        raw=np.load(file,allow_pickle=True).item()
        fid=int(raw["index"])
        if fid not in MANUAL:
            continue
        raw["bboxes"]=np.asarray(raw["bboxes"] if raw["bboxes"] is not None else []).reshape(-1,4)
        rgb=cv2.cvtColor(cv2.imread(str(data/"warmup_frames"/f"{fid:05}.png")),cv2.COLOR_BGR2RGB)
        output[fid]={}
        for width in (60,160):
            detector=NativeCrop(line_extend=width)
            geometry=detector.lines_dict_3d[LABELS[0]]
            segments=local_segments(detector,rgb,raw,LABELS[0],True)
            prior=soccer_lsd.project(np.linspace(*geometry,3001),raw["K"],raw["w2c"],raw["dist_coeffs"])
            points = np.empty((0,2))
            if len(segments):
                points,_=visible_circle_samples(rgb,segments,np.vstack((prior,np.full((1,2),np.nan))),raw["bboxes"],
                                                None,1/18,5,200,width/2)
            branch = winning_branch(points,ProjectedSegment(raw,geometry))
            output[fid][width]=dict(candidate_points=np.round(points,3).tolist(),branch=np.round(branch,3).tolist())
            print(fid,width,len(points),len(branch))
    (out/"branch_trial.json").write_text(json.dumps(output,indent=2))
    render(data,out,output)


if __name__=="__main__":
    main()
