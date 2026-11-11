"""Produce the 10-marking pixel error overview and the unchanged ground-objective diagnostic."""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils import batch_point_line_distance_3d, unproject

NAMES = {
    "Middle line": "中线", "Side line bottom": "下侧边线", "Side line left": "左侧底线",
    "Side line right": "右侧底线", "Big rect. left main": "左禁区前沿",
    "Big rect. right main": "右禁区前沿", "Big rect. left bottom": "左禁区下边",
    "Big rect. right bottom": "右禁区下边", "Small rect. left main": "左球门区前沿",
    "Small rect. right main": "右球门区前沿",
}


def ground(old, new, out):
    args = np.load(new/"analysis/solver_benchmark/problem.npy", allow_pickle=True).item()
    kwargs = args["estimate_kwargs"]
    values = {}
    for label, result in (("v2", old), ("normal", new)):
        cameras = {r["frame_id"]: r for r in np.load(result/"refined_frames.npy", allow_pickle=True)}
        by_label, all_points = defaultdict(list), []
        for fid, marks in zip(args["frame_ids"], kwargs["paired_lines_lst"], strict=True):
            cam = cameras[fid]
            for name, mark in marks.items():
                if "circle" in name or mark["2d_pts"] is None:
                    continue
                # Match the actual offline straight loss including original pixel dtype and infinite 3D line.
                xyz, front = unproject(mark["2d_pts"], cam["K"], cam["w2c"], cam["dist_coeffs"], grounding=True)
                assert front.all()
                dist = batch_point_line_distance_3d(*mark["3d_line"], xyz)
                by_label[name].extend(dist)
                all_points.extend(dist)
        values[label] = {}
        for name, points in {**by_label, "all_straights": all_points}.items():
            x = np.asarray(points)
            values[label][name] = dict(n=len(x), rms_m=float(np.sqrt(np.mean(x*x))), mae_m=float(x.mean()),
                                       cost=float(np.sum((8*kwargs["line_points_total_weights"]*x)**2) / 2))
    path = out/"ground_objective.json"
    path.write_text(json.dumps(values, indent=2), encoding="utf-8")
    print("All straight training ground errors, V2 and normal:",
          values["v2"]["all_straights"], values["normal"]["all_straights"])


def chart(out, previous_title="旧版：地面中圈残差", current_title="新版：图像法向中圈残差"):
    with (out/"points.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["label"]].append((float(row["v2_dist_px"]), float(row["normal_dist_px"])))
    grouped = sorted(((k,len(v),*np.mean(v, axis=0)) for k,v in grouped.items()), key=lambda r:-r[3])
    width, rowh, top = 1110, 48, 188
    bottom = top + len(grouped)*rowh
    image = Image.new("RGB", (width, bottom+82), "#f5f7f4")
    d = ImageDraw.Draw(image)
    font_dir = Path("C:/Windows/Fonts")
    def font(n,bold=False):
        return ImageFont.truetype(str(font_dir/("msyhbd.ttc" if bold else "msyh.ttc")), size=n)
    def txt(x,y,s,size=19,color="#1f3534",bold=False):
        d.text((x,y),s,font=font(size,bold),fill=color,anchor="lm")
    txt(35,43,"其他球场标线：哪些投影偏得更远？",31,bold=True)
    txt(35,90,f"同一批 {len(rows)} 个直线采样点 · 到有限标线投影曲线的平均距离 · 原图像素 (px)",18)
    orange, blue = "#bf691e", "#007e80"
    for x,text_,c in [(35,previous_title,orange),(350,current_title,blue)]:
        d.line((x,128,x+29,128),fill=c,width=5)
        txt(x+38,129,text_,18,color=c,bold=True)
    txt(35,171,"球场标线",16); txt(210,171,"点数",16); txt(785,171,"旧 → 新 (px)",16); txt(975,171,"变化 (px)",16)
    ma = max(max(a,b) for _,_,a,b in grouped)
    limit = max(4, 2*math.ceil(ma/2))
    x0,x1 = 275,744
    for i,(name,n,a,b) in enumerate(grouped):
        y = top+i*rowh+rowh/2
        if i%2 == 0:
            d.rectangle((26,y-rowh/2,width-25,y+rowh/2-1), fill="#edf1ed")
        txt(35,y,NAMES.get(name,name),18); txt(210,y,str(n),17)
        for v, dy, c in ((a,-5,orange),(b,5,blue)):
            end = x0+(x1-x0)*v/limit
            d.line((x0,y+dy,end,y+dy),fill=c,width=4)
            d.ellipse((end-3,y+dy-3,end+3,y+dy+3),fill=c)
        txt(785,y,f"{a:.2f} → {b:.2f}",18)
        txt(975,y,f"{b-a:+.2f}",18,color="#995038" if b>a else blue)
    txt(35,bottom+40,"按新版误差从大到小排序。采样点是拟合输入；白漆能否独立定位，请查逐点原图复核。",17)
    image.save(out/"marking_overview.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("D:/work_data/virtualAds_data"))
    parser.add_argument("--ground-only", action="store_true")
    args = parser.parse_args()
    old, new = (args.data/"joint_refine_result_circle_v2", args.data/"joint_refine_result_circle_normal")
    out = new/"straight_line_review"
    out.mkdir(parents=True, exist_ok=True)
    ground(old, new, out)
    if not args.ground_only:
        chart(out)
