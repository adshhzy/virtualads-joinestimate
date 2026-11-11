"""Save the full refined viz panel with native-pixel straight-error arrows, one JPEG per frame."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analysis.visualization.straight_line_overview import NAMES


def line_color(error):
    # Return BGR; the underlying observations keep the original orange hollow round markers.
    return (175, 200, 25) if error < 5 else ((0, 192, 255) if error < 15 else (43, 55, 250))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result", type=Path, default=Path("D:/work_data/virtualAds_data/joint_refine_result_circle_normal"))
    result = p.parse_args().result
    viz = result/"visualization_52"
    audit = result/"straight_line_review"
    out = audit/"full_frames"
    out.mkdir(exist_ok=True)
    with (audit/"points.csv").open(encoding="utf-8-sig") as f:
        data = defaultdict(list)
        for row in csv.DictReader(f):
            data[int(row["frame_id"])].append(row)
    frames = json.loads((viz/"frames.json").read_text(encoding="utf-8"))["frames"]
    font_dir = Path("C:/Windows/Fonts")
    heading = ImageFont.truetype(str(font_dir/"msyhbd.ttc"), 27)
    body = ImageFont.truetype(str(font_dir/"msyh.ttc"), 23)
    osd = ImageFont.truetype(str(font_dir/"msyhbd.ttc"), 20)
    for frame in frames:
        fid = frame["frame_id"]
        pair = cv2.imread(str(viz/frame["distorted"]))
        if pair is None or pair.shape[:2] != (1080, 3840):
            raise ValueError(f"Missing full resolution camera/SIFT render for {fid}")
        # Right panel is exactly the final fit. Pixel coordinates coincide with the sensor image.
        full = pair[:,1920:].copy()
        rows = data[fid]
        assert len(rows) == frame["straight"]
        for row in rows:
            u = np.array([float(row["x"]), float(row["y"])])
            v = np.array([float(row["normal_x"]), float(row["normal_y"])])
            error = float(row["normal_dist_px"])
            aa, bb = tuple(np.rint(u*16).astype(int)), tuple(np.rint(v*16).astype(int))
            color = line_color(error)
            # The line shows the measurement at true scale. Do not draw oversized arrowheads on small distances.
            cv2.line(full, aa, bb, (18,22,23), 5, cv2.LINE_AA, shift=4)
            cv2.line(full, aa, bb, color, 2, cv2.LINE_AA, shift=4)
            if 0<=v[0]<1920 and 0<=v[1]<1080:
                left = tuple(np.rint((v-2.5)*16).astype(int))
                right = tuple(np.rint((v+2.5)*16).astype(int))
                cv2.rectangle(full, left, right, (20,20,20), 3, cv2.LINE_AA, shift=4)
                cv2.rectangle(full, left, right, color, 1, cv2.LINE_AA, shift=4)
        canvas = Image.new("RGB", (1920,1232), "#182b2d")
        canvas.paste(Image.fromarray(cv2.cvtColor(full, cv2.COLOR_BGR2RGB)), (0,0))
        draw = ImageDraw.Draw(canvas)
        draw.text((20,1092), f"{fid:05d}  |  完整标定 · 直线误差", font=heading, fill="white")
        draw.text((505,1098), "橙圈为采样点，方框为投影最近点；连接线为原图实际像素距离", font=body, fill="#e3ebdf")
        for x, c, t in ((1440,"#32d1c0","<5 px"),(1570,"#ffc000","5–15 px"),(1735,"#fc4e4a","≥15 px")):
            draw.line((x,1114,x+27,1114), fill=c, width=5)
            draw.text((x+33,1097), t, font=osd, fill=c)
        by_mark = defaultdict(list)
        for row in rows:
            by_mark[row["label"]].append(float(row["normal_dist_px"]))
        pieces = [f"{NAMES.get(name,name)} {np.mean(vals):.1f} px（{len(vals)} 点）"
                  for name,vals in sorted(by_mark.items(), key=lambda pair:-np.mean(pair[1]))]
        draw.text((20,1140), "本帧均值   " + ("    ".join(pieces[:4]) if pieces else "没有参与拟合的直线点"),
                  font=body, fill="#ffffff")
        draw.text((20,1182), ("    ".join(pieces[4:]) + "    " if len(pieces)>4 else "") +
                  "这里量的是采样点；白漆是否可辨、旧版对照及逐点放大见交互图库。",
                  font=body, fill="#b9cfce")
        canvas.save(out/f"{fid:05d}.jpg",quality=94,subsampling=0)
    print(f"{len(frames)} full visualizations; {sum(map(len, data.values()))} true-scale vectors -> {out}")


if __name__ == "__main__":
    main()
