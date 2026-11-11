"""Read selected lower field markings on unannotated RGB frames, independently of camera and LSD position."""
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

from analysis.lines.straight_projection_errors import ProjectedSegment


# Integer seeds read on the original, unmarked pictures by following the continuous field markings.
# The y values locate paint to inspect. They do not come from a calibration or an LSD sample.
SITES = {
    (151645, "Side line bottom"): [(1289, 980), (1400, 975), (1450, 974)],
    (39934, "Side line bottom"): [(440, 1016), (804, 1019), (1430, 1030)],
    (151438, "Side line bottom"): [(820, 952), (1100, 927), (1360, 908)],
    (52104, "Big rect. left bottom"): [(75, 624), (135, 628)],
    (152657, "Big rect. right bottom"): [(1850, 682), (1880, 679)],
}


def read_stripe(rgb, x, y):
    values = rgb[:, x-1:x+2].astype(float)
    intensity = gaussian_filter1d(np.median(values.min(axis=2), axis=1), .65)
    peak = y - 6 + np.argmax(intensity[y-6:y+7])
    peak_value = intensity[peak]
    edge_low, edge_high = [], []
    for side in (-1, 1):
        offsets = np.arange(peak+side*6, peak+side*10, side)
        flank = np.median(values[offsets],axis=(0,1))
        if flank[1] <= flank[2] + 4:
            raise ValueError("flank is not grass")
        base = np.median(intensity[offsets])
        if peak_value-base < 12:
            raise ValueError("insufficient bilateral contrast")
        half = (peak_value + base)/2
        i = peak
        while abs(i-peak)<8 and intensity[i]>=half:
            i += side
        if intensity[i] >= half:
            raise ValueError("missing stripe edge")
        edge_low.append(i - side*(half-intensity[i])/(intensity[i-side]-intensity[i]))
        grad = np.diff(intensity)
        ids = np.arange(peak-6, peak) if side==-1 else np.arange(peak, peak+6)
        edge_high.append(ids[np.argmax(-side*grad[ids])] + .5)
    width = abs(edge_low[1]-edge_low[0])
    if not 1.25 < width < 12:
        raise ValueError("unexpected paint width")
    return np.mean(edge_low), np.mean(edge_high), width


def cameras(root):
    return {int(r["frame_id"]):r for r in np.load(root/"refined_frames.npy",allow_pickle=True)}


def review(data):
    previous = data/"joint_refine_result_circle_v2"
    current = data/"joint_refine_result_circle_normal"
    out = current/"lower_line_diagnosis/raw_transects"
    out.mkdir(parents=True, exist_ok=True)
    old, new = cameras(previous), cameras(current)
    prob = np.load(current/"analysis/solver_benchmark/problem.npy",allow_pickle=True).item()
    saved = dict(zip(prob["frame_ids"], prob["estimate_kwargs"]["paired_lines_lst"], strict=True))
    rows = []
    for (fid, label), stations in SITES.items():
        image = cv2.cvtColor(cv2.imread(str(data/"warmup_frames"/f"{fid:05d}.png")),cv2.COLOR_BGR2RGB)
        mark = saved[fid][label]
        input_xy = mark["2d_pts"]
        observed = input_xy[np.argsort(input_xy[:,0])]
        curves = {key: ProjectedSegment(c[fid], mark["3d_line"]) for key,c in (("v2",old),("normal",new))}
        for x,seed in stations:
            reads = np.asarray([read_stripe(image,x+i,seed) for i in (-3,-1,0,1,3)])
            spread = np.ptp(reads[:,0])
            method_delta = abs(np.median(reads[:,0]) - np.median(reads[:,1]))
            if spread > 2 or method_delta > 1:
                raise ValueError(f"Ambiguous {fid}, x={x}: {reads}")
            paint_y = float(np.median(reads[:,0]))
            sample_y = float(np.interp(x, observed[:,0], observed[:,1])) if observed[0,0] <= x <= observed[-1,0] else None
            row = dict(frame=fid,label=label,x=x,visual_y_seed=seed,paint_y=paint_y,width_px=float(np.median(reads[:,2])),
                       five_scan_spread_px=spread,edge_method_difference_px=method_delta,
                       interpolated_sample_y=sample_y,paint_minus_sample_y_px=paint_y-sample_y if sample_y is not None else None,
                       nearest_actual_input_px=np.min(np.linalg.norm(input_xy-[x,paint_y],axis=1)))
            for version, curve in curves.items():
                hit = curve.nearest([x,paint_y])
                row[version+"_x"], row[version+"_y"] = hit["x"], hit["y"]
                row[version+"_distance_px"] = hit["dist_px"]
                row[version+"_projection_minus_paint_y"] = hit["y"]-paint_y
                camera = (old if version == "v2" else new)[fid]
                coeffs = np.pad(camera["dist_coeffs"],(0,5-len(camera["dist_coeffs"])))
                undistorted = cv2.undistortPoints(np.array([[[float(x),paint_y]]]),camera["K"],coeffs).ravel()
                c2w = np.linalg.inv(camera["w2c"])
                ray = c2w[:3,:3] @ np.r_[undistorted,1.]
                alpha = -c2w[2,3]/ray[2]
                assert alpha > 0
                ground = c2w[:3,3]+alpha*ray
                row[version+"_apparent_ground_y_minus_template_m"] = ground[1]-mark["3d_line"][0][1]
            rows.append(row)
    with (out/"transects.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    plot(data, out, rows)
    for row in rows:
        print(row["frame"],row["x"],*[round(row[k],1) if row[k] is not None else None for k in
            ("paint_y","paint_minus_sample_y_px","v2_projection_minus_paint_y","normal_projection_minus_paint_y")])


def plot(data, out, rows):
    select = {(151645,1289):"151645 近侧边线", (39934,804):"39934 近侧边线",
              (52104,135):"52104 左禁区下边", (152657,1850):"152657 右禁区下边"}
    selected = [r for r in rows if (r["frame"],r["x"]) in select]
    font = lambda n: ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",n)
    bg = Image.new("RGB",(949,96+141*len(selected)),"#f4f6f2")
    d = ImageDraw.Draw(bg)
    def write(x,y,t,n=18,c="#223733"): d.text((x,y),t,font=font(n),fill=c,anchor="lm")
    write(14,26,"同一原图截线上的漆心、采样和投影",27)
    write(14,62,"逐行读取漆心。短刻线只在裁片边缘标明读数位置。",17)
    for j,r in enumerate(selected):
        fid,x,y=r["frame"],r["x"],r["paint_y"]
        im=Image.open(data/"warmup_frames"/f"{fid:05d}.png")
        positions=[("实测漆心", y, "#e2c84c"),("旧投影",r["v2_y"],"#c77d25"),
                   ("新投影",r["normal_y"],"#00918b")]
        ys=[v for _,v,_ in positions]
        low=int(np.floor(min(ys)))-9
        high=max(low+29,int(np.ceil(max(ys)))+8)
        l=max(0,min(round(x)-48,im.width-96))
        raw=im.crop((l,low,l+96,high)).resize((272,87),Image.Resampling.NEAREST)
        top=92+141*j
        gap = r["paint_minus_sample_y_px"]
        label = f"  |  采样比漆心{'高' if gap>0 else '低'} {abs(gap):.1f} px" if gap is not None else ""
        write(14,top+8,select[(fid,x)]+"，x="+str(x)+label,17)
        for i,(name,v,color) in enumerate(positions):
            left=14+312*i
            bg.paste(raw,(left,top+28))
            yp=top+28+round((v-low+.5)*87/(high-low))
            d.line((left,yp,left+10,yp),fill=color,width=2)
            d.line((left+262,yp,left+271,yp),fill=color,width=2)
            write(left,top+126,f"{name}  y={v:.1f} px",15)
    bg.save(out/"native_transects.png")


if __name__=="__main__":
    review(Path("D:/work_data/virtualAds_data"))
