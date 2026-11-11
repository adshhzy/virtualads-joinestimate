"""Render raw-paint crops and the fixed-width profile from the completed ablations."""
import csv
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analysis.geometry.geometry_probe_common import DATA, DEST, load_cache
from analysis.geometry.score_geometry_probe import read_csv, resize
from analysis.lines.straight_projection_errors import ProjectedSegment
from analysis.circle.center_circle_metrics import PhysicalCircle


MODELS = [("68 m 基线", "control/nominal", "#d77527"), ("65.5 m 场宽", "width/w65.5", "#16806a"),
          ("68 m 固定机位", "mount/checkpoint", "#854ba1"), ("68 m 增加 k2", "lens/cubic_k2", "#2c70b4")]


def font(size, bold=False):
    return ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc", size)


def text(draw, x, y, s, sz=18, color="#19342c", bold=False):
    draw.text((x,y), s, fill=color, font=font(sz, bold))


def crop_plate(condition):
    cache = load_cache("full")
    geometry = {k: m["3d_line"] for obs in cache["estimate_kwargs"]["paired_lines_lst"] for k, m in obs.items()
                if "circle" not in k}
    entries = []
    for title, tag, color in MODELS:
        folder = DEST / tag / condition
        cam = {int(r["frame_id"]): r for r in np.load(folder/"refined_frames.npy",allow_pickle=True)}
        model = json.loads((folder/"model.json").read_text(encoding="utf-8"))
        entries.append((title, color, model, cam))
    sites = read_csv(DEST/"control/nominal"/condition/"paint_errors.csv")
    arcs = read_csv(DATA/"joint_refine_result_corners_v4/comparison/circle_points.csv")
    def paint(fid, x, group):
        r = next(r for r in sites if r["frame"] == str(fid) and r["group"] == group and abs(float(r["x"])-x)<.1)
        return float(r["x"]), float(r["y"]), r["label"]
    a = next(r for r in arcs if r["frame_id"] == "39934" and float(r["offset_px"]) == 0.)
    targets = [(39934, *paint(39934, 648, "new_station"), "近侧边线，独立漆心"),
               (39934, float(a["x"]), float(a["y"]), "Middle circle", "中圈，独立短弧"),
               (52104, *paint(52104, 135, "manual"), "左禁区下边"),
               (152657, *paint(152657, 1850, "manual"), "右禁区下边")]
    positions = [16, 274, 532, 790, 1048]
    sheet = Image.new("RGB", (1310, 833), "#f4f5f2")
    d = ImageDraw.Draw(sheet)
    suffix = "全部训练观测" if condition == "full" else "留出 39k 帧段近侧边线"
    text(d, 16, 8, f"同一位置的真实白漆与投影　·　{suffix}", 27, bold=True)
    text(d, 16, 53, "每格为同一张原图的局部放大，短刻度对准测量位置。下方数字是该测点到有限投影曲线的原图像素距离。", 16)
    text(d, 16, 88, "原图", 20, bold=True)
    for j,(title,c,_,_) in enumerate(entries):
        text(d, positions[j+1], 88, title, 20, c, True)
    for i,(fid,x,y,mark,desc) in enumerate(targets):
        top = 123 + i*174
        raw = cv2.imread(str(DATA/"warmup_frames"/f"{fid:05d}.png"))
        h,w = raw.shape[:2]
        x0 = int(np.clip(round(x)-80,0,w-160))
        y0 = int(np.clip(round(y)-32,0,h-64))
        text(d,16,top,f"{fid:05d}　{desc}　({x:.0f}, {y:.1f})",17)
        panels=[(raw[y0:y0+64,x0:x0+160].copy(),None)]
        for title, color, m, cameras in entries:
            camera = cameras[fid]
            if mark=="Middle circle":
                curve=PhysicalCircle(camera, np.zeros(3),9.15)
                err=abs(curve.nearest([x,y])[0])
                points=curve.xy(np.linspace(0,2*np.pi,3001))
            else:
                curve=ProjectedSegment(camera, resize(geometry[mark], m["width_m"]))
                err=curve.nearest([x,y])["dist_px"]
                points=curve.cv_at(np.linspace(0,1,3001))
            rgb=tuple(int(color[n:n+2],16) for n in (1,3,5))
            piece=panels[0][0].copy()
            cv2.polylines(piece,[np.rint(16*(points-[x0,y0])).astype(np.int32)],False,rgb[::-1],1,cv2.LINE_AA,shift=4)
            panels.append((piece,err))
        for j,(p,err) in enumerate(panels):
            tx = positions[j]
            ty = top + 30
            tile=Image.fromarray(cv2.cvtColor(p,cv2.COLOR_BGR2RGB)).resize((246,98),Image.Resampling.NEAREST)
            sheet.paste(tile,(tx,ty))
            px,py=tx+(x-x0+.5)*246/160,ty+(y-y0+.5)*98/64
            d.line((px,ty,px,ty+6),fill="#ffdf52",width=2)
            d.line((tx,py,tx+7,py),fill="#ffdf52",width=2)
            if err is not None:
                text(d,tx,ty+102,f"{err:.2f} px",16,entries[j-1][1],True)
    sheet.save(DEST/f"39934_{condition}.png")


def profile():
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.ticker import MaxNLocator
    zh = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
    rows = [r for r in read_csv(DEST/"scores.csv") if r["family"] == "width" and r["condition"] == "held"]
    rows.sort(key=lambda r: float(r["width_m"]))
    x = [float(r["width_m"]) for r in rows]
    fig,(first,second) = plt.subplots(2,1,figsize=(9,6.7),dpi=150,sharex=True)
    fig.subplots_adjust(left=.12,right=.95,top=.88,bottom=.12,hspace=.35)
    fig.suptitle("场宽变化后的 52 帧联合重估",fontproperties=zh,fontsize=19)
    for key, name, color in [("target3_dy","39934 近侧边线，带符号垂直误差","#bd611f"),
                             ("circle_three","三段留出中圈","#836099"),("left_strict","左禁区下边","#16806a"),
                             ("right_strict","右禁区下边","#3273ad"),
                             ("near_strict","其他视角近侧边线","#856a55")]:
        first.plot(x,[float(r[key]) for r in rows],label=name,color=color,marker="o",ms=3)
    first.axhline(0,color="#374743",lw=.8)
    first.set_ylabel("原图误差（px）",fontproperties=zh)
    first.legend(prop=zh,loc="upper left",ncol=2,fontsize=8)
    second.plot(x,[float(r["cost"])/1000 for r in rows],color="#365a54",marker="o",ms=4)
    second.set_ylabel("训练代价（千）",fontproperties=zh)
    second.set_xlabel("模板场宽（m）",fontproperties=zh)
    for ax in (first,second):
        ax.axvline(65.5,color="#859f74",ls="--",lw=1)
        ax.grid(alpha=.17)
        ax.spines[["top","right"]].set_visible(False)
    second.yaxis.set_major_locator(MaxNLocator(4))
    fig.text(.12,.032,"39934 所在帧段的近侧边线未参与拟合。该帧正值表示投影在白漆下方。其他曲线为绝对误差。",fontproperties=zh,fontsize=9)
    fig.savefig(DEST/"width_profile.png")
    plt.close(fig)


if __name__ == "__main__":
    crop_plate("full")
    crop_plate("held")
    profile()
