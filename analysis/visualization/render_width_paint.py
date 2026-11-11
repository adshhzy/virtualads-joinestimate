"""Compare both full fits on native RGB crops of all 19 fixed near-touchline paint sites."""
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw

from analysis.geometry.geometry_probe_common import DATA, DEST, load_cache
from analysis.visualization.render_39934_diagnosis import font
from analysis.geometry.score_geometry_probe import read_csv, resize
from analysis.lines.straight_projection_errors import ProjectedSegment


FOCUS = [39934, 13788, 151406, 151438, 151449, 52006, 52038, 52055, 52104]
COLORS = ["#c3692e", "#16806a"]
LABEL = "Side line bottom"


def label(draw, x, y, s, sz=17, fill="#21362f", bold=False):
    draw.text((x, y), s, font=font(sz, bold), fill=fill)


def paint_views():
    roots = [DEST / d / "full" for d in ("control/nominal", "width/w65.5")]
    measurements = []
    for root in roots:
        rows = [r for r in read_csv(root / "paint_errors.csv") if r["label"] == LABEL and int(r["frame"]) in FOCUS
                and ((int(r["frame"]) == 39934 and r["group"] in ("manual","new_station"))
                     or (int(r["frame"]) != 39934 and r["group"] == "strict"))]
        measurements.append({(int(r["frame"]),r["group"],float(r["x"]),float(r["y"])):r for r in rows})
    if measurements[0].keys() != measurements[1].keys() or len(measurements[0]) != 19:
        raise ValueError("Unexpected test pixels.")
    cameras = [{int(f["frame_id"]): f for f in np.load(r/"refined_frames.npy", allow_pickle=True)} for r in roots]
    model = load_cache("full")
    geo = next(f[LABEL]["3d_line"] for f in model["estimate_kwargs"]["paired_lines_lst"] if LABEL in f)
    dest = DEST / "width_comparison_52/focus"
    dest.mkdir(parents=True, exist_ok=True)
    frames = []
    for fid in FOCUS:
        image = cv2.imread(str(DATA / "warmup_frames" / f"{fid:05d}.png"))
        keys = sorted([k for k in measurements[0] if k[0] == fid], key=lambda k: (k[1] == "new_station", k[2]))
        old, new = measurements
        sites = [dict(x=k[2], y=k[3], group=k[1], before_error_px=float(old[k]["error_px"]),
                      after_error_px=float(new[k]["error_px"]), before_dy_px=float(old[k]["dy_px"]),
                      after_dy_px=float(new[k]["dy_px"])) for k in keys]
        primary = [s for s in sites if s["group"] != "new_station"]
        ave = [np.mean([r[side+"_error_px"] for r in primary]) for side in ("before","after")]
        frames.append(dict(frame_id=fid, primary_n=len(primary), before_mean_px=ave[0], after_mean_px=ave[1],
                           sites=sites))
        canvas = Image.new("RGB", (1094, 110 + len(sites)*212 + 36), "#f6f7f3")
        draw = ImageDraw.Draw(canvas)
        label(draw,18,10, f"{fid:05d}　近侧边线",28,bold=True)
        label(draw,18,53, f"{len(primary)} 处漆心平均距离　{ave[0]:.2f} → {ave[1]:.2f} px",18)
        col = (18,379,740)
        for x,t,c in zip(col, ("原图白漆","68 m 投影","65.5 m 投影"),["#21362f",*COLORS]):
            label(draw,x,82,t,18,c,True)
        for j,s in enumerate(sites):
            row_y = 111 + j*212
            x,y = s["x"],s["y"]
            x0 = int(np.clip(round(x) - 80, 0, image.shape[1]-160))
            y0 = int(np.clip(round(y) - 32, 0, image.shape[0]-64))
            xy0 = np.array([x0,y0])
            kind = {"manual":"原有截线", "new_station":"另设测点", "strict":"已复核漆心"}[s["group"]]
            label(draw,18,row_y,f"{kind}　({x:.1f}, {y:.1f})",16)
            patches=[image[y0:y0+64,x0:x0+160].copy()]
            for side,(width,cam,color) in enumerate(zip((68.,65.5),cameras,COLORS)):
                observed = ProjectedSegment(cam[fid], resize(geo,width))
                hit = observed.nearest([x,y])
                np.testing.assert_allclose(hit["dist_px"], s[("before","after")[side]+"_error_px"], atol=1e-7)
                patch = patches[0].copy()
                bgr = tuple(int(color[n:n+2],16) for n in (5,3,1))
                curve = observed.cv_at(np.linspace(0.,1.,3001))
                cv2.polylines(patch,[np.rint(16*(curve-xy0)).astype(np.int32)],False,bgr,1,cv2.LINE_AA,shift=4)
                patches.append(patch)
            for n,p in enumerate(patches):
                tx,ty = col[n], row_y+30
                tile = Image.fromarray(cv2.cvtColor(p,cv2.COLOR_BGR2RGB)).resize((336,134),Image.Resampling.NEAREST)
                canvas.paste(tile,(tx,ty))
                ix,iy = tx+(x-x0+.5)*336/160,ty+(y-y0+.5)*134/64
                draw.line((ix,ty,ix,ty+7),fill="#ffe14c",width=2)
                draw.line((tx,iy,tx+8,iy),fill="#ffe14c",width=2)
                if n:
                    key=("before","after")[n-1]
                    label(draw,tx,ty+137, f'距离 {s[key+"_error_px"]:.2f} px　垂直 {s[key+"_dy_px"]:+.2f}',
                          16,COLORS[n-1])
        label(draw,18,canvas.height-29,"刻度对准同一处白漆。垂直差为投影最近点 y 减漆心 y，正值在白漆下方，负值在上方。",15)
        canvas.save(dest/f"{fid:05d}_paint.png")
    (dest/"focus.json").write_text(json.dumps({"frames":frames},indent=2,allow_nan=False),encoding="utf-8")
    return frames


def signed_chart(frames):
    img = Image.new("RGB", (1000,680), "#f6f7f3")
    d = ImageDraw.Draw(img)
    label(d,18,12,"近侧边线投影向上移动后，哪些帧更贴近白漆？",28,bold=True)
    label(d,18,58,"圆点为 68 m，方块为 65.5 m。横轴是相同漆心处的平均垂直差，单位为原图像素（px）。",17)
    left, right = 160, 942
    def xpos(v):
        return left + (v+17)*(right-left)/41
    for t in (-15,-10,-5,0,5,10,15,20):
        px = xpos(t)
        d.line((px,113,px,605),fill="#456754" if t==0 else "#d7dfd9",width=2 if t==0 else 1)
        d.text((px,110),str(t),anchor="mb",fill="#344a40",font=font(15))
    label(d,18,90,"帧号",16)
    for i,r in enumerate(frames):
        y = 148 + i*53
        a,b=(np.mean([s[k+"_dy_px"] for s in r["sites"] if s["group"]!="new_station"]) for k in ("before","after"))
        a,b=xpos(a),xpos(b)
        label(d,18,y-14,f'{r["frame_id"]:05d}',18,bold=True)
        d.line((b,y,a,y),fill="#75877c",width=3)
        d.ellipse((a-6,y-6,a+6,y+6),fill=COLORS[0])
        d.rectangle((b-5,y-5,b+5,y+5),fill=COLORS[1])
    label(d,18,619,"负值表示投影在白漆上方，正值表示投影在白漆下方。39934 取三条原有截线，其余八帧共 15 处。",17)
    img.save(DEST / "width_comparison_52/focus/signed_offsets.png")


if __name__ == "__main__":
    info = paint_views()
    signed_chart(info)
    print("Native focus crops:", [(r["frame_id"],r["primary_n"]) for r in info])
