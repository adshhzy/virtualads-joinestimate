"""Attach all fitted straight-line pixel errors to the two-panel width comparison."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from analysis.geometry.geometry_probe_common import BASE, DATA, DEST, load_cache
from analysis.geometry.score_geometry_probe import read_csv, resize
from analysis.visualization.straight_line_gallery import measured_points, url, visible_line
from analysis.visualization.straight_line_overview import chart
from analysis.lines.straight_projection_errors import ProjectedSegment


GALLERY = DEST / "width_comparison_52"
OUT = GALLERY / "straight_review"
VIEWS = (("v2", 68., DEST/"control/nominal/full"), ("normal", 65.5, DEST/"width/w65.5/full"))


def cameras():
    return {key: {int(c["frame_id"]):c for c in np.load(root/"refined_frames.npy",allow_pickle=True)}
            for key, _, root in VIEWS}


def measure():
    cache = load_cache("full")
    fitted = dict(zip(cache["frame_ids"], cache["estimate_kwargs"]["paired_lines_lst"], strict=True))
    models = cameras()
    rows = read_csv(BASE/"straight_line_review/points.csv")
    curves = {}
    for row in rows:
        fid, name = int(row["frame_id"]), row["label"]
        if "circle" in name:
            raise ValueError("Unexpected circular feature in straight-line audit.")
        mark = fitted[fid][name]
        sample = mark["2d_pts"][int(row["sample_index"])]
        np.testing.assert_allclose([float(row["x"]),float(row["y"])], sample, atol=1e-7, rtol=0)
        center = ([float(row["paint_x"]),float(row["paint_y"])] if row["paint_status"] == "supported" else None)
        for prefix, point in (("",sample), ("paint_",center)):
            if point is None:
                continue
            historic = [float(row[prefix+"normal_"+k]) for k in ("x","y","dist_px")]
            for key, width, _ in VIEWS:
                idx = (fid, name, key)
                if idx not in curves:
                    curves[idx] = ProjectedSegment(models[key][fid], resize(mark["3d_line"],width))
                hit = curves[idx].nearest(point)
                if key == "v2":
                    np.testing.assert_allclose([hit[k] for k in ("x","y","dist_px")],historic,atol=1e-6,rtol=0)
                for k,v in hit.items():
                    row[prefix+key+"_"+k] = v
    if len(rows) != 711:
        raise ValueError("Missing fitted straight samples.")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"points.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        writer=csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    chart(OUT, "68 m 场宽", "65.5 m 场宽")
    print("Compared", len(rows), "samples;", Counter(r["paint_status"] for r in rows), flush=True)


def build():
    manifest = json.loads((GALLERY/"frames.json").read_text(encoding="utf-8"))
    cache = load_cache("full")
    fitted = dict(zip(cache["frame_ids"],cache["estimate_kwargs"]["paired_lines_lst"],strict=True))
    points = measured_points(OUT/"points.csv")
    models = cameras()
    target_sift = BASE / "visualization_52/sift_pairs.html"
    sift_href = url(target_sift, OUT)
    frames = []
    for panel in manifest["frames"]:
        fid = int(panel["frame_id"])
        w,h = 1920,1080
        joined = url(GALLERY/panel["distorted"],OUT)
        no_sift = url(GALLERY/panel["distorted_no_sift"],OUT)
        info = dict(id=fid, w=w, h=h, raw=url(DATA/"warmup_frames"/f"{fid:05d}.png",OUT), paths={},
                    points=points.get(fid,[]), full_image_url=joined, sift_pairs_url=f"{sift_href}?frame={fid}")
        for k,width,_ in VIEWS:
            info[k] = dict(full=joined, full_no_sift=no_sift, source_x=0 if k=="v2" else w,
                           standard=f"../index.html#frame={fid}", global_n=panel["global_count"],
                           sift_n=panel["sift_unique"], arc_n=panel["arc"])
            for name, data in fitted[fid].items():
                if "circle" not in name and len(data["2d_pts"]):
                    info["paths"].setdefault(name,{})[k]=visible_line(resize(data["3d_line"],width), models[k][fid], (w,h))
        if len(info["points"]) != panel["straight"]:
            raise ValueError(f"Wrong number of fitted straight samples in {fid}")
        frames.append(info)
    template = (Path(__file__).resolve().parents[1] / "visualization/straight_line_gallery.html").read_text(encoding="utf-8")
    # Retain the original native-pixel viewer, with names and navigation for this pair.
    for before, after in [
        ("旧版 · 地面中圈残差", "68 m"), ("新版 · 像素法向中圈残差", "65.5 m"),
        ("新版 · 像素法向", "65.5 m"), ('<option value="dual">旧版 / 新版并排', '<option value="dual" selected>68 m / 65.5 m 并排'),
        ("旧版橙色虚线 · 新版青色实线", "68 m 橙色虚线 · 65.5 m 青色实线"),
        ("旧版 · 原图叠加", "68 m · 原图叠加"), ("新版 · 原图叠加", "65.5 m · 原图叠加"),
        ('<a href="paint/examples.png">原图漆心复核</a>', '<a href="../focus/39934_paint.png">39934 原图漆心</a>'),
        ('<a href="paint/focus_frames.png">三个重点帧的实际漆带</a> · <a href="paint/ambiguous.png">无法确认漆心的原图位置</a>',
         '两种场宽使用同一批原图观测，边线世界坐标及相机分别取自对应的全量解。'),
        ('<a id="normalStandard">新版完整图库</a><a id="v2Standard">旧版完整图库</a>',
         '<a id="normalStandard">完整参数与 SIFT 对照</a><a id="v2Standard" hidden>完整图库</a>'),
        ("||151438,requested", "||39934,requested"),
    ]:
        if before not in template:
            raise ValueError(f"Gallery template changed: {before}")
        template = template.replace(before, after)
    blob = json.dumps(frames, ensure_ascii=False, separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    (OUT/"index.html").write_text(template.replace("__GALLERY_FRAMES__",blob),encoding="utf-8")
    print(len(frames),"frames,",sum(len(r["points"]) for r in frames),"clickable samples",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("measure","build"))
    if parser.parse_args().stage == "measure":
        measure()
    else:
        build()
