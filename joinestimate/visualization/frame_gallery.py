"""Write a self-contained local index for the per-frame calibration previews."""

import json
import math
from collections.abc import Iterable
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import quote, urlsplit, urlunsplit
from uuid import uuid4

from ..geometry.distortion_curve import validate_distortion_variable


def _relative_image_url(filename):
    path = PurePosixPath(str(filename).replace("\\", "/"))
    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or PureWindowsPath(filename).drive
    ):
        raise ValueError(f"Gallery image must have a relative path: {filename}")
    return "/".join(quote(part, safe="") for part in path.parts)


def _pair_view_url(relative_link):
    link = urlsplit(str(relative_link))
    if link.scheme or link.netloc:
        raise ValueError(f"Pair viewer must be local: {relative_link}")
    return urlunsplit(
        (
            "",
            "",
            _relative_image_url(link.path),
            quote(link.query, safe="=&%"),
            quote(link.fragment, safe="%"),
        )
    )


def _finite(value):
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _camera_parameters(camera):
    result = {
        key: _finite(camera.get(key))
        for key in ("pan_deg", "tilt_deg", "fovy_deg", "focal_px")
    }
    result["distortion_variable"] = validate_distortion_variable(camera.get("distortion_variable", "focal_over_height"))
    for key in ("dist_coeffs", "tripod"):
        values = camera.get(key)
        result[key] = [] if values is None else [_finite(v) for v in values]
    poly = camera.get("distort_poly")
    result["distort_poly"] = []
    if poly is not None and len(poly):
        rows = poly if isinstance(poly[0], Iterable) else [poly]
        result["distort_poly"] = [[_finite(v) for v in row] for row in rows]
    return result


def write_gallery(out_dir: Path, frames: list[dict]):
    """Write the offline index, with optional SIFT overlays, counts and per-frame viewer links."""
    entries = []
    for frame in sorted(frames, key=lambda row: int(row["frame_id"])):
        entry = {
            "frame_id": int(frame["frame_id"]),
            "distorted": _relative_image_url(frame["distorted"]),
            "undistorted": _relative_image_url(frame["undistorted"]),
            "straight": int(frame["straight"]),
            "arc": int(frame["arc"]),
            "markings": {str(name): int(n) for name, n in frame["markings"].items()},
        }
        for key in (
            "distorted_no_sift",
            "undistorted_no_sift",
            "distorted_sift",
            "undistorted_sift",
        ):
            if frame.get(key):
                entry[key] = _relative_image_url(frame[key])
        for key in ("global_count", "sift_unique", "sift_observations"):
            if frame.get(key) is not None:
                entry[key] = int(frame[key])
        if frame.get("pair_view"):
            entry["pair_view"] = _pair_view_url(frame["pair_view"])
        if frame.get("camera_info"):
            entry["camera_info"] = {
                side: _camera_parameters(frame["camera_info"].get(side) or {})
                for side in ("initial", "refined")
            }
        for key in ("before_px", "after_px"):
            entry[key] = _finite(frame[key])
        entries.append(entry)
    # Escape raw-text HTML delimiters even though this script contains data only.
    metadata = json.dumps(
        entries, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )
    metadata = (
        metadata.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    page = _PAGE.replace("__GALLERY_GENERATION__", uuid4().hex[:12])
    straight_review = out_dir.parent / "straight_line_review" / "index.html"
    page = page.replace("__HAS_STRAIGHT_REVIEW__", "true" if straight_review.is_file() else "false")
    (out_dir / "index.html").write_text(
        page.replace("__FRAME_DATA__", metadata), encoding="utf-8"
    )


_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="gallery-generation" content="__GALLERY_GENERATION__">
<title>球场标定逐帧对照</title>
<style>
:root{color-scheme:light;font-family:"Microsoft YaHei",system-ui,sans-serif;color:#172c30;background:#f5f7f6}
*{box-sizing:border-box}body{margin:0}main{max-width:1600px;margin:0 auto;padding:24px clamp(12px,3vw,48px) 40px}
h1{margin:0 0 18px;font-size:clamp(1.4rem,3vw,2rem)}h2{margin:0;font-size:1.04rem}
nav,.modes,.legend,.stats,.markings{display:flex;flex-wrap:wrap;align-items:center;gap:8px}
nav{gap:10px;margin-bottom:14px}
button,select,.modes label{font:inherit;color:inherit;border:1px solid #a9b8b7;background:white;border-radius:5px;padding:7px 12px;min-height:40px}
button,select,.modes label{cursor:pointer}button:disabled{color:#647572;background:#e9eeec;cursor:default}
:focus-visible{outline:3px solid #006eb0;outline-offset:2px}
#position{color:#435b59;font-variant-numeric:tabular-nums}
.modes{margin-left:auto;gap:4px}.modes input{margin:0 6px 0 0;accent-color:#166b5d}.modes label:has(:checked){border-color:#166b5d;background:#e1f3ee}
.legend{list-style:none;padding:0;margin:10px 0;color:#354c4e;gap:8px 18px}.legend li{display:flex;align-items:center;gap:7px}
.symbol{display:inline-block;flex:none;width:11px;height:11px}.straight{border:2px solid #d96b00;border-radius:50%}
.observed{border-radius:50%;background:#ffe239;box-shadow:0 0 0 1px #806c10}.projected{border:2px solid #19a64d;border-radius:50%}
.arc{border:2px solid #008f9f;transform:rotate(45deg)}.pitch{width:20px;height:3px;background:#bd0086}
.sift{position:relative;width:18px;height:18px;border-radius:3px;background:#173249}.sift::before,.sift::after{content:"";position:absolute;background:#46a5ff}
.sift::before{left:2px;top:8px;width:14px;height:3px}.sift::after{left:8px;top:2px;width:3px;height:14px}
.layer{display:inline-flex;align-items:center;gap:8px;min-height:40px;padding:6px 10px;border:2px solid #6695b5;border-radius:6px;background:#fff;color:#133a52;font-weight:650;cursor:pointer}
.layer:has(:checked){background:#e4f2ff;border-color:#377cae}.layer input{accent-color:#0a639c;width:17px;height:17px;margin:0}
.layer strong{font-variant-numeric:tabular-nums}
#pairs{color:#00578b;text-underline-offset:3px}
figure{margin:0}#full{display:block;background:#182326;border:1px solid #34494c;border-radius:6px;overflow:hidden}
#preview{display:block;width:100%;height:auto;color:white}figcaption{margin-top:6px;color:#536866;font-size:.9rem}
.stats{margin:16px 0;gap:6px 22px}.stats p{margin:0}.stats strong{font-variant-numeric:tabular-nums}
.markings{margin:8px 0;padding:0;list-style:none;gap:8px}.markings li{background:white;border:1px solid #d5dfdc;border-radius:4px;padding:4px 9px;font-size:.93rem}.markings small{color:#536866}
.camera-wrap{margin:8px 0 20px;overflow-x:auto}.camera-wrap table{width:100%;table-layout:fixed;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}
.camera-wrap th,.camera-wrap td{padding:6px 10px;text-align:left;border-bottom:1px solid #d6dfdc;overflow-wrap:anywhere}
.camera-wrap thead th{background:#e6eeec}.camera-wrap tbody th{font-weight:500}.camera-wrap thead th:first-child{width:29%}
.camera-wrap td{white-space:pre-wrap}.camera-wrap td:last-child{background:#f0f7f4}
[hidden]{display:none!important}@media(max-width:650px){main{padding-top:16px}.modes{width:100%;margin-left:0}nav{gap:6px}.stats{align-items:flex-start;gap:8px 14px}}
</style></head>
<body><main>
<h1>球场标定逐帧对照</h1>
<p id="empty" hidden>暂无可浏览的帧。</p>
<noscript>请启用 JavaScript 以选择帧和切换视图。</noscript>
<section id="gallery" hidden aria-label="逐帧对照">
<nav aria-label="帧与图像视图">
<button type="button" id="prev">上一帧</button>
<label for="picker">帧号</label><select id="picker" aria-describedby="position"></select>
<button type="button" id="next">下一帧</button>
<span id="position" aria-live="polite"></span>
<div class="modes" role="group" aria-label="图像视图">
<label><input type="radio" name="mode" value="distorted" checked>原始画面</label>
<label><input type="radio" name="mode" value="undistorted">去畸变画面</label>
</div>
<label id="layer-control" class="layer" hidden><input id="with-sift" type="checkbox" autocomplete="off" checked><span class="symbol sift" aria-hidden="true"></span>显示 SIFT 匹配点 <strong id="sift-count-inline"></strong></label>
<a id="straight-review" class="layer" hidden>查看本帧各条直线的像素误差</a>
</nav>
<ul class="legend" aria-label="对照图图例">
<li id="sift-legend" hidden><span class="symbol sift" aria-hidden="true"></span>亮蓝十字 · SIFT 匹配点</li>
<li><span class="symbol straight" aria-hidden="true"></span>橙色圆圈 · 直线采样点</li>
<li><span class="symbol arc" aria-hidden="true"></span>青色菱形 · 中圈及罚球弧采样点</li>
<li><span class="symbol pitch" aria-hidden="true"></span>品红线 · 球场模型投影</li>
<li id="observed-legend" hidden><span class="symbol observed" aria-hidden="true"></span>黄点 · 全局关键点观测</li>
<li id="projected-legend" hidden><span class="symbol projected" aria-hidden="true"></span>绿色圆环 · 全局关键点投影</li>
</ul>
<figure><a id="full" target="_blank" rel="noopener"><img id="preview" alt=""></a>
<figcaption>左侧为初始标定，右侧为优化结果。点击图片可打开全分辨率对照图，左右方向键可切换帧。</figcaption></figure>
<div class="stats">
<p id="global-stat" hidden>全局关键点 <strong id="global-count"></strong></p>
<p>直线采样点 <strong id="straight"></strong></p><p>圆弧采样点 <strong id="arc"></strong></p>
<p>球场已知点平均重投影误差 <strong id="errors"></strong></p>
<p id="unique-stat" title="同一像素与其他多帧匹配时只计一次。" hidden>本帧 SIFT 匹配像素（去重） <strong id="sift-unique"></strong></p>
<p id="observation-stat" title="每个保留帧对中的本帧端点各计一次。" hidden>SIFT 匹配观测（按帧对累计） <strong id="sift-observations"></strong></p>
<a id="pairs" target="_blank" rel="noopener" hidden>查看本帧的逐对匹配 ↗</a>
</div>
<section id="camera-panel" aria-labelledby="camera-title" hidden>
<h2 id="camera-title">相机参数</h2>
<div class="camera-wrap"><table aria-labelledby="camera-title">
<thead><tr><th scope="col">参数</th><th scope="col">初始标定（左图）</th><th scope="col">优化结果（右图）</th></tr></thead>
<tbody id="camera-values"></tbody></table></div></section>
<h2>各标线采样点数</h2><ul class="markings" id="markings"></ul><p id="no-marks" hidden>本帧没有白线采样点。</p>
</section>
<script type="application/json" id="frames">__FRAME_DATA__</script>
<script>
"use strict";
const el = id => document.getElementById(id);
const frames = JSON.parse(el("frames").textContent);
const generation = document.querySelector('meta[name="gallery-generation"]').content;
const names = new Map([
  ["Middle circle","中圈"],["Middle line","中线"],["Side line bottom","下侧边线"],
  ["Circle left","左侧罚球弧"],["Circle right","右侧罚球弧"],
  ["Side line top","上侧边线"],["Side line left","左侧球门线"],["Side line right","右侧球门线"],
  ["Big rect. left main","左侧禁区前沿"],["Big rect. left bottom","左侧禁区下边"],
  ["Big rect. right main","右侧禁区前沿"],["Big rect. right bottom","右侧禁区下边"],
  ["Small rect. left main","左侧球门区前沿"],["Small rect. right main","右侧球门区前沿"]
]);
let index = 0, mode = "distorted";
function showCamera(info) {
  el("camera-panel").hidden = !info;
  const body = el("camera-values");
  body.replaceChildren();
  if (!info) return;
  const {initial: a, refined: b} = info;
  function row(label, left, right, format) {
    const tr = document.createElement("tr"), th = document.createElement("th");
    th.scope = "row";
    th.textContent = label;
    tr.appendChild(th);
    for (const value of [left, right]) {
      const td = document.createElement("td");
      td.textContent = value == null ? "—" : format(value);
      if (value != null) td.title = Array.isArray(value) ? value.join(", ") : String(value);
      tr.appendChild(td);
    }
    body.appendChild(tr);
  }
  const fixed = n => n.toFixed(4);
  const coeff = n => n == null ? "—" : String(Number(n.toPrecision(7)));
  row("水平转角 pan（°）", a.pan_deg, b.pan_deg, fixed);
  row("俯仰角 tilt（°）", a.tilt_deg, b.tilt_deg, fixed);
  row("垂直视场角 fovy（°）", a.fovy_deg, b.fovy_deg, fixed);
  row("焦距（px）", a.focal_px, b.focal_px, n => n.toFixed(2));
  const tripod = ["三脚架 X（m）","三脚架 Y（m）","三脚架 Z（m）","横滚角 roll（°）","轴心偏移（m）"];
  for (let j=0; j<Math.max(a.tripod.length,b.tripod.length); j++) {
    row(tripod[j] || "三脚架参数 " + (j+1), a.tripod[j], b.tripod[j], fixed);
  }
  const distort = ["k1","k2","p1","p2","k3","k4","k5","k6","s1","s2","s3","s4","τx","τy"];
  for (let j=0; j<Math.max(a.dist_coeffs.length,b.dist_coeffs.length); j++) {
    row("本帧畸变系数 " + (distort[j] || (j+1)), a.dist_coeffs[j], b.dist_coeffs[j], coeff);
  }
  row("畸变曲线自变量", a.distortion_variable || "focal_over_height", b.distortion_variable || "focal_over_height",
      v => v === "fovy_rad" ? "fovy（弧度）" : "focal / height");
  for (let j=0; j<Math.max(a.distort_poly.length,b.distort_poly.length); j++) {
    row("k"+(j+1)+" 多项式系数（高次到常数）", a.distort_poly[j], b.distort_poly[j],
        v => v.map(coeff).join(", "));
  }
}
function show(i) {
  index = Math.min(frames.length - 1, Math.max(0, i));
  const f = frames[index], label = String(f.frame_id).padStart(5,"0");
  const title = mode === "distorted" ? "原始画面" : "去畸变画面";
  // Current manifests use canonical paths for combined views. Older ones name the combined copy explicitly.
  const withSift = f[mode + "_no_sift"] ? f[mode] : f[mode + "_sift"];
  const linesOnly = f[mode + "_no_sift"] || f[mode];
  el("layer-control").hidden = !withSift;
  el("sift-count-inline").textContent = f.sift_unique == null ? "" : "（" + f.sift_unique + " 个像素）";
  const combined = Boolean(withSift && el("with-sift").checked);
  el("sift-legend").hidden = !combined;
  el("picker").selectedIndex = index;
  el("prev").disabled = index === 0;
  el("next").disabled = index === frames.length - 1;
  el("position").textContent = (index + 1) + " / " + frames.length;
  el("preview").alt = "帧 " + label + " 的" + title + "标定对照" + (combined ? "，含 SIFT 匹配点" : "");
  el("full").setAttribute("aria-label", "打开全分辨率图像，" + el("preview").alt);
  const imageUrl = (combined ? withSift : linesOnly) + "?g=" + generation;
  el("full").href = imageUrl;
  el("preview").src = imageUrl;
  el("straight").textContent = f.straight;
  el("arc").textContent = f.arc;
  if (__HAS_STRAIGHT_REVIEW__) {
    el("straight-review").hidden = false;
    el("straight-review").href = "../straight_line_review/index.html?frame=" + f.frame_id;
  }
  const hasGlobal = f.global_count !== undefined;
  el("global-stat").hidden = !hasGlobal;
  el("observed-legend").hidden = !hasGlobal;
  el("projected-legend").hidden = !hasGlobal;
  el("global-count").textContent = f.global_count ?? "";
  el("unique-stat").hidden = f.sift_unique === undefined;
  el("sift-unique").textContent = f.sift_unique ?? "";
  el("observation-stat").hidden = f.sift_observations === undefined;
  el("sift-observations").textContent = f.sift_observations ?? "";
  el("pairs").hidden = !f.pair_view;
  if (f.pair_view) el("pairs").href = f.pair_view;
  else el("pairs").removeAttribute("href");
  const px = n => n === null ? "—" : n.toFixed(2) + " px";
  el("errors").textContent = px(f.before_px) + " → " + px(f.after_px);
  showCamera(f.camera_info);
  const list = el("markings");
  list.replaceChildren();
  const counts = Object.entries(f.markings);
  el("no-marks").hidden = counts.length > 0;
  for (const [mark, count] of counts) {
    const li = document.createElement("li");
    li.textContent = (names.get(mark) || mark) + " · " + count;
    if (names.has(mark)) {
      const original = document.createElement("small");
      original.textContent = "  (" + mark + ")";
      li.appendChild(original);
    }
    list.appendChild(li);
  }
}
if (!frames.length) {
  el("empty").hidden = false;
} else {
  el("with-sift").checked = true;
  frames.forEach((f, i) => el("picker").add(new Option(String(f.frame_id).padStart(5,"0"), String(i))));
  el("picker").addEventListener("change", () => show(el("picker").selectedIndex));
  el("prev").addEventListener("click", () => show(index - 1));
  el("next").addEventListener("click", () => show(index + 1));
  el("with-sift").addEventListener("change", () => show(index));
  document.querySelectorAll('input[name="mode"]').forEach(input => input.addEventListener("change", () => {
    mode = input.value;
    show(index);
  }));
  document.addEventListener("keydown", e => {
    if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey || e.target.closest?.("input,select,textarea,[contenteditable]")) return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      show(index + (e.key === "ArrowLeft" ? -1 : 1));
    }
  });
  el("gallery").hidden = false;
  const requested = new URLSearchParams(location.search).get("frame");
  const start = requested && /^[0-9]+$/.test(requested) ? frames.findIndex(f => f.frame_id === Number(requested)) : 0;
  show(Math.max(0, start));
}
window.addEventListener("pageshow", e => { if (e.persisted) location.reload(); });
</script></main></body></html>
"""
