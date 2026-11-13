"""Build the offline two-frame viewer for the correspondences used in the solve."""

import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import quote, urlsplit


def _image_url(filename):
    text = str(filename).replace("\\", "/")
    path = PurePosixPath(text)
    if (
        not path.name
        or path.is_absolute()
        or PureWindowsPath(text).drive
        or urlsplit(text).scheme
        or urlsplit(text).netloc
    ):
        raise ValueError(f"Expected a relative path to a local image: {filename!r}")
    return "/".join(quote(part, safe="") for part in path.parts)


def _points(values):
    points = []
    for x, y in values:
        x, y = float(x), float(y)
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("Matching endpoints must have finite pixel coordinates")
        points.append([x, y])
    return points


def write_pair_gallery(out_dir, pairs, images, *, hybrid_size=None):
    """Write sift_pairs.html. pts_cur belongs to frame_id_i, pts_nb to frame_id_j.

    Supply solver-retained matches in their original within-edge order. images
    maps frame IDs to gallery-relative paths, including ../ paths to source data.
    Scores are optional. No downloads or network requests are required at runtime.
    For the hybrid comparison, supply its native (width, height) and each
    match's residual multiplier. Unit weights denote retained legacy matches.
    """
    sources = {int(fid): _image_url(filename) for fid, filename in images.items()}
    entries = []
    seen = set()
    for pair in pairs:
        i, j = int(pair["frame_id_i"]), int(pair["frame_id_j"])
        key = tuple(sorted((i, j)))
        if i == j or key in seen or i not in sources or j not in sources:
            raise ValueError(f"Invalid or duplicate matched frame pair: {i}, {j}")
        seen.add(key)
        a, b = _points(pair["pts_cur"]), _points(pair["pts_nb"])
        if not a or len(a) != len(b):
            raise ValueError(f"Mismatched or empty endpoint arrays for {i}, {j}")
        row = dict(i=i, j=j, a=a, b=b)
        if hybrid_size is not None:
            weights = [float(w) for w in pair["residual_weights"]]
            if len(weights) != len(a) or not all(math.isfinite(w) and w > 0 for w in weights):
                raise ValueError(f"Invalid hybrid residual weights for {i}, {j}")
            row["weights"] = weights
        if pair.get("scores") is not None:
            scores = [float(s) for s in pair["scores"]]
            if len(scores) != len(a) or not all(map(math.isfinite, scores)):
                raise ValueError(f"Invalid per-match scores for {i}, {j}")
            row["scores"] = scores
        entries.append(row)
    payload = json.dumps(
        {"images": sources, "pairs": entries, "hybridSize": hybrid_size},
        allow_nan=False,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    payload = (
        payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sift_pairs.html").write_text(
        _PAGE.replace("__PAIR_DATA__", payload), encoding="utf-8"
    )


_PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SIFT 帧间匹配</title>
<style>
:root{color-scheme:light;font-family:"Microsoft YaHei",system-ui,sans-serif;color:#172c30;background:#f5f7f6}
*{box-sizing:border-box}body{margin:0}main{max-width:1800px;margin:auto;padding:20px clamp(12px,3vw,44px) 32px}
header,.controls,.names,.details{display:flex;flex-wrap:wrap;align-items:center;gap:10px 16px}
header{justify-content:space-between;gap:8px}h1{margin:0;font-size:clamp(1.4rem,3vw,2rem)}
a{color:#11645d;text-underline-offset:3px}.controls{margin:16px 0}.controls label{display:inline-flex;align-items:center;gap:6px}
select,input{font:inherit;color:inherit}select{max-width:100%;background:white;border:1px solid #96aca4;border-radius:5px;padding:6px 8px;min-height:36px}
input[type=checkbox]{accent-color:#166b5d}:focus-visible{outline:3px solid #006eb0;outline-offset:2px}figure{margin:0}
.names{display:grid;grid-template-columns:1fr 1fr;gap:4px;margin:0 0 4px;align-items:end}
.names a{font-size:.93rem;font-weight:650}.stage{position:relative;isolation:isolate;display:grid;
grid-template-columns:minmax(0,1fr) minmax(0,1fr);align-items:start;gap:4px;overflow:hidden;background:#25322e}
.stage img{display:block;width:100%;height:auto;min-width:0}.stage canvas{position:absolute;inset:0;width:100%;height:100%;
cursor:crosshair;touch-action:pan-y}.details{margin-top:10px;font-variant-numeric:tabular-nums}.details strong{font-weight:650}
figcaption{color:#40534d;margin:6px 0 0;font-size:.94rem}.error{color:#9a280d}noscript{display:block;padding:10px}
[hidden]{display:none!important}@media(max-width:660px){main{padding:14px 8px}.controls{gap:8px;margin:10px 0}.controls label{font-size:.93rem}.details{gap:5px 12px}}
</style></head><body><main>
<header><h1>SIFT 帧间匹配</h1><a id="back" href="index.html">返回逐帧标定</a></header>
<noscript>请启用 JavaScript 以浏览帧间匹配。</noscript>
<nav class="controls" aria-label="匹配帧选择">
<label>当前帧 <select id="frame"></select></label><label>邻帧 <select id="neighbor"></select></label>
<label>匹配编号 <select id="match"></select></label>
<label><input id="all-lines" type="checkbox">显示全部连线</label>
<label><input id="only-match" type="checkbox">仅显示选中匹配</label>
</nav>
<p id="status" aria-live="polite"></p>
<figure id="figure" hidden>
<div class="names"><a id="left-link" target="_blank" rel="noopener"></a><a id="right-link" target="_blank" rel="noopener"></a></div>
<div id="stage" class="stage"><img id="left" alt=""><img id="right" alt="">
<canvas id="overlay" aria-label="两帧的 SIFT 匹配端点及对应连线"></canvas></div>
<figcaption><span id="legend">蓝色十字标出匹配端点。</span>悬停查看对应点，点击可固定该匹配。坐标以各帧原图左上角为原点，单位为像素。</figcaption>
<div class="details"><strong id="readout">请选择匹配点。</strong><span id="coords"></span></div>
</figure>
<script id="pairs" type="application/json">__PAIR_DATA__</script>
<script>
"use strict";
const el=id=>document.getElementById(id);
const {images,pairs,hybridSize}=JSON.parse(el("pairs").textContent);
if(hybridSize)el("legend").textContent="蓝色十字为原有匹配，金色十字为新增匹配。默认选择当前帧外围新增匹配最多的邻帧。";
const ids=Object.keys(images).map(Number).sort((a,b)=>a-b);
const adjacency=new Map(ids.map(id=>[id,[]]));
for(const p of pairs){adjacency.get(p.i).push(p);adjacency.get(p.j).push(p)}
const params=new URLSearchParams(location.search);
const requested=name=>params.has(name)&&params.get(name).trim()!==""?Number(params.get(name)):null;
const label=id=>String(id).padStart(5,"0");
const addOption=(select,value,text)=>select.add(new Option(text,String(value)));
const canvas=el("overlay"), ctx=canvas.getContext("2d"), stage=el("stage");
let activeFrame=null,neighbor=null,edge=null,selected=null,hover=null;
let display=[],resizeQueued=false,loadVersion=0,ready=false;
function endpoints(p, fid){return fid===p.i?[p.a,p.b]:[p.b,p.a]}
function extraOuter(p,fid){
  if(!hybridSize)return 0;
  const [w,h]=hybridSize;
  return endpoints(p,fid)[0].filter(([x,y],k)=>p.weights[k]!==1 &&
    (x<.2*w||x>.8*w||y<.2*h||y>.8*h)).length;
}
function updateLink(){
  const args=new URLSearchParams();
  if(activeFrame!==null)args.set("frame",String(activeFrame));
  if(neighbor!==null)args.set("neighbor",String(neighbor));
  el("back").href="index.html"+(activeFrame!==null?"?frame="+activeFrame:"");
  // Some browsers restrict history writes on file:// pages. Drawing and
  // navigation do not require them.
  try{history.replaceState(null,"",location.pathname+"?"+args.toString())}catch(_){}
}
function readout(){
  const idx=hover??selected;
  el("readout").textContent=idx===null?"请选择匹配点。":"匹配 #"+idx;
  if(idx===null||!edge){el("coords").textContent="";return}
  const [a,b]=endpoints(edge,activeFrame);
  const xy=p=>"("+p.map(n=>n.toFixed(2)).join(", ")+")";
  const score=edge.scores?" · 得分 "+edge.scores[idx].toFixed(3):"";
  const weight=edge.weights?" · "+(edge.weights[idx]===1?"原有":"新增")+" · 残差倍率 "+edge.weights[idx]:"";
  el("coords").textContent=label(activeFrame)+" "+xy(a[idx])+" → "+label(neighbor)+" "+xy(b[idx])+score+weight;
}
function draw(){
  resizeQueued=false;
  readout();
  if(!edge||!ready||el("figure").hidden){display=[];return}
  const stageBox=stage.getBoundingClientRect();
  if(!stageBox.width||!stageBox.height)return;
  const dpi=window.devicePixelRatio||1;
  const w=Math.round(stageBox.width*dpi),h=Math.round(stageBox.height*dpi);
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
  ctx.setTransform(canvas.width/stageBox.width,0,0,canvas.height/stageBox.height,0,0);
  ctx.clearRect(0,0,stageBox.width,stageBox.height);
  const imgs=[el("left"),el("right")], [a,b]=endpoints(edge,activeFrame);
  // OpenCV's integer pixel coordinates denote pixel centers.
  const maps=imgs.map(img=>{
    const box=img.getBoundingClientRect(),sx=box.width/img.naturalWidth,sy=box.height/img.naturalHeight;
    return ([x,y])=>[box.left-stageBox.left+(x+.5)*sx,box.top-stageBox.top+(y+.5)*sy];
  });
  display=a.map((p,index)=>[maps[0](p),maps[1](b[index])]);
  const only=el("only-match").checked&&selected!==null;
  function line(p,q,color,width){
    ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=width;
    ctx.moveTo(...p);ctx.lineTo(...q);ctx.stroke();
  }
  function plus([x,y],size,color,width){
    ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=width;
    ctx.moveTo(x-size,y);ctx.lineTo(x+size,y);ctx.moveTo(x,y-size);ctx.lineTo(x,y+size);ctx.stroke();
  }
  if(el("all-lines").checked&&!only){
    for(const [p,q] of display)line(p,q,"rgba(107,217,255,.32)",1);
  }
  display.forEach(([p,q],i)=>{
    if(only&&i!==selected)return;
    const color=edge.weights&&edge.weights[i]!==1?"#ffc51e":"#38bfff";
    for(const v of [p,q]){plus(v,3.4,"#0a2130",3);plus(v,3.4,color,1.6)}
  });
  const idx=hover??selected;
  if(idx!==null){
    const [p,q]=display[idx];
    line(p,q,"#172126",3.3);line(p,q,"#ffe12b",1.75);
    for(const [x,y] of [p,q]){
      for(const [color,width] of [["#172126",4.5],["#ffe12b",2]]){
        ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=width;ctx.arc(x,y,6,0,2*Math.PI);ctx.stroke();
      }
    }
  }
}
function schedule(){
  if(!resizeQueued){resizeQueued=true;requestAnimationFrame(draw)}
}
function pick(e){
  const box=stage.getBoundingClientRect(),x=e.clientX-box.left,y=e.clientY-box.top;
  const only=el("only-match").checked&&selected!==null;
  let nearest=null,best=e.pointerType==="touch"?18*18:11*11;
  display.forEach((points,i)=>{
    if(only&&i!==selected)return;
    for(const [px,py] of points){
      const d=(x-px)**2+(y-py)**2;
      if(d<best){best=d;nearest=i}
    }
  });
  return nearest;
}
function selectMatch(idx){
  selected=idx;hover=null;el("match").value=idx===null?"":String(idx);
  el("only-match").disabled=idx===null;
  if(idx===null)el("only-match").checked=false;
  schedule();
}
function refreshPair(){
  loadVersion++; const version=loadVersion; ready=false;display=[];hover=null;selected=null;
  const available=adjacency.get(activeFrame)||[];
  neighbor=el("neighbor").value===""?null:Number(el("neighbor").value);
  edge=available.find(p=>p.i===neighbor||p.j===neighbor)||null;
  el("match").replaceChildren();addOption(el("match"),"","未选中");
  el("match").disabled=!edge;el("only-match").checked=false;el("only-match").disabled=true;
  el("all-lines").disabled=!edge;
  el("figure").hidden=!edge;updateLink();
  if(!edge){el("status").textContent="当前帧没有参与联合估计的邻帧匹配。";return}
  for(let i=0;i<edge.a.length;i++)addOption(el("match"),i,"#"+i);
  el("status").classList.remove("error");el("status").textContent="正在读取两帧原图…";
  const rows=[["left",activeFrame],["right",neighbor]];
  const loading=rows.map(([side,id])=>{
    const link=el(side+"-link"),img=el(side);
    link.href=images[id];link.textContent=(side==="left"?"当前帧 ":"邻帧 ")+label(id)+" · 原图";
    img.alt="帧 "+label(id);img.src=images[id];
    return img.decode();
  });
  // Clear previous pair's overlay while the new assets decode.
  ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,canvas.width,canvas.height);readout();
  Promise.all(loading).then(()=>{
    if(version!==loadVersion)return;
    ready=true;el("status").textContent="这对帧共 "+edge.a.length+" 条匹配。"+(hybridSize?
      "当前帧中央 60% × 60% 以外有 "+extraOuter(edge,activeFrame)+" 个新增匹配端点。":"");schedule();
  }).catch(()=>{
    if(version!==loadVersion)return;
    el("status").classList.add("error");el("status").textContent="原图读取失败，请检查两张原图链接。";
  });
}
function refreshFrame(preferred){
  activeFrame=Number(el("frame").value);
  const options=(adjacency.get(activeFrame)||[]).map(p=>({id:p.i===activeFrame?p.j:p.i,n:p.a.length,
    outer:extraOuter(p,activeFrame)})).sort((a,b)=>a.id-b.id);
  el("neighbor").replaceChildren();
  for(const opt of options)addOption(el("neighbor"),opt.id,label(opt.id)+" · "+opt.n+" 条"+(hybridSize?" · 外围新增 "+opt.outer:""));
  if(options.some(o=>o.id===preferred))el("neighbor").value=String(preferred);
  else if(hybridSize && options.length){
    const representative=options.reduce((a,b)=>b.outer>a.outer?b:a);
    el("neighbor").value=String(representative.id);
  }
  el("neighbor").disabled=!options.length;refreshPair();
}
el("frame").addEventListener("change",()=>refreshFrame(null));
el("neighbor").addEventListener("change",refreshPair);
el("match").addEventListener("change",()=>selectMatch(el("match").value===""?null:Number(el("match").value)));
for(const id of ["only-match","all-lines"])el(id).addEventListener("change",schedule);
canvas.addEventListener("pointermove",e=>{if(e.pointerType!=="touch"){hover=pick(e);schedule()}});
canvas.addEventListener("pointerleave",()=>{hover=null;schedule()});
canvas.addEventListener("click",e=>{const idx=pick(e);if(idx!==null)selectMatch(idx)});
if(window.ResizeObserver)new ResizeObserver(schedule).observe(stage);
window.addEventListener("resize",schedule);
if(ids.length){
  for(const id of ids)addOption(el("frame"),id,label(id));
  const first=requested("frame");
  el("frame").value=String(ids.includes(first)?first:ids.find(i=>adjacency.get(i).length)||ids[0]);
  refreshFrame(requested("neighbor"));
}else{
  el("status").textContent="没有可显示的原图。";
  for(const id of ["frame","neighbor","match","only-match","all-lines"])el(id).disabled=true;
}
</script></main></body></html>"""
