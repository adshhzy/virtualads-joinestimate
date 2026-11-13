"""Interactive native-frame gallery of sampling changes and complete fitted camera overlays."""
import json
import os
from pathlib import Path
import sys

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT))

import numpy as np
from analysis.stages.end_to_end_initialization import OUT,SOURCE,DATA,ALL_CASES
from joinestimate.solver.calibration_cache import CACHE_PATH
from joinestimate.visualization.render_joint_frames import solver_matches
from analysis.visualization.render_spatial_fit import render_pair_view
from joinestimate.geometry.pitch_result import ResultPitch,physical_wireframe
from utils import project
from joinestimate.visualization.overlays import camera_readout,camera_text_lines


HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>初值、白线重检与联合估计</title><style>
body{margin:0;background:#eef2ed;color:#1c342c;font:15px/1.5 "Microsoft YaHei UI",sans-serif}main{max-width:1700px;margin:auto;padding:16px}h1{font-size:25px;margin:0 0 12px}nav{display:flex;flex-wrap:wrap;align-items:center;gap:10px;padding:10px 0}select,button{font:inherit;padding:5px 8px}canvas{display:block;width:100%;height:auto;background:#111}a{color:#216855}p{margin:7px 0}#info{font-variant-numeric:tabular-nums}#tip{min-height:24px}
</style><main><h1>不同初值下的白线重检与联合估计</h1>
<nav><label>试验 <select id="case"></select></label><label>帧号 <select id="frame"></select></label><button id="prev">上一帧</button><button id="next">下一帧</button>
<button data-f="39934">39934</button><button data-f="52006">52006</button><button data-f="52038">52038</button><button data-f="52055">52055</button><button data-f="52104">52104</button></nav>
<nav><label><input id="old" type="checkbox" checked>叠加当前方案投影与采样</label><label><input id="sift" type="checkbox" checked>SIFT</label><label><input id="global" type="checkbox" checked>全局点</label><label><input id="marks" type="checkbox" checked>白线采样</label><label><input id="field" type="checkbox" checked>场地投影</label><a id="original">原图</a><a id="pairs">SIFT 帧对</a><a href="../report.md">实验报告</a></nav>
<p>紫线为所选试验的最终投影，灰线为当前方案投影。橙圈为直线采样，青色菱形为中圈采样，灰点为当前方案采样。黄色圆点为全局观测，绿色十字为投影，蓝色十字为实际 SIFT 端点。全部坐标均为带畸变原图像素。</p>
<p id="info"></p><canvas id="view" width="1920" height="1080"></canvas><p id="tip"></p></main>
<script id="data" type="application/json">__DATA__</script><script>
const data=JSON.parse(document.getElementById('data').textContent),el=id=>document.getElementById(id),ctx=el('view').getContext('2d');
let image=new Image(),active=39934,ticket=0;
for(const key of data.cases)el('case').add(new Option(key,key));
for(const id of data.ids)el('frame').add(new Option(String(id).padStart(5,'0'),id));
el('case').value='shared_original';
function dots(points,color,r=3){ctx.strokeStyle=color;ctx.lineWidth=1.8;for(const p of points){ctx.beginPath();ctx.arc(p[0],p[1],r,0,2*Math.PI);ctx.stroke();}}
function crosses(points,color,r=4){ctx.strokeStyle=color;ctx.lineWidth=1.7;for(const p of points){ctx.beginPath();ctx.moveTo(p[0]-r,p[1]);ctx.lineTo(p[0]+r,p[1]);ctx.moveTo(p[0],p[1]-r);ctx.lineTo(p[0],p[1]+r);ctx.stroke();}}
function field(lines,color){ctx.strokeStyle=color;ctx.lineWidth=1.6;ctx.beginPath();for(const l of lines){ctx.moveTo(l[0],l[1]);ctx.lineTo(l[2],l[3]);}ctx.stroke();}
function marks(lines,old){for(const [name,pts] of Object.entries(lines)){if(old){dots(pts,'#d4d6cc',2);continue;}if(!name.includes('circle')){dots(pts,'#ff9941',4);continue;}ctx.strokeStyle='#41f1ee';ctx.lineWidth=2;for(const p of pts){ctx.beginPath();ctx.moveTo(p[0],p[1]-5);ctx.lineTo(p[0]+5,p[1]);ctx.lineTo(p[0],p[1]+5);ctx.lineTo(p[0]-5,p[1]);ctx.closePath();ctx.stroke();}}}
function redraw(){if(!image.complete||!image.naturalWidth)return;const id=Number(el('frame').value),name=el('case').value,f=data.frames[id],r=f.results[name],base=f.results.published;ctx.drawImage(image,0,0);
 if(el('old').checked){if(el('field').checked)field(base.field,'#c4c6b8');if(el('marks').checked)marks(base.marks,true);}
 if(el('field').checked)field(r.field,'#ee5cf1');if(el('sift').checked)crosses(f.sift,'#54acff',4);
 if(el('marks').checked)marks(r.marks,false);if(el('global').checked){dots(f.global,'#ffdf4c',4);crosses(r.projected_global,'#76f986',4);}
 const lines=[name+'  '+String(id).padStart(5,'0')+'  L '+r.length.toFixed(3)+' x W '+r.width.toFixed(3)+' m',...r.camera,'global '+f.global.length+' | SIFT '+f.sift.length+' | line samples '+Object.values(r.marks).reduce((s,v)=>s+v.length,0)];
 ctx.font='16px monospace';const width=Math.min(1900,Math.max(...lines.map(t=>ctx.measureText(t).width))+20),x=1920-width-8;
 ctx.fillStyle='rgba(15,25,27,.78)';ctx.fillRect(x,8,width,lines.length*23+16);ctx.fillStyle='#f4f7ed';lines.forEach((s,i)=>ctx.fillText(s,x+9,31+i*23));
 el('info').textContent='帧 '+id+' · '+name+' · '+Object.entries(r.marks).map(([k,v])=>k+' '+v.length).join(' / ');
 el('original').href=f.image;el('pairs').href='pairs/sift_pairs.html?frame='+id;
}
function show(){const id=Number(el('frame').value);active=id;el('prev').disabled=data.ids.indexOf(id)===0;el('next').disabled=data.ids.indexOf(id)===data.ids.length-1;const token=++ticket;image=new Image();image.onload=()=>{if(token===ticket)redraw();};image.src=data.frames[id].image;}
for(const id of ['case','old','sift','global','marks','field'])el(id).onchange=redraw;
el('frame').onchange=show;el('prev').onclick=()=>{el('frame').value=data.ids[data.ids.indexOf(active)-1];show();};el('next').onclick=()=>{el('frame').value=data.ids[data.ids.indexOf(active)+1];show();};
for(const b of document.querySelectorAll('[data-f]'))b.onclick=()=>{el('frame').value=b.dataset.f;show();};
el('view').onmousemove=e=>{const b=el('view').getBoundingClientRect(),p=[(e.clientX-b.left)*1920/b.width,(e.clientY-b.top)*1080/b.height],r=data.frames[active].results[el('case').value];let nearest=null,best=144;for(const [label,pts] of Object.entries(r.marks))pts.forEach((q,i)=>{const d=(q[0]-p[0])**2+(q[1]-p[1])**2;if(d<best){best=d;nearest=label+' #'+i+' ('+q[0].toFixed(2)+', '+q[1].toFixed(2)+')';}});el('tip').textContent=nearest||'';};
el('frame').value=39934;show();
</script></html>'''


def main():
    out=OUT/'gallery'
    out.mkdir(exist_ok=True)
    common=np.load(SOURCE/CACHE_PATH,allow_pickle=True).item()
    ids=common['frame_ids']
    pairs,endpoints=solver_matches(common,set(ids))
    render_pair_view(out/'pairs',common,pairs,True)
    frames={}
    for i,fid in enumerate(ids):
        points=np.vstack(endpoints[fid]) if endpoints[fid] else np.empty((0,2))
        frames[fid]=dict(image=Path(os.path.relpath(DATA/'warmup_frames'/f'{fid:05d}.png',out)).as_posix(),
                         sift=np.unique(points,axis=0).round(2).tolist(),
                         global_points=np.asarray(common['estimate_kwargs']['gb_matching_dict']['pts2d'][i]).round(2).tolist(),results={})
        frames[fid]['global']=frames[fid].pop('global_points')
    cases=[]
    controls=('control_mount_plus_good_start','control_mount_plus_good_metric')
    for case in ('published',*ALL_CASES,*controls):
        folder=SOURCE if case=='published' else OUT/case
        if not (folder/'model.json').exists():
            continue
        cases.append(case)
        cache=np.load(folder/CACHE_PATH,allow_pickle=True).item()
        model=json.loads((folder/'model.json').read_text(encoding='utf-8'))
        with np.load(folder/'refined_result.npz') as params:
            pitch=ResultPitch.read(model,params)
        field3d=physical_wireframe(pitch)[0]
        cams={int(c['frame_id']):c for c in np.load(folder/'refined_frames.npy',allow_pickle=True)}
        for i,fid in enumerate(ids):
            cam=cams[fid]
            projected=project(field3d.reshape(-1,3),cam['K'],cam['w2c'],cam['dist_coeffs']).reshape(-1,2,2)
            camera3d=field3d.reshape(-1,3)@cam['w2c'][:3,:3].T+cam['w2c'][:3,3]
            visible=(camera3d[:,2]>1.e-5).reshape(-1,2).all(axis=1)&np.isfinite(projected).all(axis=(1,2))
            visible&=((projected>[-300,-300])&(projected<[2220,1380])).all(axis=(1,2))
            gb=common['estimate_kwargs']['gb_matching_dict']
            world=pitch.anchors(gb['pts3d'][i],gb['kpidx'][i])
            xy=project(world,cam['K'],cam['w2c'],cam['dist_coeffs'])
            info=camera_readout(cam['K'],cam['camera_params'],cam['dist_coeffs'],model['tripod_params'],model['distort_params'])
            frames[fid]['results'][case]=dict(length=pitch.length_m,width=pitch.width_m,camera=camera_text_lines(info),
                field=projected[visible].round(1).reshape(-1,4).tolist(),projected_global=xy.round(2).tolist(),
                marks={label:np.asarray(mark['2d_pts']).round(2).tolist()
                       for label,mark in cache['estimate_kwargs']['paired_lines_lst'][i].items()})
    payload=dict(ids=sorted(ids),cases=cases,frames=frames)
    (out/'data.json').write_text(json.dumps(payload,separators=(',',':'),allow_nan=False),encoding='utf-8')
    blob=json.dumps(payload,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    (out/'index.html').write_text(HTML.replace('__DATA__',blob),encoding='utf-8')
    print('Rendered',len(cases),'models x',len(ids),'native frames.',flush=True)


if __name__=='__main__':
    main()
