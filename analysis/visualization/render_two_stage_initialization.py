"""Full native-frame visualization of direct, first-stage and second-stage calibrations."""
import argparse
import json
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

import cv2
import numpy as np
from joinestimate.solver.calibration_cache import CACHE_PATH
from analysis.stages.end_to_end_initialization import ALL_CASES, DATA, SOURCE
from joinestimate.visualization.render_joint_frames import solver_matches
from analysis.visualization.render_spatial_fit import render_pair_view
from analysis.visualization.render_width_pair import readout
from joinestimate.geometry.pitch_result import ResultPitch, physical_wireframe
from utils import project
from joinestimate.visualization.overlays import camera_readout, camera_text_lines, draw_global_keypoints, draw_sift_points

DIRECT = DATA / 'joint_refine_result_end_to_end_initialization'
RESULTS = DATA / 'joint_refine_result_two_stage'
STAGES = ('direct', 'stage1', 'stage2')
CASE_LABELS = {
    'raw_original': '原始逐帧相机起点',
    'shared_original': '共享 PTZ 原始起点',
    'dimensions_low': '长宽 98 × 64 m',
    'dimensions_high': '长宽 112 × 70 m',
    'mount_plus': '机位正向扰动',
    'mount_minus': '机位反向扰动',
    'lens_zero': '畸变曲线归零',
    'ptz_medium': '中等 PTZ 扰动',
    'ptz_large': '较大 PTZ 扰动',
    'combined_a': '综合扰动 A',
    'combined_b': '综合扰动 B',
}


HTML = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>两阶段联合估计与直接方案 · 52 帧</title>
<style>
body{margin:0;background:#eef2ed;color:#1c342c;font:15px/1.5 "Microsoft YaHei UI",sans-serif}
main{max-width:1800px;margin:auto;padding:16px}h1{font-size:25px;margin:0 0 12px}
nav{display:flex;flex-wrap:wrap;align-items:center;gap:10px;padding:8px 0}
select,button{font:inherit;padding:5px 8px}canvas{display:block;width:100%;height:auto;background:#111}
a{color:#216855}p{margin:7px 0}#info,#timing{font-variant-numeric:tabular-nums}#tip{min-height:24px}
</style><main><h1>两阶段联合估计与直接方案</h1>
<nav><label>初值组 <select id="case"></select></label><label>比较阶段 <select id="stage"></select></label>
<label>帧号 <select id="frame"></select></label><button id="prev">上一帧</button><button id="next">下一帧</button>
<button data-f="39934">39934</button><button data-f="52006">52006</button><button data-f="52038">52038</button><button data-f="52055">52055</button><button data-f="52104">52104</button></nav>
<nav><label>画面 <select id="layout"><option value="pair">并排原图对照</option><option value="overlay">单图叠加</option></select></label>
<label><input id="sift" type="checkbox" checked>SIFT</label><label><input id="global" type="checkbox" checked>全局点</label>
<label><input id="marks" type="checkbox" checked>直线和中圈采样</label><label><input id="field" type="checkbox" checked>场地投影</label>
<a id="original">原图</a><a id="pairs">SIFT 帧对</a><a href="../report.md">实验报告</a></nav>
<p>并排图左侧为同一初值组的直接方案，右侧为所选阶段。单图叠加中的灰线与灰点来自直接方案。橙圈为直线采样，青色菱形为中圈采样，黄色圆点为全局观测，绿色圆环为投影。蓝色十字为原有 SIFT，金色十字为补充匹配。全部坐标为带畸变原图像素。</p>
<p id="timing"></p><p id="info"></p><canvas id="view" width="3840" height="1080"></canvas><p id="tip"></p>
<p><a href="focus_mount_plus_52006.png">机位正向扰动 · 52006 原分辨率对照</a> · <a href="focus_mount_plus_39934.png">机位正向扰动 · 39934 原分辨率对照</a></p></main>
<script id="data" type="application/json">__DATA__</script><script>
const data=JSON.parse(document.getElementById('data').textContent);
const el=id=>document.getElementById(id),ctx=el('view').getContext('2d');
const stageLabels={direct:'直接检测后优化',stage1:'第一阶段 · 全局点与 SIFT',stage2:'第二阶段 · 加入新白线'};
let image=new Image(),active=39934,ticket=0;
for(const key of data.cases)el('case').add(new Option(data.caseLabels[key]||key,key));
for(const fid of data.ids)el('frame').add(new Option(String(fid).padStart(5,'0'),fid));
function stages(){const prior=el('stage').value;el('stage').textContent='';const available=data.stages[el('case').value];for(const key of available)el('stage').add(new Option(stageLabels[key],key));el('stage').value=available.includes(prior)?prior:(available.includes('stage2')?'stage2':available[available.length-1]);}
function circles(points,color,radius,fill=false,width=1.8){ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=width;for(const p of points){ctx.beginPath();ctx.arc(p[0],p[1],radius,0,2*Math.PI);if(fill)ctx.fill();else ctx.stroke();}}
function crosses(points,color){for(const [ink,width] of [['#191c1a',9],['#ffffff',7],[color,4]]){ctx.strokeStyle=ink;ctx.lineWidth=width;for(const p of points){ctx.beginPath();ctx.moveTo(p[0]-11,p[1]);ctx.lineTo(p[0]+11,p[1]);ctx.moveTo(p[0],p[1]-11);ctx.lineTo(p[0],p[1]+11);ctx.stroke();}}}
function drawField(lines,color){ctx.strokeStyle=color;ctx.lineWidth=1.7;ctx.beginPath();for(const l of lines){ctx.moveTo(l[0],l[1]);ctx.lineTo(l[2],l[3]);}ctx.stroke();}
function drawMarks(markings,old=false){for(const [label,points] of Object.entries(markings)){if(old){circles(points,'#d0d3c8',2);continue;}if(!label.includes('circle')){circles(points,'#ff9941',4);continue;}ctx.strokeStyle='#41f1ee';ctx.lineWidth=2;for(const p of points){ctx.beginPath();ctx.moveTo(p[0],p[1]-5);ctx.lineTo(p[0]+5,p[1]);ctx.lineTo(p[0],p[1]+5);ctx.lineTo(p[0]-5,p[1]);ctx.closePath();ctx.stroke();}}}
function hud(result,stage,frame){const lines=[stageLabels[stage]+' | '+String(active).padStart(5,'0')+' | L '+result.length.toFixed(3)+' x W '+result.width.toFixed(3)+' m',...result.camera,'global '+frame.global.length+' | SIFT '+(frame.siftLegacy.length+frame.siftExtra.length)+' | straight '+result.straight+' | circle '+result.arc,'global mean '+result.globalMae.toFixed(3)+' px'];ctx.font='16px monospace';const width=Math.min(1900,Math.max(...lines.map(s=>ctx.measureText(s).width))+20),x=1920-width-8;ctx.fillStyle='rgba(15,25,27,.80)';ctx.fillRect(x,8,width,lines.length*23+16);ctx.fillStyle='#f4f7ed';lines.forEach((s,i)=>ctx.fillText(s,x+9,31+i*23));}
function panel(frame,result,stage,ghost){ctx.drawImage(image,0,0,1920,1080);if(ghost){if(el('field').checked)drawField(ghost.field,'#c4c6b8');if(el('marks').checked)drawMarks(ghost.marks,true);}if(el('field').checked)drawField(result.field,'#ee5cf1');hud(result,stage,frame);if(el('sift').checked){crosses(frame.siftLegacy,'#0098ff');crosses(frame.siftExtra,'#ffc41e');}if(el('marks').checked)drawMarks(result.marks);if(el('global').checked){circles(result.projectedGlobal,'#191c1a',6,false,4);circles(result.projectedGlobal,'#00ff00',6,false,2);circles(frame.global,'#191c1a',4,true);circles(frame.global,'#ffff00',3,true);}}
function redraw(){if(!image.complete||!image.naturalWidth)return;const frame=data.frames[active],name=el('case').value,stage=el('stage').value,results=frame.results[name],result=results[stage];if(!result)return;const paired=el('layout').value==='pair';el('view').width=paired?3840:1920;el('view').height=1080;panel(frame,paired?results.direct:result,paired?'direct':stage,paired?null:(stage==='direct'?null:results.direct));if(paired){ctx.save();ctx.translate(1920,0);panel(frame,result,stage,null);ctx.restore();}const timing=data.timings[name]||{};const seconds=value=>Number.isFinite(value)?value.toFixed(1)+' 秒':'待记录';el('timing').textContent='直接方案计算合计 '+seconds(results.direct.computeSeconds)+'、墙钟 '+seconds(results.direct.wallSeconds)+' · 两阶段预估 '+seconds(timing.stage1_solve_seconds)+' + 检测 '+seconds(timing.detection_seconds)+' + 精估 '+seconds(timing.stage2_solve_seconds)+' = 计算合计 '+seconds(timing.compute_total_seconds)+'、墙钟 '+seconds(timing.total_wall_seconds);el('info').textContent=(data.caseLabels[name]||name)+' · '+active+' · '+stageLabels[stage]+' · '+Object.entries(result.marks).map(([label,points])=>label+' '+points.length).join(' / ');el('original').href=frame.image;el('pairs').href='pairs/sift_pairs.html?frame='+active;}
function show(){active=Number(el('frame').value);const position=data.ids.indexOf(active);el('prev').disabled=position===0;el('next').disabled=position===data.ids.length-1;const token=++ticket;image=new Image();image.onload=()=>{if(token===ticket)redraw();};image.src=data.frames[active].image;}
el('case').onchange=()=>{stages();redraw();};for(const id of ['stage','layout','sift','global','marks','field'])el(id).onchange=redraw;el('frame').onchange=show;el('prev').onclick=()=>{el('frame').value=data.ids[data.ids.indexOf(active)-1];show();};el('next').onclick=()=>{el('frame').value=data.ids[data.ids.indexOf(active)+1];show();};for(const button of document.querySelectorAll('[data-f]'))button.onclick=()=>{el('frame').value=button.dataset.f;show();};
el('view').onmousemove=event=>{const box=el('view').getBoundingClientRect(),x=(event.clientX-box.left)*el('view').width/box.width,y=(event.clientY-box.top)*1080/box.height;const stage=el('layout').value==='pair'&&x<1920?'direct':el('stage').value,point=[x%1920,y],result=data.frames[active].results[el('case').value][stage];let text='',best=144;for(const [label,points] of Object.entries(result.marks))points.forEach((p,index)=>{const distance=(p[0]-point[0])**2+(p[1]-point[1])**2;if(distance<best){best=distance;text=stageLabels[stage]+' · '+label+' #'+index+' ('+p[0].toFixed(2)+', '+p[1].toFixed(2)+')';}});el('tip').textContent=text;};
const query=new URLSearchParams(location.search);el('case').value=data.cases.includes(query.get('case'))?query.get('case'):(data.cases.includes('shared_original')?'shared_original':data.cases[0]);stages();if(data.stages[el('case').value].includes(query.get('stage')))el('stage').value=query.get('stage');el('frame').value=data.ids.includes(Number(query.get('frame')))?Number(query.get('frame')):39934;show();
</script></html>'''


def model_folder(results, case, stage):
    return DIRECT / case if stage == 'direct' else results / case / stage


def validate_observations(cache, common):
    if cache['frame_ids'] != common['frame_ids']:
        raise ValueError('Frame IDs or their order changed.')
    for key in ('pts2d', 'kpidx'):
        for actual, expected in zip(cache['estimate_kwargs']['gb_matching_dict'][key],
                                    common['estimate_kwargs']['gb_matching_dict'][key], strict=True):
            np.testing.assert_array_equal(actual, expected)
    graph = cache['estimate_kwargs']['loc_matching_dict']
    if graph.keys() != common['estimate_kwargs']['loc_matching_dict'].keys():
        raise ValueError('SIFT edges changed.')
    for edge, pair in graph.items():
        np.testing.assert_array_equal(pair, common['estimate_kwargs']['loc_matching_dict'][edge])
        np.testing.assert_array_equal(cache['loc_residual_weights'][edge], common['loc_residual_weights'][edge])


def sift_locations(common):
    groups = {fid: {1.: set(), .1: set()} for fid in common['frame_ids']}
    for edge, pair in common['estimate_kwargs']['loc_matching_dict'].items():
        weights = common['loc_residual_weights'][edge]
        for index, points in zip(edge, pair, strict=True):
            fid = common['frame_ids'][index]
            for point, weight in zip(points, weights, strict=True):
                groups[fid][float(weight)].add(tuple(map(float, point)))
    return {fid: (np.asarray(sorted(values[1.])).reshape(-1, 2).round(2).tolist(),
                   np.asarray(sorted(values[.1] - values[1.])).reshape(-1, 2).round(2).tolist())
            for fid, values in groups.items()}


def load_result(folder, common, stage):
    cache = np.load(folder / CACHE_PATH, allow_pickle=True).item()
    validate_observations(cache, common)
    model = json.loads((folder / 'model.json').read_text(encoding='utf-8'))
    with np.load(folder / 'refined_result.npz') as params:
        pitch = ResultPitch.read(model, params)
    field = physical_wireframe(pitch)[0]
    cameras = {int(row['frame_id']): row for row in np.load(folder / 'refined_frames.npy', allow_pickle=True)}
    if set(cameras) != set(common['frame_ids']):
        raise ValueError('The result must contain all 52 cameras.')
    gb = common['estimate_kwargs']['gb_matching_dict']
    frames = {}
    markings = cache['estimate_kwargs'].get('paired_lines_lst') or [{} for _ in common['frame_ids']]
    for index, fid in enumerate(common['frame_ids']):
        camera = cameras[fid]
        camera_xyz = field.reshape(-1, 3) @ camera['w2c'][:3, :3].T + camera['w2c'][:3, 3]
        projected = project(field.reshape(-1, 3), camera['K'], camera['w2c'], camera['dist_coeffs']).reshape(-1, 2, 2)
        visible = (camera_xyz[:, 2] > 1.e-5).reshape(-1, 2).all(axis=1)
        visible &= np.isfinite(projected).all(axis=(1, 2))
        visible &= ((projected > [-300, -300]) & (projected < [2220, 1380])).all(axis=(1, 2))
        world = pitch.anchors(gb['pts3d'][index], gb['kpidx'][index])
        projected_global = project(world, camera['K'], camera['w2c'], camera['dist_coeffs'])
        info = camera_readout(camera['K'], camera['camera_params'], camera['dist_coeffs'],
                              model['tripod_params'], model['distort_params'])
        marks = {} if stage == 'stage1' else {
            label: np.asarray(mark['2d_pts']).round(2).tolist()
            for label, mark in markings[index].items() if mark.get('2d_pts') is not None
        }
        frames[fid] = dict(length=pitch.length_m, width=pitch.width_m, camera=camera_text_lines(info),
                            cameraInfo=info, solveSeconds=model['solve_seconds'],
                            computeSeconds=model['solve_seconds'] + (model.get('detection_seconds') or 0.),
                            wallSeconds=model.get('wall_seconds'),
                            field=projected[visible].round(1).reshape(-1, 4).tolist(),
                            projectedGlobal=projected_global.round(2).tolist(), marks=marks,
                            straight=sum(len(points) for label, points in marks.items() if 'circle' not in label),
                            arc=sum(len(points) for label, points in marks.items() if 'circle' in label),
                            globalMae=float(np.mean(np.linalg.norm(projected_global - gb['pts2d'][index], axis=1))))
    return frames


def native_preview(out, payload, case, fid):
    frame = payload['frames'][fid]
    source = cv2.imread(str((out / frame['image']).resolve()))
    panels = []
    for stage in ('direct', 'stage2'):
        result = frame['results'][case][stage]
        image = source.copy()
        for line in result['field']:
            points = np.asarray(line).reshape(2, 2)
            cv2.polylines(image, [np.rint(points * 16).astype(np.int32)], False, (235, 92, 238),
                          2, cv2.LINE_AA, shift=4)
        counts = dict(global_count=len(frame['global']), straight=result['straight'], arc=result['arc'],
                      sift_unique=len(frame['siftLegacy']) + len(frame['siftExtra']),
                      sift_observations=frame['siftEndpoints'])
        readout(image, f'{fid:05d} | {stage.upper()} | L {result["length"]:.3f} x W {result["width"]:.3f} m',
                result['cameraInfo'], result['globalMae'], counts, 8)
        draw_sift_points(image, frame['siftLegacy'])
        draw_sift_points(image, frame['siftExtra'], color=(30, 196, 255))
        for label, points in result['marks'].items():
            for point in points:
                xy = tuple(np.rint(point).astype(int))
                if 'circle' in label:
                    cv2.drawMarker(image, xy, (238, 241, 65), cv2.MARKER_DIAMOND, 10, 2, cv2.LINE_AA)
                else:
                    cv2.circle(image, xy, 4, (65, 153, 255), 2, cv2.LINE_AA)
        draw_global_keypoints(image, frame['global'], result['projectedGlobal'])
        panels.append(image)
    filename = f'focus_{case}_{fid:05d}.png'
    if not cv2.imwrite(str(out / filename), np.hstack(panels)):
        raise OSError(filename)


def render(results, out, allow_partial=False):
    out.mkdir(parents=True, exist_ok=True)
    common = np.load(SOURCE / CACHE_PATH, allow_pickle=True).item()
    ids = common['frame_ids']
    if len(ids) != 52:
        raise ValueError('Expected 52 frames.')
    pairs, endpoints = solver_matches(common, set(ids))
    render_pair_view(out / 'pairs', common, pairs, True)
    sift = sift_locations(common)
    frames = {}
    for index, fid in enumerate(ids):
        frames[fid] = dict(image=Path(os.path.relpath(DATA / 'warmup_frames' / f'{fid:05d}.png', out)).as_posix(),
                            global_points=np.asarray(common['estimate_kwargs']['gb_matching_dict']['pts2d'][index]).round(2).tolist(),
                            siftLegacy=sift[fid][0], siftExtra=sift[fid][1],
                            siftEndpoints=sum(len(chunk) for chunk in endpoints[fid]), results={})
        frames[fid]['global'] = frames[fid].pop('global_points')
    cases, stages, timings = [], {}, {}
    for case in ALL_CASES:
        available = [stage for stage in STAGES if (model_folder(results, case, stage) / 'model.json').is_file()]
        if not allow_partial and available != list(STAGES):
            raise FileNotFoundError(f'{case} is incomplete: {available}')
        if 'direct' not in available:
            continue
        cases.append(case)
        stages[case] = available
        timing_path = results / case / 'timing.json'
        timings[case] = json.loads(timing_path.read_text(encoding='utf-8')) if timing_path.is_file() else {}
        for fid in ids:
            frames[fid]['results'][case] = {}
        for stage in available:
            values = load_result(model_folder(results, case, stage), common, stage)
            for fid in ids:
                frames[fid]['results'][case][stage] = values[fid]
    payload = dict(ids=sorted(ids), cases=cases, stages=stages, timings=timings, caseLabels=CASE_LABELS, frames=frames)
    blob = json.dumps(payload, separators=(',', ':'), allow_nan=False)
    (out / 'data.json').write_text(blob, encoding='utf-8')
    (out / 'index.html').write_text(HTML.replace('__DATA__', blob.replace('<', r'\u003c')), encoding='utf-8')
    for case, fid in (('mount_plus', 52006), ('mount_plus', 39934), ('shared_original', 52006),
                      ('mount_plus', 8130), ('mount_plus', 8773)):
        if case in stages and 'stage2' in stages[case]:
            native_preview(out, payload, case, fid)
    print('Rendered', sum(map(len, stages.values())), 'models x 52 native frames.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    render(args.results, args.out or args.results / 'gallery', args.allow_partial)
