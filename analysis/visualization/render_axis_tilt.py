"""Full native-image comparisons for the shared pan-axis inclination experiment."""
import argparse
import json
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from joinestimate.solver.calibration_cache import CACHE_PATH
from analysis.stages.end_to_end_initialization import DATA, SOURCE
from joinestimate.visualization.render_joint_frames import solver_matches
from analysis.visualization.render_spatial_fit import render_pair_view
from analysis.visualization.render_third_stage_initialization import HTML as PREVIOUS_HTML
from analysis.visualization.render_two_stage_initialization import load_result as load_original, sift_locations
from analysis.visualization.render_width_pair import readout
from joinestimate.geometry.pitch_result import ResultPitch
from utils import get_tripod_camera_w2c, project
from joinestimate.visualization.overlays import draw_global_keypoints, draw_sift_points

SECOND = DATA / 'joint_refine_result_two_stage'
RESULTS = DATA / 'joint_refine_result_axis_tilt'
CASES = ('raw_original', 'mount_plus')
STAGES = ('stage2', 'axis_tilt')
CASE_LABELS = {'raw_original': '正常初值组', 'mount_plus': '机位正向扰动组'}
FOCUS = (39934, 52006, 52038, 52055, 52104, 8442, 8773, 151438, 8130)

HTML = PREVIOUS_HTML.replace('stage3', 'axis_tilt').replace('第二阶段与第三阶段联合估计', '二阶段与云台轴倾斜对照')
HTML = HTML.replace('第三阶段 · 重检与联合优化', '云台轴倾斜 · 同观测联合优化')
HTML = HTML.replace('第三阶段', '轴倾斜模型')
old = "const seconds=value=>Number.isFinite(value)?value.toFixed(1)+' 秒':'待记录';el('timing').textContent='第二阶段累计计算 '+seconds(timing.stage2_cumulative_compute_seconds)+'、墙钟 '+seconds(timing.stage2_cumulative_wall_seconds)+'。轴倾斜模型重检 '+seconds(timing.detection_seconds)+' + 优化 '+seconds(timing.axis_tilt_solve_seconds)+' = 新增计算 '+seconds(timing.added_compute_seconds)+'、新增墙钟 '+seconds(timing.added_wall_seconds)+'。累计计算 '+seconds(timing.cumulative_compute_seconds)+'、墙钟 '+seconds(timing.cumulative_wall_seconds);"
new = "const seconds=value=>Number.isFinite(value)?value.toFixed(1)+' 秒':'待记录';el('timing').textContent='冻结二阶段观测和权重，未重新检测。二阶段原求解 '+seconds(results.stage2.solveSeconds)+'；168 参数轴倾斜对照求解 '+seconds(results.axis_tilt?.solveSeconds)+'。';"
if old not in HTML:
    raise ValueError('Gallery timing template changed.')
HTML = HTML.replace(old, new)
HTML = HTML.replace('<a href="../report.md">实验报告</a>', '<a href="../index.html">实验报告</a><label><input id="hud" type="checkbox" checked>相机信息</label>')
HTML = HTML.replace("if(el('field').checked)drawField(result.field,'#ee5cf1');hud(result,stage,frame);", "if(el('field').checked)drawField(result.field,'#ee5cf1');")
HTML = HTML.replace("circles(frame.global,'#ffff00',3,true);}}", "circles(frame.global,'#ffff00',3,true);}if(el('hud').checked)hud(result,stage,frame);}")
HTML = HTML.replace("['stage','layout','sift','global','marks','field']", "['stage','layout','sift','global','marks','field','hud']")
HTML = HTML.replace('<button data-f="39934">39934</button>', '<button data-f="8442">08442</button><button data-f="8773">08773</button><button data-f="151438">151438</button><button data-f="39934">39934</button>')
HTML = HTML.replace('全部坐标为带畸变原图像素。', '全部坐标为带畸变原图像素。云台 pan/tilt 与实际世界姿态分开打印；可关闭相机信息查看其下的点。')
start = HTML.index('<p><a href="focus_raw_original_52006.png">')
end = HTML.index('</p>', start) + 4
links = []
for case in CASES:
    for fid in (8442, 52104, 8773, 151438):
        links.append(f'<a href="detail_{case}_{fid:05d}.png">{CASE_LABELS[case]} · {fid:05d} 局部</a>')
HTML = HTML[:start] + '<p>' + ' · '.join(links) + '</p>' + HTML[end:]


def model_folder(results, case, stage):
    return SECOND / case / 'stage2' if stage == 'stage2' else results / case / 'axis_tilt'


def world_angles(camera):
    if 'world_camera_angles_deg' in camera:
        return np.asarray(camera['world_camera_angles_deg'], dtype=float)
    c2w = np.asarray(camera['w2c'])[:3, :3].T
    look = c2w[:, 2]
    tilt = np.arccos(np.clip(look[2], -1, 1))
    pan = (np.arctan2(look[0], look[1]) - np.pi + np.pi) % (2*np.pi) - np.pi
    canonical = get_tripod_camera_w2c(tilt, pan, np.zeros(3), 0.)[:3, :3].T
    local = canonical.T @ c2w
    roll = np.arctan2(local[0, 1], local[0, 0])
    return np.rad2deg([pan, tilt, roll])


def load_result(folder, common, stage):
    values = load_original(folder, common, stage)
    model = json.loads((folder / 'model.json').read_text(encoding='utf-8'))
    axis = np.asarray(model.get('pan_axis_tilt_deg', [0., 0.]), dtype=float)
    assert axis.shape == (2,) and np.isfinite(axis).all()
    cameras = {int(c['frame_id']): c for c in np.load(folder / 'refined_frames.npy', allow_pickle=True)}
    for fid, result in values.items():
        effective = world_angles(cameras[fid])
        result['axisTilt'] = axis.tolist()
        result['worldAngles'] = effective.tolist()
        result['camera'].append(f'axis rx/ry {axis[0]:+.6f} / {axis[1]:+.6f} deg')
        result['camera'].append('world pan/tilt/roll ' + ' / '.join(f'{v:+.6f}' for v in effective) + ' deg')
    return values


def native_preview(out, payload, case, fid):
    frame = payload['frames'][fid]
    source = cv2.imread(str((out / frame['image']).resolve()))
    panels = []
    for stage in STAGES:
        result = frame['results'][case][stage]
        image = source.copy()
        for line in result['field']:
            cv2.polylines(image, [np.rint(np.asarray(line).reshape(2, 2) * 16).astype(np.int32)], False,
                          (235, 92, 238), 2, cv2.LINE_AA, shift=4)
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
        counts = dict(global_count=len(frame['global']), straight=result['straight'], arc=result['arc'],
                      sift_unique=len(frame['siftLegacy']) + len(frame['siftExtra']), sift_observations=frame['siftEndpoints'])
        readout(image, f'{fid:05d} | {stage.upper()} | L {result["length"]:.3f} x W {result["width"]:.3f} m',
                result['cameraInfo'], result['globalMae'], counts, 8)
        extra = result['camera'][-2:]
        for j, text in enumerate(extra):
            y = 190 + j*25
            cv2.rectangle(image, (8, y-21), (min(1850, 20+14*len(text)), y+5), (25, 33, 34), -1)
            cv2.putText(image, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, .60, (238, 246, 240), 1, cv2.LINE_AA)
        panels.append(image)
    filename = out / f'focus_{case}_{fid:05d}.png'
    if not cv2.imwrite(str(filename), np.hstack(panels)):
        raise OSError(filename)


def detail_preview(out, payload, case, fid, label, indices, results=RESULTS):
    frame = payload['frames'][fid]
    source = cv2.imread(str((out / frame['image']).resolve()))
    points = frame['results'][case]['stage2']['marks'][label]
    if any(index >= len(points) for index in indices):
        raise ValueError((fid, label, len(points), indices))
    font = lambda n: ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', n)
    canvas = Image.new('RGB', (1490, 128+len(indices)*240), '#f2f5ef')
    draw = ImageDraw.Draw(canvas)
    draw.text((18, 12), f'{fid:05d}　{CASE_LABELS[case]}　{label}', font=font(25), fill='#173a34')
    draw.text((18, 50), '局部仅显示指定线的投影与约束点，完整图保留全部图层。紫：投影；橙/青：实际采样。', font=font(17), fill='#173a34')
    for x, title in ((18, '原始图像，无标记'), (511, '二阶段'), (1004, '增加共享轴倾斜')):
        draw.text((x, 86), title, font=font(20), fill='#173a34')
    curves = {}
    for stage in STAGES:
        folder = model_folder(results, case, stage)
        model = json.loads((folder/'model.json').read_text(encoding='utf-8'))
        pitch = ResultPitch.read(model)
        camera = next(c for c in np.load(folder/'refined_frames.npy', allow_pickle=True) if int(c['frame_id']) == fid)
        cache = np.load(folder/CACHE_PATH, allow_pickle=True).item()
        mark = cache['estimate_kwargs']['paired_lines_lst'][cache['frame_ids'].index(fid)][label]
        if 'circle' in label:
            center, radius = pitch.circle(mark['3d_circle'])
            phase = np.linspace(0., 2*np.pi, 4097)
            world = center + radius*np.column_stack((np.cos(phase), np.sin(phase), np.zeros_like(phase)))
        else:
            world = np.linspace(*pitch.segment(mark['3d_line']), 2049)
        curves[stage] = project(world, camera['K'], camera['w2c'], camera['dist_coeffs'])
    for row, index in enumerate(indices):
        p = np.asarray(points[index])
        width, height = 240, 92
        x0 = int(np.clip(round(p[0])-width//2, 0, 1920-width))
        y0 = int(np.clip(round(p[1])-height//2, 0, 1080-height))
        y = 128+row*240
        draw.text((18, y), f'采样 #{index}　({p[0]:.2f}, {p[1]:.2f})', font=font(18), fill='#173a34')
        for col, stage in enumerate((None, *STAGES)):
            image = source.copy()
            if stage:
                result = frame['results'][case][stage]
                curve = curves[stage]
                good = np.isfinite(curve).all(axis=1) & (abs(curve).max(axis=1)<10000)
                parts = np.split(np.flatnonzero(good), np.flatnonzero(np.diff(np.flatnonzero(good))>1)+1)
                for part in parts:
                    if len(part)>1:
                        cv2.polylines(image, [np.rint(curve[part]*16).astype(np.int32)], False,
                                      (235, 92, 238), 1, cv2.LINE_AA, shift=4)
                for point in result['marks'][label]:
                    xy = tuple(np.rint(point).astype(int))
                    cv2.circle(image, xy, 3, (238, 241, 65) if 'circle' in label else (65, 153, 255), 1, cv2.LINE_AA)
            crop = Image.fromarray(cv2.cvtColor(image[y0:y0+height, x0:x0+width], cv2.COLOR_BGR2RGB))
            canvas.paste(crop.resize((480,184), Image.Resampling.NEAREST), (18+493*col,y+30))
    canvas.save(out/f'detail_{case}_{fid:05d}.png')


def render(results, out, allow_partial=False):
    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=True)
    common = np.load(SOURCE / CACHE_PATH, allow_pickle=True).item()
    ids = common['frame_ids']
    if len(ids) != 52:
        raise ValueError('Expected 52 frames.')
    pairs, endpoints = solver_matches(common, set(ids))
    render_pair_view(out/'pairs', common, pairs, True)
    sift = sift_locations(common)
    frames = {}
    for index, fid in enumerate(ids):
        frames[fid] = dict(image=Path(os.path.relpath(DATA/'warmup_frames'/f'{fid:05d}.png',out)).as_posix(),
                            siftLegacy=sift[fid][0], siftExtra=sift[fid][1],
                            siftEndpoints=sum(len(chunk) for chunk in endpoints[fid]), results={})
        frames[fid]['global'] = np.asarray(common['estimate_kwargs']['gb_matching_dict']['pts2d'][index]).round(2).tolist()
    stages, timings = {}, {}
    for case in CASES:
        available = [s for s in STAGES if (model_folder(results,case,s)/'model.json').is_file()]
        if not allow_partial and available != list(STAGES):
            raise FileNotFoundError(f'{case} incomplete: {available}')
        stages[case] = available
        timing = results/case/'timing.json'
        timings[case] = json.loads(timing.read_text(encoding='utf-8')) if timing.is_file() else {}
        for fid in ids:
            frames[fid]['results'][case] = {}
        for stage in available:
            values = load_result(model_folder(results,case,stage),common,stage)
            for fid in ids:
                frames[fid]['results'][case][stage] = values[fid]
    payload = dict(ids=sorted(ids),cases=list(CASES),stages=stages,timings=timings,caseLabels=CASE_LABELS,frames=frames)
    blob = json.dumps(payload,separators=(',',':'),allow_nan=False)
    (out/'data.json').write_text(blob,encoding='utf-8')
    (out/'index.html').write_text(HTML.replace('__DATA__',blob.replace('<',r'\u003c')),encoding='utf-8')
    for case in CASES:
        if 'axis_tilt' not in stages[case]:
            continue
        for fid in FOCUS:
            native_preview(out,payload,case,fid)
        for fid,label,indices in ((8442,'Middle circle',(1,2,6)),(52104,'Side line bottom',(1,3,5)),
                                  (8773,'Side line right',(1,2,3)),(151438,'Side line right',(1,2,3))):
            detail_preview(out,payload,case,fid,label,indices,results)
    print('Rendered',sum(map(len,stages.values())),'models × 52 frames',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=RESULTS)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--allow-partial',action='store_true')
    args=parser.parse_args()
    render(args.results,args.out or args.results/'gallery',args.allow_partial)
