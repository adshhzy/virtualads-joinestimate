"""Full native-frame comparisons between the second and third calibration stages."""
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
from analysis.stages.end_to_end_initialization import DATA, SOURCE
from joinestimate.visualization.render_joint_frames import solver_matches
from analysis.visualization.render_spatial_fit import render_pair_view
from analysis.visualization.render_two_stage_initialization import HTML as BASE_HTML, load_result, sift_locations
from analysis.visualization.render_width_pair import readout
from joinestimate.visualization.overlays import draw_global_keypoints, draw_sift_points

SECOND = DATA / 'joint_refine_result_two_stage'
RESULTS = DATA / 'joint_refine_result_third_stage'
CASES = ('raw_original', 'mount_plus')
STAGES = ('stage2', 'stage3')
CASE_LABELS = {'raw_original': '正常初值组', 'mount_plus': '机位正向扰动组'}

HTML = BASE_HTML
REPLACEMENTS = (
    ('两阶段联合估计与直接方案', '第二阶段与第三阶段联合估计'),
    ('并排图左侧为同一初值组的直接方案，右侧为所选阶段。单图叠加中的灰线与灰点来自直接方案。',
     '并排图左侧为同一初值组的第二阶段，右侧为所选阶段。单图叠加中的灰线与灰点来自第二阶段。'),
    ("const stageLabels={direct:'直接检测后优化',stage1:'第一阶段 · 全局点与 SIFT',stage2:'第二阶段 · 加入新白线'};",
     "const stageLabels={stage2:'第二阶段',stage3:'第三阶段 · 重检与联合优化'};"),
    ("available.includes('stage2')?'stage2'", "available.includes('stage3')?'stage3'"),
    ("results.direct", "results.stage2"),
    ("paired?'direct':stage", "paired?'stage2':stage"),
    ("stage==='direct'", "stage==='stage2'"),
    ("x<1920?'direct':", "x<1920?'stage2':"),
    ("const seconds=value=>Number.isFinite(value)?value.toFixed(1)+' 秒':'待记录';el('timing').textContent='直接方案计算合计 '+seconds(results.stage2.computeSeconds)+'、墙钟 '+seconds(results.stage2.wallSeconds)+' · 两阶段预估 '+seconds(timing.stage1_solve_seconds)+' + 检测 '+seconds(timing.detection_seconds)+' + 精估 '+seconds(timing.stage2_solve_seconds)+' = 计算合计 '+seconds(timing.compute_total_seconds)+'、墙钟 '+seconds(timing.total_wall_seconds);",
     "const seconds=value=>Number.isFinite(value)?value.toFixed(1)+' 秒':'待记录';el('timing').textContent='第二阶段累计计算 '+seconds(timing.stage2_cumulative_compute_seconds)+'、墙钟 '+seconds(timing.stage2_cumulative_wall_seconds)+'。第三阶段重检 '+seconds(timing.detection_seconds)+' + 优化 '+seconds(timing.stage3_solve_seconds)+' = 新增计算 '+seconds(timing.added_compute_seconds)+'、新增墙钟 '+seconds(timing.added_wall_seconds)+'。累计计算 '+seconds(timing.cumulative_compute_seconds)+'、墙钟 '+seconds(timing.cumulative_wall_seconds);"),
    ('<p><a href="focus_mount_plus_52006.png">机位正向扰动 · 52006 原分辨率对照</a> · <a href="focus_mount_plus_39934.png">机位正向扰动 · 39934 原分辨率对照</a></p>',
     '<p><a href="focus_raw_original_52006.png">正常组 · 52006</a> · <a href="focus_raw_original_39934.png">正常组 · 39934</a> · <a href="focus_mount_plus_52006.png">机位扰动组 · 52006</a> · <a href="focus_mount_plus_39934.png">机位扰动组 · 39934</a> · <a href="focus_mount_plus_08130.png">左球门线与禁区前沿</a> · <a href="focus_mount_plus_08773.png">右球门线与禁区前沿</a></p>'),
)
for old, new in REPLACEMENTS:
    if old not in HTML:
        raise ValueError(f'Missing expected gallery template fragment: {old[:90]}')
    HTML = HTML.replace(old, new)


def model_folder(results, case, stage):
    return SECOND / case / stage if stage == 'stage2' else results / case / stage


def native_preview(out, payload, case, fid):
    frame = payload['frames'][fid]
    source = cv2.imread(str((out / frame['image']).resolve()))
    panels = []
    for stage in STAGES:
        result = frame['results'][case][stage]
        image = source.copy()
        for line in result['field']:
            points = np.asarray(line).reshape(2, 2)
            cv2.polylines(image, [np.rint(points * 16).astype(np.int32)], False,
                          (235, 92, 238), 2, cv2.LINE_AA, shift=4)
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
    filename = out / f'focus_{case}_{fid:05d}.png'
    if not cv2.imwrite(str(filename), np.hstack(panels)):
        raise OSError(filename)


def render(results, out, allow_partial=False):
    cv2.setNumThreads(1)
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
    stages, timings = {}, {}
    for case in CASES:
        available = [stage for stage in STAGES if (model_folder(results, case, stage) / 'model.json').is_file()]
        if not allow_partial and available != list(STAGES):
            raise FileNotFoundError(f'{case} is incomplete: {available}')
        if 'stage2' not in available:
            raise FileNotFoundError(f'Missing previous second stage for {case}.')
        stages[case] = available
        timing_path = results / case / 'timing.json'
        if timing_path.is_file():
            timings[case] = json.loads(timing_path.read_text(encoding='utf-8'))
        else:
            previous = json.loads((SECOND / case / 'timing.json').read_text(encoding='utf-8'))
            timings[case] = dict(stage2_cumulative_compute_seconds=previous['compute_total_seconds'],
                                 stage2_cumulative_wall_seconds=previous['total_wall_seconds'])
        for fid in ids:
            frames[fid]['results'][case] = {}
        for stage in available:
            values = load_result(model_folder(results, case, stage), common, stage)
            for fid in ids:
                frames[fid]['results'][case][stage] = values[fid]
    payload = dict(ids=sorted(ids), cases=list(CASES), stages=stages, timings=timings,
                    caseLabels=CASE_LABELS, frames=frames)
    blob = json.dumps(payload, separators=(',', ':'), allow_nan=False)
    (out / 'data.json').write_text(blob, encoding='utf-8')
    (out / 'index.html').write_text(HTML.replace('__DATA__', blob.replace('<', r'\u003c')), encoding='utf-8')
    for case, fid in (('raw_original', 52006), ('raw_original', 39934),
                      ('mount_plus', 52006), ('mount_plus', 39934),
                      ('mount_plus', 8130), ('mount_plus', 8773)):
        if 'stage3' in stages[case]:
            native_preview(out, payload, case, fid)
    print('Rendered', sum(map(len, stages.values())), 'models x 52 native frames.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    render(args.results, args.out or args.results / 'gallery', args.allow_partial)
