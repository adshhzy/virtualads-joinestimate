"""Read-only native-pixel audit of the retained stage-two right goal line."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import sys
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
import csv
import json
from collections import Counter
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import minimize_scalar
from analysis.circle.center_circle_metrics import edge_measure
from analysis.circle.center_circle_sample_audit import screen_zone
from analysis.circle.holdout_circle_arcs import image_reading
from joint_refine_estimate import load_warmup_data
from joinestimate.geometry.pitch_result import ResultPitch
from analysis.lines.straight_paint_review import fitted_normal, projected_curve
from analysis.lines.straight_projection_errors import ProjectedSegment

DATA = Path('D:/work_data/virtualAds_data')
OUT = DATA/'two_stage_residual_diagnosis/right_goal'
LABEL = 'Side line right'


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def describe(values):
    a = np.asarray(values, dtype=float)
    return dict(n=len(a), mean=float(a.mean()), mae=float(abs(a).mean()),
                median_abs=float(np.median(abs(a))), minimum=float(a.min()), maximum=float(a.max())) if len(a) else dict(n=0)


def shifted_curve(camera, world, dx):
    return ProjectedSegment(camera, world + [dx, 0., 0.])


def scalar_probe(rows, cameras, worlds):
    """Line-only counterfactual, not a physical parameter estimate or new calibration."""
    def residual(dx, selected):
        curves = {fid: shifted_curve(cameras[fid], worlds[fid], dx) for fid in {r['frame'] for r in selected}}
        return np.array([curves[r['frame']].nearest([r['paint_x'], r['paint_y']])['normal_px'] for r in selected])
    accepted = [r for r in rows if r['strict_paint']]
    fit = minimize_scalar(lambda x: np.square(residual(x, accepted)).sum(), bounds=(-2., 2.), method='bounded')
    out = dict(method='Move this goal line only along world x, leaving cameras, all other markings and anchors fixed. Diagnostic only; it breaks the common physical pitch geometry.',
               n=len(accepted), best_line_only_world_dx_m=float(fit.x),
               before=describe(residual(0., accepted)), after=describe(residual(fit.x, accepted)), by_frame=[])
    for fid in sorted({r['frame'] for r in accepted}):
        selected = [r for r in accepted if r['frame'] == fid]
        fit_local = minimize_scalar(lambda x: np.square(residual(x, selected)).sum(), bounds=(-2., 2.), method='bounded')
        out['by_frame'].append(dict(frame=fid,n=len(selected),dx_m=float(fit_local.x),
                                    before=describe(residual(0., selected)),common_dx_after=describe(residual(fit.x, selected)),
                                    local_dx_after=describe(residual(fit_local.x, selected))))
    return out


def render(cases, rows):
    """Leave one tile unmarked so the white stripe can be judged directly."""
    choices = [(151438,1),(60134,1),(8773,2),(151406,4)]
    font = lambda n: ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', n)
    paper = Image.new('RGB',(1550, 140+len(choices)*252),'#f4f6f0')
    draw = ImageDraw.Draw(paper)
    draw.text((20,12),'二阶段右球门线：原图、实际采样和投影',font=font(29),fill='#203c39')
    draw.text((20,58),'黄：实际采样　青：严格白漆中心　紫：二阶段投影　白框：原 NPY 遮罩',font=font(20),fill='#203c39')
    for col,title in enumerate(('原图局部，不加标记','采样和遮罩','采样、漆心和投影')):
        draw.text((20+col*510,94),title,font=font(22),fill='#203c39')
    cache,cameras,pitch=cases['raw_original']
    marks=dict(zip(cache['frame_ids'],cache['estimate_kwargs']['paired_lines_lst'],strict=True))
    for row_index,(fid,idx) in enumerate(choices):
        row = next(r for r in rows if r['case']=='raw_original' and r['frame']==fid and r['index']==idx)
        raw=Image.open(DATA/'warmup_frames'/f'{fid:05}.png').convert('RGB')
        p=np.array([row['x'],row['y']])
        width,height=196,70
        x0=int(np.clip(round(p[0])-width//2,0,raw.width-width))
        y0=int(np.clip(round(p[1])-height//2,0,raw.height-height))
        y=140+row_index*252
        draw.text((20,y),f"{fid:05} #{idx}   采样残差 {row['sample_signed_px']:+.2f}px   " +
                  (f"采样至漆心 {row['paint_offset_px']:+.2f}px" if row['strict_paint'] else f"漆心未通过严格检查 ({row['edge_status']})"),
                  font=font(20),fill='#203c39')
        for col in range(3):
            tile=raw.crop((x0,y0,x0+width,y0+height)).resize((490,175),Image.Resampling.NEAREST)
            if col:
                td=ImageDraw.Draw(tile)
                def xy(point): return ((float(point[0])-x0)*2.5,(float(point[1])-y0)*2.5)
                for box in row['boxes']:
                    td.rectangle((*xy(box[:2]),*xy(box[2:])),outline='white',width=2)
                if col==2:
                    for path in projected_curve(cameras[fid],pitch.segment(marks[fid][LABEL]['3d_line'])):
                        td.line([xy(v) for v in path],fill='#e819e5',width=3)
                u,v=xy(p)
                td.line((u-8,v,u+8,v),fill='#ffdf00',width=3)
                td.line((u,v-8,u,v+8),fill='#ffdf00',width=3)
                if col==2 and row['strict_paint']:
                    u,v=xy([row['paint_x'],row['paint_y']])
                    td.ellipse((u-5,v-5,u+5,v+5),outline='#00e9ff',width=3)
            paper.paste(tile,(20+510*col,y+35))
    paper.save(OUT/'right_goal_crops.png')


def main():
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    raw={int(r['index']):r for r in load_warmup_data(DATA/'warmup_frames_dir')}
    cases, rows, frame_rows, mask_rows, summary = {}, [], [], [], {}
    for case in ('raw_original','mount_plus'):
        folder=DATA/'joint_refine_result_two_stage'/case/'stage2'
        saved=np.load(folder/'analysis/solver_benchmark/problem.npy',allow_pickle=True).item()
        cameras={int(c['frame_id']):c for c in np.load(folder/'refined_frames.npy',allow_pickle=True)}
        pitch=ResultPitch.read(json.loads((folder/'model.json').read_text()))
        cases[case]=saved,cameras,pitch
        worlds={}
        for fid,marks in zip(saved['frame_ids'],saved['estimate_kwargs']['paired_lines_lst'],strict=True):
            boxes=np.asarray(raw[fid]['bboxes'] if raw[fid]['bboxes'] is not None else []).reshape(-1,4)
            for label,mark in marks.items():
                if 'circle' in label: continue
                for idx,point in enumerate(mark['2d_pts']):
                    if len(boxes) and ((point>=boxes[:,:2])&(point<=boxes[:,2:])).all(axis=1).any():
                        mask_rows.append(dict(case=case,frame=fid,label=label,index=idx,x=float(point[0]),y=float(point[1])))
            if LABEL not in marks: continue
            rgb=cv2.cvtColor(cv2.imread(str(DATA/'warmup_frames'/f'{fid:05}.png')),cv2.COLOR_BGR2RGB)
            mark=marks[LABEL]
            worlds[fid]=pitch.segment(mark['3d_line'])
            curve=ProjectedSegment(cameras[fid],worlds[fid])
            points=np.asarray(mark['2d_pts'],dtype=float)
            for idx,point in enumerate(points):
                n=fitted_normal(points,idx)
                evidence=image_reading(rgb,point,n,boxes)
                edge=edge_measure(rgb,point,n,boxes,screen_zone(*point))
                hit=curve.nearest(point)
                row=dict(case=case,frame=int(fid),index=idx,x=float(point[0]),y=float(point[1]),
                         sample_signed_px=hit['normal_px'],edge_status=edge['edge_status'],
                         strict_paint=bool(evidence),paint_offset_px=None,paint_x=None,paint_y=None,
                         paint_signed_px=None,edge_only_offset_px=edge['edge_offset_px'],boxes=boxes.tolist())
                if evidence:
                    offset=(evidence['gradient_offset']+evidence['halfheight_offset'])/2
                    center=point+n*offset
                    row.update(paint_offset_px=float(offset),paint_x=float(center[0]),paint_y=float(center[1]),
                               paint_signed_px=curve.nearest(center)['normal_px'])
                rows.append(row)
            group=[r for r in rows if r['case']==case and r['frame']==fid]
            frame_rows.append(dict(case=case,frame=int(fid),samples=len(group),
                                   strict_paint=sum(r['strict_paint'] for r in group),
                                   sample_signed_mean=float(np.mean([r['sample_signed_px'] for r in group])),
                                   sample_mae_px=float(np.mean([abs(r['sample_signed_px']) for r in group]))))
        group=[r for r in rows if r['case']==case]
        supported=[r for r in group if r['strict_paint']]
        summary[case]=dict(samples=len(group),frames=len(set(r['frame'] for r in group)),
                           strict_paint=len(supported),negative_samples=sum(r['sample_signed_px']<0 for r in group),
                           samples_stats=describe([r['sample_signed_px'] for r in group]),
                           supported_same_points_before=describe([r['sample_signed_px'] for r in supported]),
                           sample_to_paint=describe([r['paint_offset_px'] for r in supported]),
                           supported_paint_error=describe([r['paint_signed_px'] for r in supported]),
                           edge_status_counts=dict(Counter(r['edge_status'] for r in group)),
                           masked_final_straight_points=[r for r in mask_rows if r['case']==case],
                           diagnostic_world_dx=scalar_probe(group,cameras,worlds))
    render(cases,rows)
    write_csv(OUT/'right_goal_points.csv',[{k:v for k,v in r.items() if k!='boxes'} for r in rows])
    write_csv(OUT/'right_goal_frames.csv',frame_rows)
    if mask_rows: write_csv(OUT/'masked_final_straight_points.csv',mask_rows)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({name:{k:v for k,v in case.items() if k not in ('masked_final_straight_points','diagnostic_world_dx')} for name,case in summary.items()},indent=2))


if __name__=='__main__': main()
