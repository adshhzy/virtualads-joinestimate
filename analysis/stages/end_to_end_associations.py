"""Diagnose parallel-line identity swaps using the published calibration and native images."""
import json
from pathlib import Path
import sys

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT))

import cv2
import numpy as np
from PIL import Image,ImageDraw
from analysis.stages.end_to_end_initialization import OUT,SOURCE,DATA
from joinestimate.solver.calibration_cache import CACHE_PATH
from analysis.lines.straight_projection_errors import ProjectedSegment,write_csv
from analysis.visualization.render_width_paint import label as text_label
from joinestimate.geometry.pitch_result import ResultPitch
from soccer_lsd import SoccerLSD
from joinestimate.solver.projected_circle import normal_pixel_distance
from utils import project


def main():
    model=json.loads((SOURCE/'model.json').read_text(encoding='utf-8'))
    pitch=ResultPitch.read(model)
    cameras={int(c['frame_id']):c for c in np.load(SOURCE/'refined_frames.npy',allow_pickle=True)}
    template=SoccerLSD().lines_dict_3d
    names=['Side line bottom','Side line top']+[f'{size} rect. {side} {edge}'
           for size in ('Big','Small') for side in ('left','right') for edge in ('bottom','top')]
    rows=[]
    for case in ('mount_plus','combined_a'):
        cache=np.load(OUT/case/CACHE_PATH,allow_pickle=True).item()
        for fid,marks in zip(cache['frame_ids'],cache['estimate_kwargs']['paired_lines_lst'],strict=True):
            item=marks.get('Side line bottom')
            if item is None:
                continue
            curves={name:ProjectedSegment(cameras[fid],pitch.segment(template[name])) for name in names}
            cam=cameras[fid]
            circle=pitch.circle((np.zeros(3),9.15))
            circle_distances=abs(normal_pixel_distance(item['2d_pts'],circle,cam['K'],cam['w2c'],cam['dist_coeffs']))
            for i,p in enumerate(item['2d_pts']):
                distances={name:curve.nearest(p)['dist_px'] for name,curve in curves.items()}
                distances['Middle circle']=float(circle_distances[i])
                closest=min(distances,key=distances.get)
                target=distances['Side line bottom']
                rows.append(dict(case=case,frame_id=fid,index=i,x=float(p[0]),y=float(p[1]),
                                 expected_distance_px=target,closest_label=closest,closest_distance_px=distances[closest],
                                 strong_other_line=bool(closest!='Side line bottom' and target>25 and distances[closest]<5)))
    write_csv(OUT/'association_samples.csv',rows)
    counts={case:dict(samples=sum(r['case']==case for r in rows),
                      strong_other_line=sum(r['case']==case and r['strong_other_line'] for r in rows))
            for case in ('mount_plus','combined_a')}
    (OUT/'association_summary.json').write_text(json.dumps(counts,indent=2),encoding='utf-8')
    fid=52006
    source=Image.open(DATA/'warmup_frames'/f'{fid:05d}.png').convert('RGB')
    rgb=np.array(source)
    colors={'Side line bottom':(90,220,255),'Small rect. right bottom':(85,240,105),'Small rect. left bottom':(85,240,105)}
    for name,color in colors.items():
        curve=ProjectedSegment(cameras[fid],pitch.segment(template[name]))
        pixels=curve.cv_at(np.linspace(0,1,1500))
        cv2.polylines(rgb,[np.rint(16*pixels).astype(np.int32)],False,color,2,cv2.LINE_AA,shift=4)
    angle=np.linspace(0,2*np.pi,2000)
    center,radius=pitch.circle((np.zeros(3),9.15))
    world=center+radius*np.column_stack((np.cos(angle),np.sin(angle),np.zeros_like(angle)))
    cam=cameras[fid]
    pixels=project(world,cam['K'],cam['w2c'],cam['dist_coeffs'])
    cv2.polylines(rgb,[np.rint(16*pixels).astype(np.int32)],False,(85,240,105),2,cv2.LINE_AA,shift=4)
    image=Image.fromarray(rgb)
    draw=ImageDraw.Draw(image)
    for r in rows:
        if r['case']=='mount_plus' and r['frame_id']==fid:
            x,y=r['x'],r['y'];draw.ellipse((x-6,y-6,x+6,y+6),outline='#ff594e',width=3)
    draw.rectangle((15,15,1140,155),fill='#172b28')
    text_label(draw,28,25,'52006　初值偏移后的“近侧边线”采样身份错配',26,'#ffffff',True)
    text_label(draw,28,70,'红圈为 mount_plus 新采样，绿线为当前标定的中圈投影',20,'#e3f3e8')
    text_label(draw,28,106,'蓝线为当前标定的实际近侧边线投影。采样点贴近另一条真实白线。',20,'#e3f3e8')
    image.save(OUT/'association_52006.png')
    print(json.dumps(counts),flush=True)


if __name__=='__main__':
    main()
