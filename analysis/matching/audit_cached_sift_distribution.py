"""Audit the 52 existing SIFT caches without extracting or matching any new features."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import sys
from pathlib import Path
import csv
import json
from collections import Counter
PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
import cv2
import numpy as np
from scipy.spatial import cKDTree
from joint_refine_estimate import load_warmup_data
from joinestimate.matching.match_spatial_frames import cells,pitch_mask,GRID
from joinestimate.matching.sift_occlusions import frame_occlusions,resolve_mask_dir,valid_points

DATA=Path('D:/work_data/virtualAds_data')
OUT=DATA/'cache_only_feature_audit'


def array(value):
    if hasattr(value,'detach'):value=value.detach().cpu().numpy()
    return np.asarray(value)


def unique_pixels(points):
    if not len(points):return points
    _,first=np.unique(np.rint(points).astype(int),axis=0,return_index=True)
    return points[np.sort(first)]


def metrics(points,size,eligible):
    counts=np.bincount(cells(points,size),minlength=int(GRID.prod())) if len(points) else np.zeros(int(GRID.prod()),int)
    normalized=points/size
    outer=((normalized<.2)|(normalized>.8)).any(axis=1)
    hull=float(cv2.contourArea(cv2.convexHull(points.astype(np.float32)))/size.prod()) if len(points)>=3 else 0.
    row=dict(n=len(points),outer_n=int(outer.sum()),outer_fraction=float(outer.mean()) if len(points) else 0.,
             occupied_cells=int(np.count_nonzero(counts)),eligible_cells=int(eligible.sum()),
             eligible_covered=int(np.count_nonzero(counts[eligible])),
             eligible_coverage=float(np.count_nonzero(counts[eligible])/max(1,eligible.sum())),
             eligible_ge3=int(np.count_nonzero(counts[eligible]>=3)),eligible_ge5=int(np.count_nonzero(counts[eligible]>=5)),
             eligible_ge10=int(np.count_nonzero(counts[eligible]>=10)),hull_image_fraction=hull,
             left20_n=int((normalized[:,0]<.2).sum()),right20_n=int((normalized[:,0]>.8).sum()),
             top20_n=int((normalized[:,1]<.2).sum()),bottom20_n=int((normalized[:,1]>.8).sum()))
    return row,counts


def stats(values):
    v=np.asarray(values,dtype=float)
    return dict(minimum=float(v.min()),median=float(np.median(v)),mean=float(v.mean()),maximum=float(v.max()),
                p10=float(np.percentile(v,10)),p90=float(np.percentile(v,90)))


def render(fid,rgb,variants,field_mask,eligible,rows):
    from PIL import Image,ImageDraw,ImageFont
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
    titles=(('raw','原缓存全部有效点'),('saved_pitch','应用旧mask后，再排除遮挡/场外'),('cache_pitch','跳过旧mask，排除遮挡/场外'))
    sheet=Image.new('RGB',(1920,450),'#f1f5ef')
    draw=ImageDraw.Draw(sheet)
    draw.text((15,5),f'{fid:05d}　缓存特征分布；未提取新点，未运行匹配',font=font,fill='#183a35')
    for col,(key,title) in enumerate(titles):
        panel=rgb.copy()
        if key!='raw':
            blocked=field_mask==0
            panel[blocked]=(panel[blocked].astype(float)*.48).astype(np.uint8)
        for x in range(1,8):cv2.line(panel,(x*240,0),(x*240,1079),(135,135,135),1)
        for y in range(1,6):cv2.line(panel,(0,y*180),(1919,y*180),(135,135,135),1)
        for p in variants[key]:cv2.drawMarker(panel,tuple(np.rint(p).astype(int)),(0,255,255),cv2.MARKER_CROSS,11,2,cv2.LINE_AA)
        view=Image.fromarray(panel).resize((640,360),Image.Resampling.LANCZOS)
        sheet.paste(view,(640*col,65))
        data=rows[key]
        draw.text((640*col+12,34),title,font=font,fill='#183a35')
        draw.text((640*col+12,426),f"{data['n']}点　外围{data['outer_n']}点　有效格{data['eligible_covered']}/{data['eligible_cells']}",font=font,fill='#183a35')
    sheet.save(OUT/f'frame_{fid:05d}.png')


def main():
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    frames=load_warmup_data(DATA/'warmup_frames_dir')
    masks=frame_occlusions(frames,resolve_mask_dir(DATA/'warmup_frames_dir'))
    all_rows,by_frame,clouds=[],{},{}
    for frame in frames:
        fid=int(frame['index'])
        stored=frame.get('loc_feats',frame.get('loc_feat'))
        xy=array(stored['keypoints']).reshape(-1,2)
        desc=array(stored['descriptors']).reshape(len(xy),-1)
        size=array(stored['image_size']).reshape(2)
        old=array(stored['local_features_mask']).reshape(-1).astype(bool)
        valid=np.isfinite(xy).all(1)&np.isfinite(desc).all(1)&(np.ptp(desc,axis=1)>1e-6)&((xy>=0)&(xy<size)).all(1)
        for key in ('scales','oris'):valid &= np.isfinite(array(stored[key]).reshape(-1))
        image=cv2.imread(str(DATA/'warmup_frames'/f'{fid:05d}.png'))
        field=pitch_mask(frame,image,masks[fid])
        eligible=cv2.resize(field.astype(np.float32),tuple(GRID),interpolation=cv2.INTER_AREA).ravel()>=.10
        unblocked=valid_points(xy,masks[fid])
        in_field=valid_points(xy,field==0)
        use={'raw':valid,'saved_mask':valid&old,'saved_occlusion':valid&old&unblocked,
             'cache_occlusion':valid&unblocked,'saved_pitch':valid&old&in_field,'cache_pitch':valid&in_field}
        variants={key:unique_pixels(xy[keep]) for key,keep in use.items()}
        norm=xy/size
        central=((norm>=.2)&(norm<=.8)).all(axis=1)
        meta=dict(frame_id=fid,raw_rows=len(xy),finite_rows=int(valid.sum()),old_mask_rows=int(old.sum()),
                  mask_vs_center60_disagreement=int(np.count_nonzero(old!=central)),
                  old_kept_outside_center60=int(np.count_nonzero(old&~central)))
        nested={}
        for key,points in variants.items():
            values,counts=metrics(points,size,eligible)
            nested[key]=dict(values,counts=counts.tolist())
            all_rows.append(dict(meta,variant=key,**values))
        ys,xs=np.nonzero(field[4::8,4::8])
        query=np.column_stack((xs*8+4,ys*8+4))
        distances=cKDTree(variants['cache_pitch']).query(query)[0]
        nested['valid_field_to_cache_distance_px']=stats(distances)
        nested['mask_audit']=meta
        by_frame[str(fid)]=nested
        clouds[fid]=(image,variants,field,eligible,nested)
    with (OUT/'frame_coverage.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
    summaries={}
    for key in next(iter(clouds.values()))[1]:
        selected=[row for row in all_rows if row['variant']==key]
        summaries[key]={name:stats([row[name] for row in selected]) for name in ('n','outer_n','outer_fraction','eligible_coverage','eligible_ge3','eligible_ge5','hull_image_fraction')}
        summaries[key]['total_points']=sum(r['n'] for r in selected)
        summaries[key]['total_eligible_cells']=sum(r['eligible_cells'] for r in selected)
        summaries[key]['total_covered_eligible_cells']=sum(r['eligible_covered'] for r in selected)
        summaries[key]['all_eligible_cells_covered_frames']=sum(r['eligible_coverage']==1. for r in selected)
    worst=sorted(clouds,key=lambda fid:by_frame[str(fid)]['cache_pitch']['eligible_coverage'])[:4]
    focus=list(dict.fromkeys([8442,39934,52006,52038,52055,52104,151438,*worst]))
    for fid in focus:
        image,variants,field,eligible,nested=clouds[fid]
        render(fid,cv2.cvtColor(image,cv2.COLOR_BGR2RGB),variants,field,eligible,nested)
    summary=dict(frames=len(frames),raw_count_histogram=dict(Counter(r['mask_audit']['raw_rows'] for r in by_frame.values())),
                 old_mask_center60_exact_frames=sum(r['mask_audit']['mask_vs_center60_disagreement']==0 for r in by_frame.values()),
                 total_mask_center60_disagreements=sum(r['mask_audit']['mask_vs_center60_disagreement'] for r in by_frame.values()),
                 variants=summaries,worst_coverage_frames=worst,
                 scope='Cached coordinates/descriptors only. No new SIFT extraction, no LightGlue matching, no calibration changes. Coordinates deduplicated by rounded native pixel.',
                 definitions=dict(grid='8x6 image grid; eligible cell has >=10% pixels allowed by current projected pitch/grass/occlusion mask.',
                                  outer='Outside middle 60% of image in either x or y.',
                                  cache_pitch='Skip saved local_features_mask, keep finite descriptors, remove current occlusion and pitch/grass-invalid pixels.',
                                  limitation='Pitch eligibility uses raw camera estimates and nominal geometry; point distribution does not establish matchability, graph connectivity, or calibration accuracy.'))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (OUT/'per_frame.json').write_text(json.dumps(by_frame,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
