"""Describe spatial distribution of existing SIFT residual multipliers, without refitting."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import json
import numpy as np

DATA=Path('D:/work_data/virtualAds_data')
OUT=DATA/'two_stage_residual_diagnosis'
saved=np.load(DATA/'joint_refine_result_two_stage/raw_original/stage2/analysis/solver_benchmark/problem.npy',allow_pickle=True).item()
graph=saved['estimate_kwargs']['loc_matching_dict']
rows=[]
for fid in (8442,52104,8773,151438):
    index=saved['frame_ids'].index(fid)
    points,scales=[],[]
    for edge,pair in graph.items():
        if index in edge:
            points.append(pair[edge.index(index)])
            scales.append(saved['loc_residual_weights'][edge])
    points=np.vstack(points)
    scales=np.hstack(scales)
    squared=scales**2
    center=(points[:,0]>=480)&(points[:,0]<=1440)&(points[:,1]>=270)&(points[:,1]<=810)
    outer=(points[:,0]<384)|(points[:,0]>1536)|(points[:,1]<216)|(points[:,1]>864)
    rows.append(dict(frame=fid,matches=len(points),squared_multiplier_sum=float(squared.sum()),
                     center_count_fraction=float(center.mean()),center_squared_multiplier_fraction=float(squared[center].sum()/squared.sum()),
                     outer_count_fraction=float(outer.mean()),outer_squared_multiplier_fraction=float(squared[outer].sum()/squared.sum()),
                     full_multiplier_count=int(np.count_nonzero(scales==1)),supplemental_count=int(np.count_nonzero(scales<1))))
OUT.mkdir(exist_ok=True)
(OUT/'sift_spatial_scale.json').write_text(json.dumps(dict(
    note='Center: middle half of image width and height. Outer: outside middle 60% in either axis. Fractions of squared residual multipliers are not measured Fisher information, actual energy, or gradients.',
    rows=rows),indent=2),encoding='utf-8')
print(json.dumps(rows))
