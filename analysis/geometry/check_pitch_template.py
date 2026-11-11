"""Compare raw paint intersections across views with matched fixed/free tripod fits."""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils import project
from joinestimate.solver.problem import OfflineProblem, nodal_distortion


DATA = Path("D:/work_data/virtualAds_data")
SOURCE = DATA / "joint_refine_result_circle_normal"
OUT = DATA / "joint_refine_result_lower_v3/geometry"
# Near/far touchline-middle intersections and outer penalty area front corners.
CORNERS = {1, 28, 4, 5, 24, 25}
# Native image review before fitting: occluded crossing behind a player or broadcast logo.
OCCLUDED_IN_REVIEW = {(153798,4), (56137,4)}


def write_csv(name, rows):
    if not rows:
        return
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stripe_ridges(rgb, center, direction, offsets, boxes):
    normal = np.array([-direction[1], direction[0]])
    across = np.arange(-23., 23.25, .25)
    xy = center + offsets[:,None,None]*direction + across[None,:,None]*normal
    values = cv2.remap(rgb, xy.astype(np.float32), None, cv2.INTER_LINEAR)
    height, width = rgb.shape[:2]
    ridges = []
    for station, profile, loc in zip(offsets, values.astype(float), xy):
        if np.any(loc < 1) or np.any(loc > [width-2,height-2]):
            continue
        white = gaussian_filter1d(profile.min(axis=1), 2.)
        peaks, _ = find_peaks(white, prominence=12)
        for pos in peaks[abs(across[peaks]) <= 15]:
            if len(boxes) and np.any(np.all(loc[pos]>=boxes[:,:2]-4,axis=1) &
                                     np.all(loc[pos]<=boxes[:,2:]+4,axis=1)):
                continue
            edges=[]
            for sign in [-1,1]:
                flank=profile[pos+sign*np.arange(22,30)]
                color=np.median(flank,axis=0)
                if color[1]-color[2]<3 or color[1]-(color[0]+color[2])/2<3:
                    break
                base = np.median(flank.min(axis=1))
                if white[pos]-base<12:
                    break
                half=(white[pos]+base)*.5
                j=pos
                while abs(pos-j)<22 and white[j]>=half:
                    j+=sign
                if white[j]>=half:
                    break
                edges.append(across[j]-sign*.25*(half-white[j])/(white[j-sign]-white[j]))
            if len(edges)==2 and 1.0 < edges[1]-edges[0] < 9.5:
                ridges.append((station, (edges[1]+edges[0])*.5))
    return np.array(ridges).reshape(-1,2)


def arm_fit(ridges, center, direction):
    if len(np.unique(ridges[:,0])) < 5:
        return None
    # Fit a single ridge branch over separated stations. Competing parallel marks are inconclusive.
    hypotheses = []
    for i, (s,y) in enumerate(ridges):
        later = ridges[i+1:]
        for u,v in later[abs(later[:,0]-s)>20]:
            slope = (v-y)/(u-s)
            if abs(slope) > .16:
                continue
            intercept = y-s*slope
            err = abs(ridges[:,1] - (slope*ridges[:,0]+intercept))
            chosen = ridges[err<1.15]
            stations = len(np.unique(chosen[:,0]))
            span = np.ptp(chosen[:,0]) if len(chosen) else 0
            if stations>=5 and span>=27:
                hypotheses.append((stations, span, intercept, slope, chosen))
    if not hypotheses: return None
    best=max(hypotheses,key=lambda a:(a[0],a[1],-abs(a[2])))
    if any(a[0]>=max(5,best[0]-1) and abs(a[2]-best[2])>4 for a in hypotheses):
        return None
    points = best[-1]
    slope,offset = np.polyfit(*points.T,1)
    n = np.array([-direction[1],direction[0]])
    a = center + n*offset
    t = direction + slope*n
    return a, t / np.linalg.norm(t), np.asarray(center+points[:,0,None]*direction+points[:,1,None]*n)


def intersection(arm1,arm2):
    a,t=arm1[:2]; b,u=arm2[:2]
    matrix=np.column_stack((t,-u))
    if abs(np.linalg.det(matrix))<.25: return None
    return a+t*np.linalg.solve(matrix,b-a)[0]


def capture():
    observations=[]; counts=Counter(); total=0; raw_tripods=[]
    datafiles=sorted((DATA/'warmup_frames_dir').glob('*.npy'))
    raw_pose_types=Counter(); field_names=set()
    for path in datafiles:
        raw = np.load(path,allow_pickle=True).item()
        raw_pose_types[str(type(raw.get('raw_tripod_params')).__name__)]+=1
        if raw.get('raw_tripod_params') is not None:
            raw_tripods.append(np.asarray(raw['raw_tripod_params']).tolist())
        field_names.update(raw.keys())
        fid=int(raw['index'])
        rgb=cv2.cvtColor(cv2.imread(str(DATA/'warmup_frames'/f'{fid:05d}.png')),cv2.COLOR_BGR2RGB)
        boxes=np.asarray(raw['bboxes']).reshape(-1,4)
        for kid,xy,world in zip(raw['kpidx'],raw['pts2d'],raw['pts3d'],strict=True):
            kid=int(kid)
            if kid not in CORNERS: continue
            total+=1
            x,y,z=world
            corners=[]
            for axis in (0,1):
                world_dir=np.eye(3)[axis]
                directions=project(np.stack([world,world+.5*world_dir]),raw['K'],raw['w2c'],raw['dist_coeffs'])
                d=np.diff(directions,axis=0)[0]; d/=np.linalg.norm(d)
                steps=np.arange(18,70,5,dtype=float)
                if axis==0 and kid in (1,28):
                    steps=np.r_[-steps[::-1],steps]
                else:
                    steps *= (np.sign(x) if axis==0 else -np.sign(y))
                candidates=stripe_ridges(rgb,xy,d,steps,boxes)
                corners.append(arm_fit(candidates,xy,d))
            if any(c is None for c in corners):
                counts['missing_or_ambiguous_arm']+=1;continue
            p=intersection(*corners)
            if p is None or np.linalg.norm(p-xy)>22:
                counts['angle_or_seed']+=1;continue
            split_disagreement=0
            for j in range(2):
                arms=[]
                for arm in corners:
                    subset=arm[2][j::2]
                    mean=subset.mean(axis=0)
                    _,_,vt=np.linalg.svd(subset-mean)
                    arms.append((mean,vt[0]))
                q=intersection(*arms)
                if q is None: split_disagreement=999;break
                split_disagreement=max(split_disagreement,np.linalg.norm(q-p))
            if split_disagreement>2:
                counts['split_readings']+=1;continue
            if (fid,kid) in OCCLUDED_IN_REVIEW:
                counts['visually_occluded']+=1;continue
            name=('outer' if kid in (1,28) else 'penalty')+('_near' if y>0 else '_far')
            observations.append(dict(frame=fid, key_id=kid, marking=name, world_x=x, world_y=y,
                                     paint_x=p[0],paint_y=p[1],seed_x=xy[0],seed_y=xy[1],
                                     arm1_n=len(corners[0][2]),arm2_n=len(corners[1][2]),
                                     split_disagreement_px=split_disagreement,
                                     focal_px=float(raw['K'][0,0]), raw_pan_deg=raw['pan_deg']))
    write_csv("corner_readings.csv",observations)
    inventory = dict(raw_keys=sorted(field_names),raw_tripod_types=raw_pose_types, attempted=total,
                     accepted=len(observations), criteria_rejections=counts,
                     raw_tripod_min=np.min(raw_tripods,axis=0).tolist(), 
                     raw_tripod_max=np.max(raw_tripods,axis=0).tolist(),
                     checkpoint=np.load(DATA/'tripod_params_checkpoint2.npy').tolist())
    (OUT/'readings_summary.json').write_text(json.dumps(inventory,indent=2),encoding='utf-8')
    print(inventory)
    # Render native crops with an open ring on a separate side-by-side copy for visual QA.
    thumb=128; cols=4; nrow=(len(observations)+cols-1)//cols
    sheet=Image.new('RGB',(cols*(thumb*2+3),nrow*(thumb+20)),'white')
    for i,row in enumerate(observations):
        fid=row['frame']
        im=Image.open(DATA/'warmup_frames'/f'{fid:05d}.png').convert('RGB')
        u,v=row['paint_x'],row['paint_y']
        x0=round(u)-thumb//2;y0=round(v)-thumb//2
        square=im.crop((x0,y0,x0+thumb,y0+thumb))
        xx=i%cols*(thumb*2+3);yy=i//cols*(thumb+20)
        sheet.paste(square,(xx,yy+19))
        d=ImageDraw.Draw(square);d.ellipse((u-x0-4,v-y0-4,u-x0+4,v-y0+4),outline='#f13062',width=1)
        sheet.paste(square,(xx+thumb+1,yy+19))
        ImageDraw.Draw(sheet).text((xx,yy+2),f"{fid:05d} K{row['key_id']} {row['marking']}",fill='black')
    if nrow: sheet.save(OUT/'corners.png')


def read_rows():
    with (OUT/'corner_readings.csv').open(encoding='utf-8-sig') as f:
        return [dict(frame=int(r['frame']),key_id=int(r['key_id']),marking=r['marking'],
                     target=np.array([float(r['world_x']),float(r['world_y']),0.]),
                     paint=np.array([float(r['paint_x']),float(r['paint_y'])]))
                for r in csv.DictReader(f)]


def problem_without_corners(rows):
    cache=np.load(SOURCE/'analysis/solver_benchmark/problem.npy',allow_pickle=True).item()
    args=cache['estimate_kwargs']; ids=list(map(int,cache['frame_ids']))
    groups={i:np.asarray([r['paint'] for r in rows if r['frame']==fid]).reshape(-1,2)
            for i,fid in enumerate(ids)}
    def away(points, i):
        return np.all(np.linalg.norm(np.asarray(points)[:,None,:]-groups[i][None,:,:],axis=2)>40,axis=1)
    gb=args['gb_matching_dict']; filtered_global={key:[] for key in gb}
    removed=Counter()
    for i,(pixels,indices) in enumerate(zip(gb['pts2d'],gb['kpidx'],strict=True)):
        kept=away(pixels,i) & ~np.isin(np.asarray(indices).ravel(), list(CORNERS))
        for key in gb: filtered_global[key].append(np.asarray(gb[key][i])[kept])
        removed['global']+=len(kept)-np.count_nonzero(kept)
    ls={}
    for (i,j),(p,q) in args['loc_matching_dict'].items():
        keep=away(p,i)&away(q,j)
        if np.any(keep): ls[i,j]=p[keep],q[keep]
        removed['paired_sift']+=len(keep)-np.count_nonzero(keep)
    markings=[]
    for i,marks in enumerate(args['paired_lines_lst']):
        fixed={}
        for name,mark in marks.items():
            pts=mark['2d_pts']; keep=away(pts,i)
            if np.any(keep): fixed[name]=dict(mark,**{'2d_pts':pts[keep]})
            removed['marking']+=len(keep)-np.count_nonzero(keep)
        markings.append(fixed)
    newargs=dict(args,gb_matching_dict=filtered_global,loc_matching_dict=ls,paired_lines_lst=markings)
    return OfflineProblem(dict(cache,estimate_kwargs=newargs)),dict(removed)


def solve(which):
    observations=read_rows()
    problem,removed=problem_without_corners(observations)
    z0, unpack, _=nodal_distortion(problem)
    mask=np.ones(len(z0),bool)
    if which=='checkpoint':
        mask[problem.camera.size:problem.camera.size+4]=False
        np.testing.assert_array_equal(problem.tripod,np.load(DATA/'tripod_params_checkpoint2.npy'))
    def original(z):
        full=z0.copy()
        full[mask]=z
        return unpack(full)
    fit=least_squares(lambda z:problem.residual(original(z)),z0[mask],jac_sparsity=problem.pattern[:,mask],
                      method='trf',tr_solver='lsmr',x_scale='jac',
                      tr_options=dict(atol=1.e-10,btol=1.e-10,maxiter=3*len(z0)),max_nfev=250)
    if not fit.success:raise RuntimeError(fit.message)
    state=original(fit.x)
    _,tripod,_,cameras=problem.cameras_at(state)
    score={}
    for row in observations:
        i=problem.frame_ids.index(row['frame'])
        K,W,dc=cameras[0][i],cameras[1][i],cameras[2][i]
        point=project(row['target'][None,:],K,W,dc)[0]
        score[(row['frame'],row['key_id'])]=float(np.linalg.norm(point-row['paint']))
    report=dict(tripod=np.asarray(tripod).tolist(),removed={k:int(v) for k,v in removed.items()},
                success=fit.success,solver_cost=fit.cost,optimizer=fit.message,nfev=fit.nfev,
                held_mae_px=np.mean(list(score.values())),groups={
                    name:np.mean([score[(r['frame'],r['key_id'])] for r in observations if r['marking']==name])
                    for name in sorted(set(r['marking'] for r in observations))})
    (OUT/(which+'.json')).write_text(json.dumps(report,indent=2),encoding='utf-8')
    np.savez(OUT/(which+'.npz'),ids=problem.frame_ids,K=cameras[0],w2c=cameras[1],dist=cameras[2],state=state)
    print(which,report,flush=True)


def evaluate():
    observations=read_rows()
    stats=[]
    out=[]
    for which in ('checkpoint','free'):
        cam=np.load(OUT/(which+'.npz'))
        ids=list(cam['ids'])
        for family in ('outer','penalty'):
            subset=[r for r in observations if r['marking'].startswith(family)]
            def residual(offset, rows, model):
                v=[]
                for r in rows:
                    i=ids.index(r['frame']); p=r['target'].copy()
                    if model=='symmetric': p[1]+=np.sign(p[1])*offset[0]
                    if model=='translate': p[1]+=offset[0]
                    v.extend(project(p[None,:],cam['K'][i],cam['w2c'][i],cam['dist'][i])[0]-r['paint'])
                return np.array(v)
            for model in ('unchanged','symmetric','translate'):
                distances=[]
                # Leave the full 1000-frame neighborhood out of the shape parameter fit.
                for group in sorted(set(r['frame']//1000 for r in subset)):
                    train=[r for r in subset if r['frame']//1000!=group]
                    test=[r for r in subset if r['frame']//1000==group]
                    if not train: continue
                    if model=='unchanged': offset=[0.]
                    else:
                        result=least_squares(residual, [0.], args=(train,model),bounds=(-2.,2.))
                        offset=result.x
                    delta=residual(offset,test,model).reshape(-1,2)
                    for r,e in zip(test,delta,strict=True):
                        distance=float(np.linalg.norm(e)); distances.append(distance)
                        out.append(dict(pose=which,family=family,geometry=model,holdout_bucket=group,frame=r['frame'],
                                        key_id=r['key_id'],fitted_offset_m=offset[0],dx=e[0],dy=e[1],error_px=distance))
                if distances:
                    stats.append(dict(pose=which,family=family,geometry=model,count=len(distances),
                                      mae_px=np.mean(distances),median_px=np.median(distances)))
    write_csv('template_cv.csv',out)
    write_csv('template_summary.csv',stats)
    print(stats)


def published():
    rows, summary = [], []
    for name in ['joint_refine_result_circle_normal','joint_refine_result_lower_v3']:
        path = DATA/name/'refined_frames.npy'
        if not path.is_file():
            continue
        cams={int(c['frame_id']): c for c in np.load(path,allow_pickle=True)}
        for observation in read_rows():
            fid=observation['frame']
            c=cams[fid]
            xy=project(observation['target'][None,:],c['K'],c['w2c'],c['dist_coeffs'])[0]
            delta=xy-observation['paint']
            rows.append(dict(run=name,frame=fid,key_id=observation['key_id'],marking=observation['marking'],
                             dx=delta[0],dy=delta[1],corner_distance_px=np.linalg.norm(delta)))
        for marking in ['all','outer_far','outer_near','penalty_near','penalty_far']:
            subset=[r for r in rows if r['run']==name and (marking=='all' or marking==r['marking'])]
            summary.append(dict(run=name,marking=marking,n=len(subset),
                                mae_px=np.mean([r['corner_distance_px'] for r in subset])))
    write_csv('published_corners.csv',rows)
    write_csv('published_summary.csv',summary)
    print(summary)


if __name__ == '__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['capture','checkpoint','free','report','published'])
    mode=parser.parse_args().mode
    if mode=='capture':capture()
    elif mode=='report':evaluate()
    elif mode=='published':published()
    else:solve(mode)
