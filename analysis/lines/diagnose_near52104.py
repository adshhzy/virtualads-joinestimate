"""Read-only native-paint and curve-shape audit of stage-two near touchlines."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import sys,json,csv,copy
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import cv2
from scipy.optimize import minimize_scalar,least_squares
from PIL import Image,ImageDraw,ImageFont
from joint_refine_estimate import load_warmup_data
from joinestimate.geometry.pitch_result import ResultPitch
from analysis.lines.straight_projection_errors import ProjectedSegment
from analysis.circle.center_circle_metrics import edge_measure
from joinestimate.solver.projected_circle import normal_pixel_distance
from utils import parse_params,project,unproject
import utils as production_utils
from unittest.mock import patch
from joinestimate.solver.problem import OfflineProblem
from joinestimate.solver.shared_pitch_width import WidthGeometry,local_row_scales

DATA=Path('D:/work_data/virtualAds_data')
OUT=DATA/'two_stage_residual_diagnosis/near52104'
CASES=('raw_original','mount_plus')
FRAMES=(52006,52038,52055,52104)
LABEL='Side line bottom'

def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def line_shape(points,cam,k1=None):
    """Fit a free image line after undistortion, preserving this frame's lens."""
    supplied=np.asarray(cam['dist_coeffs']).reshape(-1)
    dist=np.zeros(5);dist[:len(supplied)]=supplied
    if k1 is not None:dist[0]=k1
    K=np.asarray(cam['K'])
    observed=(np.asarray(points,float)-K[:2,2])/np.diag(K)[:2]
    assert np.allclose(dist[2:4],0)
    k1,k2=dist[:2];k3=dist[4] if len(dist)>4 else 0.
    rd=np.linalg.norm(observed,axis=1);r=rd.copy()
    for _ in range(30):
        r2=r*r
        r-=(r*(1+k1*r2+k2*r2*r2+k3*r2*r2*r2)-rd)/(1+3*k1*r2+5*k2*r2*r2+7*k3*r2*r2*r2)
    xy=observed*np.divide(r,rd,out=np.ones_like(r),where=rd>0)[:,None]*np.diag(K)[:2]+K[:2,2]
    center=xy.mean(axis=0);_,_,vt=np.linalg.svd(xy-center,full_matrices=False)
    t=vt[0];n=np.array([-t[1],t[0]])
    foot=xy-((xy-center)@n)[:,None]*n
    ray=np.column_stack(((foot-K[:2,2])/np.diag(K)[:2],np.ones(len(foot))))
    native=cv2.projectPoints(ray,np.zeros(3),np.zeros(3),K,dist)[0].reshape(-1,2)
    residual=np.linalg.norm(np.asarray(points)-native,axis=1)
    return float(np.sqrt(np.mean(residual**2))),residual

def local_ptz_probe(cache,cams,model,pitch,fid,mark,q,free_roll=False,tilt_roll_only=False):
    """A diagnostic near-only fit; shared geometry and the lens polynomial remain fixed."""
    i=cache['frame_ids'].index(fid);cp=np.asarray(cams[fid]['camera_params']).copy()
    def camera(delta):
        tripod=np.asarray(model['tripod_params']).copy()
        if tilt_roll_only:
            ptz_delta=np.array([0.,0.,delta[0]]);tripod[3]+=delta[1]
        else:
            ptz_delta=delta[:3]
            if free_roll:tripod[3]+=delta[3]
        K,W,d=parse_params((1080,1920),cp+np.deg2rad(ptz_delta),tripod,np.asarray(model['distort_params']))
        return dict(K=K,w2c=W,dist_coeffs=d)
    def residual(delta):
        curve=ProjectedSegment(camera(delta),pitch.segment(mark['3d_line']))
        return np.array([curve.nearest(p)['normal_px'] for p in q])
    dimension=2 if tilt_roll_only else 4 if free_roll else 3
    fit=least_squares(lambda d:np.r_[residual(d),(.2 if free_roll else .01)*d],np.zeros(dimension),bounds=(-2.,2.),max_nfev=100,
                      ftol=1.e-11,xtol=1.e-11,gtol=1.e-10)
    probe=camera(fit.x)
    gb=cache['estimate_kwargs']['gb_matching_dict']
    xyz=pitch.anchors(gb['pts3d'][i],gb['kpidx'][i]);obs=np.asarray(gb['pts2d'][i])
    def score(cam):
        global_mean=float(np.mean(np.linalg.norm(project(xyz,cam['K'],cam['w2c'],cam['dist_coeffs'])-obs,axis=1)))
        sift=[]
        for (a,b),(p0,p1) in cache['estimate_kwargs']['loc_matching_dict'].items():
            if i not in (a,b):continue
            ac=cam if i==a else cams[cache['frame_ids'][a]]
            bc=cam if i==b else cams[cache['frame_ids'][b]]
            for p,r,c0,c1 in ((p0,p1,ac,bc),(p1,p0,bc,ac)):
                world,valid=unproject(p,c0['K'],c0['w2c'],c0['dist_coeffs'],True)
                pred=project(world,c1['K'],c1['w2c'],c1['dist_coeffs'])
                sift.extend(np.linalg.norm(pred-r,axis=1)[valid])
        lines={}
        marks=cache['estimate_kwargs']['paired_lines_lst'][i]
        for label,item in marks.items():
            if 'circle' in label:continue
            c=ProjectedSegment(cam,pitch.segment(item['3d_line']))
            lines[label]=float(np.mean([c.nearest(p)['dist_px'] for p in item['2d_pts']]))
        return dict(global_mean_px=global_mean,incident_sift_symmetric_mean_px=float(np.mean(sift)),line_mean_px=lines)
    return dict(ptz_and_optional_roll_delta_deg=fit.x.tolist(),focal_change_percent=float(100*(probe['K'][0,0]/cams[fid]['K'][0,0]-1)),
                near_paint_before_mae_px=float(np.mean(abs(residual(np.zeros(dimension))))),near_paint_after_mae_px=float(np.mean(abs(residual(fit.x)))),
                before=score(cams[fid]),after=score(probe),nfev=int(fit.nfev),
                caveat='Near-only diagnostic, not a replacement result. Shared xyz/L/W and lens polynomial remain fixed. Optional fourth parameter is a local roll offset, not installed into any model.')

def production_subblock_probe(cache,cams,model,pitch,fid,q,local_roll_only=False):
    """Use exactly the original weighted residual, varying this frame only."""
    saved=copy.deepcopy(cache)
    kw=saved['estimate_kwargs']
    kw['camera_params_init']=np.array([cams[f]['camera_params'] for f in saved['frame_ids']])
    kw['tripod_params_init']=np.asarray(model['tripod_params'])
    kw['distort_params_init']=np.asarray(model['distort_params'])
    problem=OfflineProblem(saved)
    geometry=WidthGeometry(problem,model['length_m'],joint_length=True)
    geometry.set_dimensions(model['width_m'],model['length_m'])
    scale=np.ones(len(problem.labels))
    scale[problem.labels=='local']=local_row_scales(kw['loc_matching_dict'],saved['loc_residual_weights'])[0]
    lookup={(r['frame_id'],r['x'],r['y']):r for r in saved['near_weight_reference']}
    for row,f,x,y in geometry.near_indices:
        ref=lookup[f,x,y]
        scale[row]=np.hypot(1.,model['near_gain']*ref['paint_weight']*(ref['raw_px_per_m'] or 0.)/2.)
    baseline=problem.x0.copy();i=saved['frame_ids'].index(fid);section=slice(i*3,i*3+3)
    affected=np.asarray(problem.pattern[:,section].sum(axis=1)).ravel()>0
    original_parse=production_utils.parse_params
    def evaluate(d,free_roll):
        vector=baseline.copy();vector[section]+=np.deg2rad(d[:3]);theta=vector[section]
        if free_roll:
            def parsed(resolution,camera,tripod,distort=None):
                if np.array_equal(camera,theta):
                    tripod=tripod.copy();tripod[3]+=d[3]
                return original_parse(resolution,camera,tripod,distort)
            with patch.object(production_utils,'parse_params',parsed):values=problem.residual(vector)*scale
        else:values=problem.residual(vector)*scale
        return values
    initial=evaluate(np.zeros(3),False)
    reproduced=float(.5*initial@initial)
    np.testing.assert_allclose(reproduced,model['cost'],rtol=1.e-10,atol=1.e-6)
    output=dict(reproduced_original_cost=reproduced,source_cost=model['cost'],affected_rows=int(affected.sum()),runs={})
    def pixel_score(cam):
        sift=[]
        for (a,b),(pa,pb) in cache['estimate_kwargs']['loc_matching_dict'].items():
            if i not in (a,b):continue
            ac=cam if i==a else cams[cache['frame_ids'][a]]
            bc=cam if i==b else cams[cache['frame_ids'][b]]
            for p,r,c0,c1 in ((pa,pb,ac,bc),(pb,pa,bc,ac)):
                world,valid=unproject(p,c0['K'],c0['w2c'],c0['dist_coeffs'],True)
                pred=project(world,c1['K'],c1['w2c'],c1['dist_coeffs'])
                sift.extend(np.linalg.norm(pred-r,axis=1)[valid])
        lines={}
        for label,item in cache['estimate_kwargs']['paired_lines_lst'][i].items():
            if 'circle' in label:
                distances=abs(normal_pixel_distance(item['2d_pts'],pitch.circle(item['3d_circle']),cam['K'],cam['w2c'],cam['dist_coeffs']))
            else:
                c=ProjectedSegment(cam,pitch.segment(item['3d_line']))
                distances=[c.nearest(p)['dist_px'] for p in item['2d_pts']]
            lines[label]=float(np.mean(distances))
        return dict(incident_sift_symmetric_mean_px=float(np.mean(sift)),sampled_markings_mean_px=lines)
    output['pixel_metrics_before']=pixel_score(cams[fid])
    for free_roll in ((True,) if local_roll_only else (False,True)):
        n=4 if free_roll else 3
        result=least_squares(lambda d:evaluate(d,free_roll)[affected],np.zeros(n),bounds=(-2.,2.),
                             max_nfev=60,ftol=1.e-10,xtol=1.e-10,gtol=1.e-9,diff_step=1.e-4)
        final=evaluate(result.x,free_roll)
        tripod=kw['tripod_params_init'].copy()
        if free_roll:tripod[3]+=result.x[3]
        K,W,D=parse_params((1080,1920),kw['camera_params_init'][i]+np.deg2rad(result.x[:3]),tripod,kw['distort_params_init'])
        camera=dict(K=K,w2c=W,dist_coeffs=D)
        mark=cache['estimate_kwargs']['paired_lines_lst'][i][LABEL]
        curve=ProjectedSegment(camera,pitch.segment(mark['3d_line']))
        gb=kw['gb_matching_dict'];world=pitch.anchors(gb['pts3d'][i],gb['kpidx'][i])
        global_mae=float(np.mean(np.linalg.norm(project(world,K,W,D)-gb['pts2d'][i],axis=1)))
        costs=lambda r:{label:float(.5*np.sum(r[(problem.labels==label)&affected]**2)) for label in np.unique(problem.labels[affected])}
        output['runs']['ptz_plus_local_roll' if free_roll else 'ptz_only']=dict(delta_deg=result.x.tolist(),
            focal_change_percent=float(100*(K[0,0]/cams[fid]['K'][0,0]-1)),nfev=int(result.nfev),success=bool(result.success),
            total_cost_before=reproduced,total_cost_after=float(.5*final@final),
            affected_block_costs_before=costs(initial),affected_block_costs_after=costs(final),
            near_paint_mae_px=float(np.mean([curve.nearest(p)['dist_px'] for p in q])),global_mae_px=global_mae,
            pixel_metrics_after=pixel_score(camera),
            caveat='Exactly original production energy with all other frames and shared parameters fixed; added local roll is a diagnostic alternative, never written to stage2.')
    return output

def main():
    OUT.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(1)
    records={int(r['index']):r for r in load_warmup_data(DATA/'warmup_frames_dir')}
    refpath=DATA/'joint_refine_result_corners_v4/comparison/straight_points.csv'
    with refpath.open(encoding='utf-8-sig',newline='') as fp:
        refs=[r for r in csv.DictReader(fp) if int(r['frame_id']) in FRAMES and r['label']==LABEL and r['group']!='fit']
    rows=[];summary=[];figures={};probes={};production={}
    for case in CASES:
        folder=DATA/f'joint_refine_result_two_stage/{case}/stage2'
        cache=np.load(folder/'analysis/solver_benchmark/problem.npy',allow_pickle=True).item()
        cams={int(r['frame_id']):r for r in np.load(folder/'refined_frames.npy',allow_pickle=True)}
        model=json.loads((folder/'model.json').read_text(encoding='utf-8'));pitch=ResultPitch.read(model)
        for fid in FRAMES:
            image=cv2.cvtColor(cv2.imread(str(DATA/'warmup_frames'/f'{fid:05d}.png')),cv2.COLOR_BGR2RGB)
            mark=cache['estimate_kwargs']['paired_lines_lst'][cache['frame_ids'].index(fid)][LABEL]
            curve=ProjectedSegment(cams[fid],pitch.segment(mark['3d_line']))
            boxes=np.asarray(records[fid].get('bboxes') or [],float).reshape(-1,4)
            points=np.asarray(mark['2d_pts'],float)
            groups=(('fit',points),('frozen',np.array([[float(r['x']),float(r['y'])] for r in refs if int(r['frame_id'])==fid])))
            frame_rows=[]
            for group,pts in groups:
                for i,p in enumerate(pts):
                    hit=curve.nearest(p);normal=np.array([hit['nx'],hit['ny']]);normal*=1 if normal[1]>0 else -1
                    health=edge_measure(image,p,normal,boxes,'other')
                    offset=health['edge_offset_px']
                    paint=p+float(offset)*normal if offset is not None else None
                    hpaint=curve.nearest(paint) if paint is not None else None
                    inside=bool(len(boxes) and ((p>=boxes[:,:2])&(p<=boxes[:,2:])).all(axis=1).any())
                    signed=(p-np.array([hit['x'],hit['y']]))@normal
                    row=dict(case=case,frame_id=fid,group=group,index=i,x=float(p[0]),y=float(p[1]),
                        inside_bbox=inside,signed_sample_minus_projection_down_px=float(signed),
                        edge_status=health['edge_status'],paint_minus_sample_down_px=offset,
                        edge_width_px=health['edge_width_px'],edge_contrast=health['edge_contrast'],
                        paint_x=float(paint[0]) if paint is not None else None,paint_y=float(paint[1]) if paint is not None else None,
                        signed_paint_minus_projection_down_px=float(signed+offset) if offset is not None else None,
                        paint_projection_distance_px=hpaint['dist_px'] if hpaint is not None else None,
                        sigma_px=float(mark['paint_sigma_px'][i]) if group=='fit' else None,
                        support_span_px=float(mark['independent_span_px'][i]) if group=='fit' else None)
                    frame_rows.append(row);rows.append(row)
            fit=[r for r in frame_rows if r['group']=='fit']
            valid=[r for r in fit if r['paint_x'] is not None]
            q=np.array([[r['paint_x'],r['paint_y']] for r in valid])
            current_rms,residual=line_shape(q,cams[fid])
            k=float(np.asarray(cams[fid]['dist_coeffs']).ravel()[0]);result=minimize_scalar(lambda x:line_shape(q,cams[fid],x)[0],bounds=(k-1,k+1),method='bounded',options={'xatol':1.e-8})
            x=np.array([r['x'] for r in valid]);y=np.array([r['signed_paint_minus_projection_down_px'] for r in valid])
            design=np.column_stack((np.ones(len(x)),(x-960)/960));ab=np.linalg.lstsq(design,y,rcond=None)[0]
            record=dict(case=case,frame_id=fid,samples=len(fit),inside_bbox=sum(r['inside_bbox'] for r in fit),
                        supported_samples=len(valid),sample_paint_offset_mean_abs_px=float(np.mean([abs(r['paint_minus_sample_down_px']) for r in valid])),
                        sample_paint_offset_max_abs_px=float(max(abs(r['paint_minus_sample_down_px']) for r in valid)),
                        sample_projection_mae_px=float(np.mean([abs(r['signed_sample_minus_projection_down_px']) for r in fit])),
                        paint_projection_mae_px=float(np.mean(abs(y))),paint_signed_min_px=float(y.min()),paint_signed_max_px=float(y.max()),
                        projection_bias_at_center_px=float(ab[0]),projection_bias_left_to_right_change_px=float(2*ab[1]),
                        residual_after_affine_bias_rms_px=float(np.sqrt(np.mean((y-design@ab)**2))),
                        free_image_line_fixed_lens_rms_px=current_rms,
                        free_image_line_free_k1_rms_px=float(result.fun),stage2_k1=k,near_only_fitted_k1=float(result.x),
                        diagnostic_k1_delta=float(result.x-k),notes='Free image-line fit isolates lens curvature from position/slope; per-line k1 fit is not a calibrated camera estimate.')
            summary.append(record)
            if fid==52104:
                probes[case]=dict(ptz_only=local_ptz_probe(cache,cams,model,pitch,fid,mark,q),
                                 ptz_plus_local_roll=local_ptz_probe(cache,cams,model,pitch,fid,mark,q,True),
                                 only_tilt_and_local_roll=local_ptz_probe(cache,cams,model,pitch,fid,mark,q,True,True))
                production[case]=production_subblock_probe(cache,cams,model,pitch,fid,q)
            if case=='raw_original':
                pic=Image.fromarray(image);draw=ImageDraw.Draw(pic)
                cp=curve.cv_at(np.linspace(0,1,4000));cp=cp[(cp[:,0]>-50)&(cp[:,0]<1970)&(cp[:,1]>-50)&(cp[:,1]<1130)]
                draw.line([tuple(p) for p in cp],fill='#ff27ec',width=2)
                for box in boxes:draw.rectangle(tuple(box),outline='#ff5050',width=1)
                for r in frame_rows:
                    x,y=r['x'],r['y'];color='#00eaff' if r['group']=='fit' else '#ffff30'
                    draw.ellipse((x-5,y-5,x+5,y+5),outline=color,width=2)
                    if r['group']=='fit':draw.text((x+8,y-20),str(r['index']),fill=color)
                    if r['paint_x'] is not None:
                        px,py=r['paint_x'],r['paint_y'];draw.line((px-4,py,px+4,py),fill='#00ff40',width=2);draw.line((px,py-4,px,py+4),fill='#00ff40',width=2)
                draw.rectangle((0,0,1510,44),fill='#111111');draw.text((10,10),f'{fid} stage2 | magenta=projection cyan=fit yellow=frozen green=raw-edge paint center red=bboxes',fill='white')
                pic.save(OUT/f'{fid}_overview.png')
                figures[fid]=(Image.fromarray(image),pic,fit)
    write_csv(OUT/'point_audit.csv',rows);write_csv(OUT/'summary.csv',summary)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (OUT/'local_ptz_probe.json').write_text(json.dumps(probes,indent=2),encoding='utf-8')
    (OUT/'production_energy_probe.json').write_text(json.dumps(production,indent=2),encoding='utf-8')
    source,pic,fit=figures[52104]
    width,height=580,190
    montage=Image.new('RGB',(width*2,height*len(fit)), '#151515');draw=ImageDraw.Draw(montage)
    for i,r in enumerate(fit):
        x0=max(0,min(1920-width,round(r['x'])-width//2));y0=max(0,min(1080-(height-32),round(r['y'])-(height-32)//2))
        for j,im in enumerate((source,pic)):
            montage.paste(im.crop((x0,y0,x0+width,y0+height-32)),(j*width,i*height+32))
        draw.text((8,i*height+8),f'Sample {i} raw | x={r["x"]:.0f} y={r["y"]:.1f}',fill='white')
        values=' / '.join('unavailable' if v is None else f'{v:.2f}' for v in (r['signed_paint_minus_projection_down_px'],r['paint_minus_sample_down_px']))
        draw.text((width+8,i*height+8),f'paint-projection / paint-sample px = {values} | {r["edge_status"]}',fill='white')
    montage.save(OUT/'52104_native_crops.png')
    print(json.dumps(dict(summary=summary,local_ptz_probe=probes),indent=2))

if __name__=='__main__':main()
