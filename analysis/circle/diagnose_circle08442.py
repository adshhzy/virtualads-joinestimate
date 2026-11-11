"""Read-only stage-two 08442 circle evidence and local camera counterfactuals."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import copy,csv,json,sys
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw,ImageFont
PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT))
from joinestimate.solver.projected_circle import normal_pixel_distance
from analysis.circle.center_circle_metrics import PhysicalCircle,edge_measure
from joinestimate.geometry.pitch_result import ResultPitch
from utils import parse_params,project,unproject
from joinestimate.solver.shared_pitch_width import WidthGeometry,local_row_scales,key
from joinestimate.solver.problem import OfflineProblem

DATA=Path('D:/work_data/virtualAds_data')
OUT=DATA/'two_stage_residual_diagnosis/circle08442'
FID=8442

def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=lambda a:a.tolist() if hasattr(a,'tolist') else float(a)),encoding='utf-8')

def stats(a):
    a=np.asarray(a)
    return dict(n=len(a),mae=float(abs(a).mean()),mean=float(a.mean()),maximum=float(abs(a).max()))

def run(case):
    folder=DATA/'joint_refine_result_two_stage'/case/'stage2'
    cache=np.load(folder/'analysis/solver_benchmark/problem.npy',allow_pickle=True).item()
    model=json.loads((folder/'model.json').read_text())
    kw=cache['estimate_kwargs'];i=cache['frame_ids'].index(FID)
    frames=np.load(folder/'refined_frames.npy',allow_pickle=True)
    cams={r['frame_id']:r for r in frames}
    cam=cams[FID]
    mark=kw['paired_lines_lst'][i]['Middle circle'];pts=np.asarray(mark['2d_pts'])
    pitch=ResultPitch.read(model)
    geom=pitch.circle(mark['3d_circle'])
    image=cv2.cvtColor(cv2.imread(str(DATA/'warmup_frames/08442.png')),cv2.COLOR_BGR2RGB)
    records=[np.load(p,allow_pickle=True).item() for p in (DATA/'warmup_frames_dir').glob('*.npy')]
    record=next(r for r in records if int(r['index'])==FID)
    boxes=np.asarray(record.get('bboxes',[]),float).reshape(-1,4)
    source=DATA/'joint_refine_result_two_stage/evaluation'/case/'stage2/arcs.csv'
    rows=[r for r in csv.DictReader(source.open(encoding='utf-8-sig')) if int(r['frame'])==FID]
    held=np.array([[float(r['x']),float(r['y'])] for r in rows])
    curve=PhysicalCircle(cam,*geom)
    audits=[]
    for j,p in enumerate(pts):
        signed,x,y,a=curve.nearest(p)
        tangent=curve.xy(np.radians(a)+1.e-5)[0]-curve.xy(np.radians(a)-1.e-5)[0]
        n=np.array([-tangent[1],tangent[0]]);n/=np.linalg.norm(n)
        scan=edge_measure(image,p,n,boxes,'other')
        audits.append(dict(index=j,x=p[0],y=p[1],signed_projected_distance=signed,**scan))
    gb=kw['gb_matching_dict']
    world=pitch.anchors(gb['pts3d'][i],gb['kpidx'][i]);observed=gb['pts2d'][i]
    projected=project(world,cam['K'],cam['w2c'],cam['dist_coeffs'])
    global_audit=[]
    normals=normal_pixel_distance(observed,geom,cam['K'],cam['w2c'],cam['dist_coeffs'])
    for j,(pid,o,p,n) in enumerate(zip(gb['kpidx'][i],observed,projected,normals)):
        global_audit.append(dict(keypoint=int(pid),world=world[j].tolist(),observed=o.tolist(),projected=p.tolist(),
                                 reprojection_px=float(np.linalg.norm(p-o)),delta_xy=(p-o).tolist(),
                                 circle_normal_signed_px=float(n)))
    def quality(c):
        circle=normal_pixel_distance(pts,geom,c['K'],c['w2c'],c['dist_coeffs'])
        other=normal_pixel_distance(held,geom,c['K'],c['w2c'],c['dist_coeffs'])
        anchor=np.linalg.norm(project(world,c['K'],c['w2c'],c['dist_coeffs'])-observed,axis=1)
        errors=[];weights=[]
        for edge,pair in kw['loc_matching_dict'].items():
            if i not in edge:continue
            cs=[]
            for idx in edge:
                cc=c if idx==i else cams[cache['frame_ids'][idx]]
                pose=cc['w2c'].copy();pose[:3,3]=0
                cs.append((cc['K'],pose,cc['dist_coeffs']))
            p,q=pair
            ra,_=unproject(p,*cs[0],grounding=False);rb,_=unproject(q,*cs[1],grounding=False)
            d=.5*(np.linalg.norm(project(ra,*cs[1])-q,axis=1)+np.linalg.norm(project(rb,*cs[0])-p,axis=1))
            errors.extend(d);weights.extend(cache['loc_residual_weights'][edge])
        errors,weights=np.array(errors),np.array(weights)
        return dict(circle_train=stats(circle),frozen_all5=stats(other),frozen_A1=stats(other[:4]),
                    globals=stats(anchor),sift_incident=stats(errors),sift_fullweight=stats(errors[weights==1]),
                    frozen_signed=other.tolist(),train_signed=circle.tolist())
    base=np.asarray(cam['camera_params'][:3]);tripod=np.asarray(model['tripod_params']);distort=np.asarray(model['distort_params'])
    cases={}
    fitted={}
    for mode in ('ptz_only','ptz_free_k1'):
        def getcam(z):
            pars=base+z[:3]*np.array([.001,.001,.001])
            K,W,d=parse_params(kw['resolution'],pars,tripod,distort)
            if mode=='ptz_free_k1':d=d.copy();d[0]+=z[3]*.1
            return dict(K=K,w2c=W,dist_coeffs=d,camera_params=pars)
        def res(z):
            c=getcam(z)
            return normal_pixel_distance(pts,geom,c['K'],c['w2c'],c['dist_coeffs'])
        opt=least_squares(res,np.zeros(3 if mode=='ptz_only' else 4),max_nfev=120,ftol=1.e-10,xtol=1.e-10,gtol=1.e-9,diff_step=1.e-4)
        c=getcam(opt.x);fitted[mode]=c
        cases[mode]=dict(quality=quality(c),parameter_delta_deg=np.rad2deg(c['camera_params']-base),
                         focal_change_percent=100*(c['K'][0,0]/cam['K'][0,0]-1),k1_delta=c['dist_coeffs'][0]-cam['dist_coeffs'][0],nfev=opt.nfev)
    # Diagnostic three-variable minimizations using the exact installed energy.
    fixed=copy.deepcopy(cache)
    fixed['estimate_kwargs']['camera_params_init']=np.array([cams[f]['camera_params'] for f in cache['frame_ids']])
    fixed['estimate_kwargs']['tripod_params_init']=tripod.copy()
    fixed['estimate_kwargs']['distort_params_init']=distort.copy()
    problem=OfflineProblem(fixed)
    geometry=WidthGeometry(problem,model['length_m'],joint_length=False)
    geometry.set_dimensions(model['width_m'],model['length_m'])
    scales=np.ones(len(problem.labels))
    factors,_=local_row_scales(kw['loc_matching_dict'],cache['loc_residual_weights'])
    scales[problem.labels=='local']=factors
    refs={key(r):r for r in cache['near_weight_reference']}
    for row,fid,x,y in geometry.near_indices:
        ref=refs[fid,x,y]
        calibrated=2.*ref['paint_weight']*(ref['raw_px_per_m'] or 0.)
        scales[row]=np.hypot(1.,calibrated/2.)
    active=problem.pattern[:,3*i:3*i+3].getnnz(axis=1)>0
    global_start=sum(2*len(p) for p in gb['pts2d'][:i])
    initial=problem.x0.copy()
    original_residual=problem.residual(initial)*scales
    local_energy={}
    for mode,pids in (('original',()),('normal_52_53',(52,53)),('normal_all_aux',(37,38,41,42,47,48,49,51,52,53))):
        selected=np.isin(gb['kpidx'][i],pids)
        selected_indices=np.flatnonzero(selected)
        def energy(z):
            x=initial.copy();x[3*i:3*i+3]+=z*.001
            residual=problem.residual(x)*scales
            if len(selected_indices):
                K,W,d=parse_params(kw['resolution'],base+z*.001,tripod,distort)
                normals=normal_pixel_distance(observed[selected],geom,K,W,d)
                for n,j in zip(normals,selected_indices):
                    residual[global_start+2*j]=n
                    residual[global_start+2*j+1]=0.
            return residual[active]
        opt=least_squares(energy,np.zeros(3),max_nfev=100,ftol=1.e-10,xtol=1.e-10,gtol=1.e-8,diff_step=1.e-4)
        K,W,d=parse_params(kw['resolution'],base+opt.x*.001,tripod,distort)
        c=dict(K=K,w2c=W,dist_coeffs=d,camera_params=base+opt.x*.001)
        local_energy[mode]=dict(quality=quality(c),parameter_delta_deg=np.rad2deg(opt.x*.001),
                nfev=opt.nfev,initial_local_cost=float(.5*np.sum(energy(np.zeros(3))**2)),
                final_local_cost=float(.5*np.sum(energy(opt.x)**2)))
    target=OUT/case;target.mkdir(parents=True,exist_ok=True)
    dump(target/'analysis.json',dict(case=case,source=str(folder),stage2=quality(cam),sample_audit=audits,global_audit=global_audit,local_fits=cases,
                                  local_energy_ablation=local_energy,original_full_cost=float(.5*np.sum(original_residual**2)),recorded_cost=model['cost'],
                                  note='Local circle-only counterfactuals are not joint solutions. Shared tripod, field and polynomial fixed in ptz_only; other cameras fixed for incident-SIFT scoring. No production results changed.'))
    draw=image.copy()
    for c,color in ((cam,(255,45,210)),(fitted['ptz_only'],(20,240,240))):
        ccurve=PhysicalCircle(c,*geom)
        cv2.polylines(draw,[np.rint(ccurve.grid).astype(np.int32)],True,color,2,cv2.LINE_AA)
    for j,p in enumerate(pts):
        xy=tuple(np.rint(p).astype(int));cv2.circle(draw,xy,7,(245,220,20),2,cv2.LINE_AA)
        cv2.putText(draw,str(j),tuple((np.array(xy)+[8,-7]).tolist()),cv2.FONT_HERSHEY_SIMPLEX,.5,(15,15,15),2,cv2.LINE_AA)
    for p in held:
        xy=tuple(np.rint(p).astype(int));cv2.drawMarker(draw,xy,(20,255,50),cv2.MARKER_CROSS,14,2)
    canvas=Image.fromarray(draw);d=ImageDraw.Draw(canvas)
    d.rectangle((0,0,1380,62),fill=(0,0,0));d.text((12,6),f'{case} / 08442: MAGENTA stage2 | CYAN circle-only PTZ fit (diagnostic)',fill='white')
    d.text((12,30),'YELLOW actual training samples | GREEN frozen paint readings. All source pixels preserved.',fill='white')
    canvas.save(target/'circle08442_overlay.png')
    evidence=image.copy()
    cv2.polylines(evidence,[np.rint(curve.grid).astype(np.int32)],True,(255,45,210),2,cv2.LINE_AA)
    for j,p in enumerate(pts):
        xy=tuple(np.rint(p).astype(int));cv2.circle(evidence,xy,7,(245,220,20),2,cv2.LINE_AA)
        cv2.putText(evidence,str(j),tuple((np.array(xy)+[8,-7]).tolist()),cv2.FONT_HERSHEY_SIMPLEX,.5,(15,15,15),2,cv2.LINE_AA)
    for p in held:
        cv2.drawMarker(evidence,tuple(np.rint(p).astype(int)),(20,255,50),cv2.MARKER_CROSS,14,2)
    evidence=Image.fromarray(evidence)
    ImageDraw.Draw(evidence).rectangle((0,0,1380,38),fill=(0,0,0))
    ImageDraw.Draw(evidence).text((12,8),f'{case} 08442: MAGENTA stage2 projection | YELLOW actual training samples | GREEN frozen paint readings',fill='white')
    evidence.save(target/'circle08442_evidence.png')
    # Raw and annotated identical crops, enlarged 2x, preserving crop coordinates.
    crops=[('left',(485,560,650,715)),('top',(920,480,1220,550)),('bottom',(1120,750,1500,825)),('lower_left',(750,735,860,795)),('right',(1770,575,1920,735))]
    tiles=[];evidence_tiles=[]
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    for label,box in crops:
        pair=Image.new('RGB',((box[2]-box[0])*4,(box[3]-box[1])*2+36),(12,12,12))
        pair.paste(Image.fromarray(image).crop(box).resize(((box[2]-box[0])*2,(box[3]-box[1])*2)),(0,36))
        pair.paste(canvas.crop(box).resize(((box[2]-box[0])*2,(box[3]-box[1])*2)),((box[2]-box[0])*2,36))
        ImageDraw.Draw(pair).text((8,6),f'{label}, raw | overlay, 2x, x/y box={box}',font=font,fill='white')
        pair.save(target/f'crop_{label}.png');tiles.append(pair)
        epair=pair.copy()
        epair.paste(evidence.crop(box).resize(((box[2]-box[0])*2,(box[3]-box[1])*2)),((box[2]-box[0])*2,36))
        evidence_tiles.append(epair)
    montage=Image.new('RGB',(max(t.width for t in tiles),sum(t.height for t in tiles)),(18,18,18));y=0
    for tile in tiles:montage.paste(tile,(0,y));y+=tile.height
    montage.save(target/'circle08442_details.png')
    montage=Image.new('RGB',(max(t.width for t in evidence_tiles),sum(t.height for t in evidence_tiles)),(18,18,18));y=0
    for tile in evidence_tiles:montage.paste(tile,(0,y));y+=tile.height
    montage.save(target/'circle08442_evidence_details.png')
    return dict(case=case,stage2=quality(cam),local_fits=cases,local_energy_ablation=local_energy,supported_samples=sum(a['edge_status']=='supported' for a in audits),
                supported_offsets=[a['edge_offset_px'] for a in audits if a['edge_status']=='supported'])

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    values=[run(c) for c in ('raw_original','mount_plus')]
    dump(OUT/'summary.json',values)
    print(json.dumps(values,ensure_ascii=False,default=lambda a:a.tolist() if hasattr(a,'tolist') else float(a)))
