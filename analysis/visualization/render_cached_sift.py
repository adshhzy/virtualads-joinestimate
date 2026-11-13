"""Compare retained stage two with a cache-only SIFT two-stage fit.

Every panel uses its own solver cache for SIFT and marking observations.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from joinestimate.solver.calibration_cache import CACHE_PATH
from analysis.stages.end_to_end_initialization import DATA
from joinestimate.visualization.render_joint_frames import solver_matches
from analysis.visualization.render_spatial_fit import render_pair_view
from analysis.visualization.render_two_stage_initialization import HTML as BASE_HTML,load_result as load_geometry,sift_locations
from analysis.visualization.render_width_pair import readout
from joinestimate.geometry.pitch_result import ResultPitch
from utils import project
from joinestimate.visualization.overlays import draw_global_keypoints,draw_sift_points

BASE=DATA/'joint_refine_result_two_stage'
RESULTS=DATA/'joint_refine_result_cached_sift'
CASES=('raw_original','mount_plus')
STAGES=('baseline','cached')
CASE_LABELS={'raw_original':'正常初值组','mount_plus':'机位正向扰动组'}
FOCUS=(39934,52006,52038,52055,52104,8442,8773,151438,8130)


def html_template():
    value=BASE_HTML
    edits=[
        ('两阶段联合估计与直接方案','二阶段匹配对照：关闭新增特征提取'),
        ("const stageLabels={direct:'直接检测后优化',stage1:'第一阶段 · 全局点与 SIFT',stage2:'第二阶段 · 加入新白线'};",
         "const stageLabels={baseline:'原二阶段 · 含补提取特征',cached:'二阶段 · 仅原缓存SIFT'};"),
        ("available.includes('stage2')?'stage2'","available.includes('cached')?'cached'"),
        ("results.direct","results.baseline"),
        ("paired?'direct':stage","paired?'baseline':stage"),
        ("stage==='direct'","stage==='baseline'"),
        ("x<1920?'direct':","x<1920?'baseline':"),
        ("crosses(frame.siftLegacy,'#0098ff');crosses(frame.siftExtra,'#ffc41e');",
         "crosses(result.siftLegacy,'#0098ff');crosses(result.siftExtra,'#ffc41e');"),
        ("(frame.siftLegacy.length+frame.siftExtra.length)","(result.siftLegacy.length+result.siftExtra.length)"),
        ("el('pairs').href='pairs/sift_pairs.html?frame='+active;",
         "el('pairs').href='pairs_'+name+'_'+stage+'/sift_pairs.html?frame='+active;el('pairsBaseline').href='pairs_'+name+'_baseline/sift_pairs.html?frame='+active;el('pairsCached').href='pairs_'+name+'_cached/sift_pairs.html?frame='+active;"),
        ('<a id="pairs">SIFT 帧对</a><a href="../report.md">实验报告</a>',
         '<a id="pairs">当前方案SIFT帧对</a><a id="pairsBaseline">原匹配图</a><a id="pairsCached">仅缓存匹配图</a><a href="../index.html">实验报告</a><label><input id="hud" type="checkbox" checked>相机信息</label>'),
        ("if(el('field').checked)drawField(result.field,'#ee5cf1');hud(result,stage,frame);",
         "if(el('field').checked)drawField(result.field,'#ee5cf1');"),
        ("circles(frame.global,'#ffff00',3,true);}}", "circles(frame.global,'#ffff00',3,true);}if(el('hud').checked)hud(result,stage,frame);}"),
        ("['stage','layout','sift','global','marks','field']", "['stage','layout','sift','global','marks','field','hud']"),
        ('并排图左侧为同一初值组的直接方案，右侧为所选阶段。单图叠加中的灰线与灰点来自直接方案。',
         '并排左侧为原二阶段，右侧为所选方案。每侧SIFT和标线点均来自该方案的实际求解缓存；两侧图不相同。单图叠加的灰色投影和采样来自原二阶段。'),
        ('蓝色十字为原有 SIFT，金色十字为补充匹配。',
         '蓝色十字为倍率1的基础匹配，金色十字为倍率0.1的扩展帧对匹配；仅缓存方案两种颜色均来自原NPY，未提取新点。'),
        ('<button data-f="39934">39934</button>',
         '<button data-f="8442">08442</button><button data-f="8773">08773</button><button data-f="151438">151438</button><button data-f="39934">39934</button>'),
    ]
    for old,new in edits:
        if old not in value:raise ValueError('Template fragment missing: '+old[:90])
        value=value.replace(old,new)
    start=value.index("const seconds=value=>Number.isFinite(value)?value.toFixed(1)+' 秒':'待记录';")
    end=value.index("el('info').textContent=",start)
    value=value[:start]+"const seconds=value=>Number.isFinite(value)?value.toFixed(1)+' 秒':'待记录';el('timing').textContent='原二阶段：阶段2求解 '+seconds(results.baseline.solveSeconds)+'；仅缓存：阶段1 '+seconds(timing.stage1_solve_seconds)+' + 重检 '+seconds(timing.detection_seconds)+' + 阶段2 '+seconds(timing.stage2_solve_seconds)+' = 计算 '+seconds(timing.compute_total_seconds)+'、墙钟 '+seconds(timing.total_wall_seconds)+'。当前方案匹配图 '+result.siftPairsTotal+' 对 / '+result.siftMatchesTotal+' 条。';"+value[end:]
    start=value.index('<p><a href="focus_mount_plus_52006.png">')
    end=value.index('</p>',start)+4
    links=[f'<a href="detail_{case}_{fid:05d}.png">{CASE_LABELS[case]} · {fid:05d} 局部</a>' for case in CASES for fid in (8442,52104,8773,151438)]
    value=value[:start]+'<p>'+' · '.join(links)+'</p>'+value[end:]
    return value


HTML=html_template()


def model_folder(root,case,stage):
    return (BASE if stage=='baseline' else root)/case/'stage2'


def load_result(folder):
    cache=np.load(folder/CACHE_PATH,allow_pickle=True).item()
    # The shared loader verifies a cache against itself: each panel's graph is
    # allowed to differ, while its observations must match its own exports.
    values=load_geometry(folder,cache,'stage2')
    locations=sift_locations(cache)
    pairs,endpoints=solver_matches(cache,set(cache['frame_ids']))
    edges=len(cache['estimate_kwargs']['loc_matching_dict'])
    matches=sum(len(p) for p,q in cache['estimate_kwargs']['loc_matching_dict'].values())
    for fid,result in values.items():
        result.update(siftLegacy=locations[fid][0],siftExtra=locations[fid][1],
                      siftEndpoints=sum(map(len,endpoints[fid])),siftPairsTotal=edges,siftMatchesTotal=matches)
    return cache,values,pairs


def native_preview(out,payload,case,fid):
    frame=payload['frames'][fid]
    source=cv2.imread(str((out/frame['image']).resolve()))
    panels=[]
    for stage in STAGES:
        result=frame['results'][case][stage]
        image=source.copy()
        for line in result['field']:
            cv2.polylines(image,[np.rint(np.asarray(line).reshape(2,2)*16).astype(np.int32)],False,(235,92,238),2,cv2.LINE_AA,shift=4)
        draw_sift_points(image,result['siftLegacy'])
        draw_sift_points(image,result['siftExtra'],color=(30,196,255))
        for label,points in result['marks'].items():
            for point in points:
                xy=tuple(np.rint(point).astype(int))
                if 'circle' in label:cv2.drawMarker(image,xy,(238,241,65),cv2.MARKER_DIAMOND,10,2,cv2.LINE_AA)
                else:cv2.circle(image,xy,4,(65,153,255),2,cv2.LINE_AA)
        draw_global_keypoints(image,frame['global'],result['projectedGlobal'])
        counts=dict(global_count=len(frame['global']),straight=result['straight'],arc=result['arc'],
                    sift_unique=len(result['siftLegacy'])+len(result['siftExtra']),sift_observations=result['siftEndpoints'])
        readout(image,f'{fid:05d} | {stage.upper()} | L {result["length"]:.3f} x W {result["width"]:.3f} m',
                result['cameraInfo'],result['globalMae'],counts,8)
        panels.append(image)
    if not cv2.imwrite(str(out/f'focus_{case}_{fid:05d}.png'),np.hstack(panels)):raise OSError(fid)


def projected_mark(folder,fid,label,fallback):
    model=json.loads((folder/'model.json').read_text(encoding='utf-8'))
    pitch=ResultPitch.read(model)
    camera=next(c for c in np.load(folder/'refined_frames.npy',allow_pickle=True) if int(c['frame_id'])==fid)
    cache=np.load(folder/CACHE_PATH,allow_pickle=True).item()
    marks=cache['estimate_kwargs']['paired_lines_lst'][cache['frame_ids'].index(fid)]
    mark=marks.get(label,fallback)
    if 'circle' in label:
        center,radius=pitch.circle(mark['3d_circle'])
        phase=np.linspace(0,2*np.pi,4097)
        world=center+radius*np.column_stack((np.cos(phase),np.sin(phase),np.zeros_like(phase)))
    else:world=np.linspace(*pitch.segment(mark['3d_line']),2049)
    return project(world,camera['K'],camera['w2c'],camera['dist_coeffs'])


def detail_preview(root,out,payload,case,fid,label):
    frame=payload['frames'][fid]
    source=cv2.imread(str((out/frame['image']).resolve()))
    points=frame['results'][case]['baseline']['marks'].get(label,[])
    if not points:return
    indices=sorted(set([min(1,len(points)-1),len(points)//2,max(0,len(points)-2)]))
    if fid==52104:indices=sorted(set([min(1,len(points)-1),len(points)//2,len(points)-1]))
    font=lambda n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)
    canvas=Image.new('RGB',(1490,128+len(indices)*240),'#f2f5ef')
    draw=ImageDraw.Draw(canvas)
    draw.text((18,12),f'{fid:05d}　{CASE_LABELS[case]}　{label}',font=font(25),fill='#173a34')
    draw.text((18,50),'同一原图区域；紫：实际相机投影，橙/青：各方案自己的真实线采样。完整图保留全部图层。',font=font(17),fill='#173a34')
    for x,title in ((18,'原始图像，无标记'),(511,'原二阶段'),(1004,'仅缓存SIFT，两阶段')):draw.text((x,86),title,font=font(20),fill='#173a34')
    baseline=np.load(model_folder(root,case,'baseline')/CACHE_PATH,allow_pickle=True).item()
    fallback=baseline['estimate_kwargs']['paired_lines_lst'][baseline['frame_ids'].index(fid)][label]
    curves={stage:projected_mark(model_folder(root,case,stage),fid,label,fallback) for stage in STAGES}
    for row,index in enumerate(indices):
        p=np.asarray(points[index]);width,height=240,92
        x0=int(np.clip(round(p[0])-width//2,0,1920-width));y0=int(np.clip(round(p[1])-height//2,0,1080-height))
        y=128+row*240
        draw.text((18,y),f'原方案采样 #{index}　({p[0]:.2f}, {p[1]:.2f})',font=font(18),fill='#173a34')
        for col,stage in enumerate((None,*STAGES)):
            image=source.copy()
            if stage:
                curve=curves[stage]
                good=np.flatnonzero(np.isfinite(curve).all(1)&(abs(curve).max(1)<10000))
                for part in np.split(good,np.flatnonzero(np.diff(good)>1)+1):
                    if len(part)>1:cv2.polylines(image,[np.rint(curve[part]*16).astype(np.int32)],False,(235,92,238),1,cv2.LINE_AA,shift=4)
                for point in frame['results'][case][stage]['marks'].get(label,[]):
                    cv2.circle(image,tuple(np.rint(point).astype(int)),3,(238,241,65) if 'circle' in label else (65,153,255),1,cv2.LINE_AA)
            patch=Image.fromarray(cv2.cvtColor(image[y0:y0+height,x0:x0+width],cv2.COLOR_BGR2RGB))
            canvas.paste(patch.resize((480,184),Image.Resampling.NEAREST),(18+493*col,y+30))
    canvas.save(out/f'detail_{case}_{fid:05d}.png')


def render(root,out,allow_partial=False):
    cv2.setNumThreads(1)
    out.mkdir(parents=True,exist_ok=True)
    first=np.load(BASE/CASES[0]/'stage2'/CACHE_PATH,allow_pickle=True).item()
    ids=first['frame_ids']
    assert len(ids)==52
    common_global=first['estimate_kwargs']['gb_matching_dict']
    frames={fid:dict(image=Path(os.path.relpath(DATA/'warmup_frames'/f'{fid:05d}.png',out)).as_posix(),
                    global_points=np.asarray(common_global['pts2d'][i]).round(2).tolist(),results={}) for i,fid in enumerate(ids)}
    for f in frames.values():f['global']=f.pop('global_points')
    stages,timings={},{}
    graph_metadata=[]
    for case in CASES:
        stages[case]=[stage for stage in STAGES if (model_folder(root,case,stage)/'model.json').exists()]
        if not allow_partial and stages[case]!=list(STAGES):raise FileNotFoundError((case,stages[case]))
        timing=root/case/'timing.json'
        timings[case]=json.loads(timing.read_text(encoding='utf-8')) if timing.exists() else {}
        for fid in ids:frames[fid]['results'][case]={}
        for stage in stages[case]:
            folder=model_folder(root,case,stage)
            cache,values,pairs=load_result(folder)
            assert ids==cache['frame_ids']
            for key in ('pts2d','kpidx','observation_weights'):
                for a,b in zip(common_global[key],cache['estimate_kwargs']['gb_matching_dict'][key],strict=True):np.testing.assert_array_equal(a,b)
            pair_folder=out/f'pairs_{case}_{stage}'
            render_pair_view(pair_folder,cache,pairs,True)
            pair_html=pair_folder/'sift_pairs.html'
            back=f'../index.html?case={case}&stage={stage}'
            pair_page=pair_html.read_text(encoding='utf-8').replace('href="../index.html"',f'href="{back}"')
            pair_page=pair_page.replace('"../index.html"+(activeFrame!==null?"?frame="+activeFrame:"")',
                                        '"'+back+'"+(activeFrame!==null?"&frame="+activeFrame:"")')
            pair_html.write_text(pair_page,encoding='utf-8')
            graph_metadata.append(dict(case=case,stage=stage,folder=str(folder),pairs=len(pairs),matches=sum(len(p['pts_cur']) for p in pairs)))
            for fid in ids:frames[fid]['results'][case][stage]=values[fid]
    payload=dict(ids=sorted(ids),cases=list(CASES),stages=stages,timings=timings,caseLabels=CASE_LABELS,frames=frames,graphs=graph_metadata)
    blob=json.dumps(payload,separators=(',',':'),allow_nan=False)
    (out/'data.json').write_text(blob,encoding='utf-8')
    (out/'index.html').write_text(HTML.replace('__DATA__',blob.replace('<',r'\u003c')),encoding='utf-8')
    for case in CASES:
        if 'cached' not in stages[case]:continue
        for fid in FOCUS:native_preview(out,payload,case,fid)
        for fid,label in ((8442,'Middle circle'),(52104,'Side line bottom'),(8773,'Side line right'),(151438,'Side line right')):
            detail_preview(root,out,payload,case,fid,label)
    (out/'graph_metadata.json').write_text(json.dumps(graph_metadata,indent=2),encoding='utf-8')
    observation_rows=[]
    for fid,frame in frames.items():
        for case in CASES:
            for stage,result in frame['results'][case].items():
                observation_rows.append(dict(frame=fid,case=case,stage=stage,global_points=len(frame['global']),
                    sift_unique=len(result['siftLegacy'])+len(result['siftExtra']),sift_endpoints=result['siftEndpoints'],
                    sift_full_multiplier_locations=len(result['siftLegacy']),sift_weak_only_locations=len(result['siftExtra']),
                    straight_points=result['straight'],circle_points=result['arc']))
    with (out/'panel_observations.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(observation_rows[0]));writer.writeheader();writer.writerows(observation_rows)
    print('Rendered',sum(map(len,stages.values())),'models × 52 frames',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=RESULTS)
    p.add_argument('--out',type=Path)
    p.add_argument('--allow-partial',action='store_true')
    args=p.parse_args()
    render(args.results,args.out or args.results/'gallery',args.allow_partial)
