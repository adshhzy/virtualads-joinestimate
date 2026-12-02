"""Render the completed isolated runtime A/B audit as a compact Chinese HTML report.

Only standard-library JSON/text processing is performed. No calibration, GPU,
numerical imports, affinity changes, or source/result modification is involved.
"""
import argparse
from datetime import datetime, timezone
from html import escape
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
from urllib.parse import unquote, urlsplit

ROOT=Path('D:/work_data/virtualAds_data/runtime_optimization')
CASES={'raw_original':'正常初值组','mount_plus':'机位正向扰动组'}
MODULES=(('stage1_solve_seconds','阶段1：全局点 + SIFT'),
         ('detection_wall_seconds','白线检测与采样，含读取'),
         ('stage2_solve_seconds','阶段2：加入白线联合估计'),
         ('other_pipeline_seconds','其余准备与写入'),
         ('total_wall_seconds','两阶段完整墙钟'))
COLORS=('#4c78a8','#e49a54','#64a58c','#b3bec9')
LABELS={'Side line bottom':'近侧边线','Side line top':'远侧边线',
        'Side line left':'左球门线','Side line right':'右球门线',
        'Big rect. left main':'左禁区前沿','Big rect. right main':'右禁区前沿',
        'Big rect. left bottom':'左禁区下边','Big rect. right bottom':'右禁区下边',
        'Middle line':'中线','Middle circle':'中圈','Circle left':'左禁区弧','Circle right':'右禁区弧'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def e(value):
    return escape(str(value),quote=True)


def number(value,places=3,signed=False):
    if value is None:return '—'
    if isinstance(value,int):return f'{value:,}'
    if value and abs(value)<10**(-places):return f'{value:+.2e}' if signed else f'{value:.2e}'
    return f'{value:+.{places}f}' if signed else f'{value:.{places}f}'


def reduction(before,after):
    return 100*(before-after)/before if before else 0.


def table(headers,rows,cls=''):
    return f'<div class="scroll"><table class="{cls}"><thead><tr>'+''.join(f'<th>{h}</th>' for h in headers)+\
           '</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{cell}</td>' for cell in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def normalized_times(value):
    value=dict(value)
    value['other_pipeline_seconds']=value['total_wall_seconds']-sum(value[name] for name,_ in MODULES[:3])
    return value


def paired_value(a,b,places=3):
    return f'{number(a,places)} → {number(b,places)} <span class="delta">Δ {number(b-a,places,True)}</span>'


def numeric_diff(a,b):
    if isinstance(a,dict) and isinstance(b,dict):
        if a.keys()!=b.keys():return None
        values=[numeric_diff(a[k],b[k]) for k in a]
    elif isinstance(a,list) and isinstance(b,list):
        if len(a)!=len(b):return None
        values=[numeric_diff(x,y) for x,y in zip(a,b)]
    elif isinstance(a,(int,float)) and isinstance(b,(int,float)):
        return abs(b-a)
    else:return 0. if a==b else None
    return None if any(x is None for x in values) else max(values,default=0.)


def build(root):
    comparison=read(root/'comparison.json')
    roi=read(root/'roi_validation/summary.json')
    solver=read(root/'solver_validation/summary.json')
    protocol=read(root/'protocol.json')
    audit=read(root/'protocol_audit.json')
    incident=read(root/'timing_incident.json')
    tests=read(root/'tests.json')
    delivery=read(root/'delivery_qa.json')
    # Missing outputs fail clearly: a partial benchmark must not look complete.
    for case in CASES:
        comparison['cases'][case]['stages']['stage2']['pixel_metrics_on_common_sample_sets']
    times={case:{v:normalized_times(t) for v,t in comparison['cases'][case]['timings'].items()} for case in CASES}
    maximum=max(t['total_wall_seconds'] for variants in times.values() for t in variants.values())
    cards=[];bars=[];timing_rows=[]
    for case,label in CASES.items():
        a,b=(times[case][v] for v in ('baseline','optimized'))
        cards.append(f'<article><p>{e(label)} · 全部52帧</p><strong>{a["total_wall_seconds"]:.2f} → {b["total_wall_seconds"]:.2f}<small> s</small></strong>'
                     f'<p>耗时减少 <b>{reduction(a["total_wall_seconds"],b["total_wall_seconds"]):.1f}%</b> · {a["total_wall_seconds"]/b["total_wall_seconds"]:.2f}×</p></article>')
        chart=[]
        for variant,name in (('baseline','原实现'),('optimized','优化后')):
            t=times[case][variant]
            segments=''.join(f'<span style="width:{100*t[key]/maximum:.6f}%;background:{color}" title="{e(module)}：{t[key]:.6f}秒"></span>'
                             for (key,module),color in zip(MODULES[:4],COLORS))
            chart.append(f'<div class="barrow"><span>{name}</span><div class="track">{segments}</div><b>{t["total_wall_seconds"]:.2f}s</b></div>')
        bars.append(f'<div class="chart"><h3>{e(label)}</h3>'+''.join(chart)+'</div>')
        for key,module in MODULES:
            timing_rows.append([e(label),e(module),number(a[key]),number(b[key]),f'{reduction(a[key],b[key]):.1f}%'])
        timing_rows.append([e(label),'其中检测函数调用（已包含）',number(a['detection_seconds']),number(b['detection_seconds']),f'{reduction(a["detection_seconds"],b["detection_seconds"]):.1f}%'])
        timing_rows.append([e(label),'进程墙钟，另含导入与审计',number(a.get('subprocess_wall_seconds')),number(b.get('subprocess_wall_seconds')),
                            f'{reduction(a["subprocess_wall_seconds"],b["subprocess_wall_seconds"]):.1f}%' if 'subprocess_wall_seconds' in a and 'subprocess_wall_seconds' in b else '—'])

    model_rows=[];param_rows=[];equivalence_rows=[];metric_rows=[];focus_rows=[]
    all_parameter_differences=[];cost_differences=[];all_pixel_differences=[];blocks_exact=True
    metrics={}
    for case,label in CASES.items():
        data=comparison['cases'][case]
        for stage,name in (('stage1','阶段1'),('stage2','阶段2')):
            part=data['stages'][stage];a,b=(part['models'][v] for v in ('baseline','optimized'))
            cost_differences.append(abs(b['cost']-a['cost']))
            blocks_exact=blocks_exact and a['block_costs']==b['block_costs']
            model_rows.append([e(label),name,paired_value(a['cost'],b['cost'],6),
                               f'{a["nfev"]}/{a["njev"]} → {b["nfev"]}/{b["njev"]}',
                               f'{a["residual_calls"]} → {b["residual_calls"]}',
                               ' / '.join(str(a['observations'][k]) for k in ('global_points','sift_matches','line_points'))+' → '+
                               ' / '.join(str(b['observations'][k]) for k in ('global_points','sift_matches','line_points'))])
        final=data['stages']['stage2'];delta=final['parameter_change']
        all_parameter_differences.extend(abs(delta[k]) for k in ('length_m','width_m','center_shift_m','focal_max_abs_percent','k1_max_abs'))
        all_parameter_differences.extend(abs(x) for x in delta['tripod_xyz_m_and_roll_deg'])
        all_parameter_differences.extend(abs(x) for x in delta['camera_fovy_pan_tilt_max_abs_deg'])
        all_parameter_differences.extend(abs(x) for row in delta['polynomial_delta'] for x in row)
        param_rows.append([e(label),number(delta['length_m'],6,True),number(delta['width_m'],6,True),number(delta['center_shift_m'],6),
                           number(delta['tripod_xyz_m_and_roll_deg'][3],6,True),number(delta['focal_max_abs_percent'],6),number(delta['k1_max_abs'],6)])
        baseline_metrics=final['pixel_metrics_on_common_sample_sets']['baseline_samples']
        metrics[case]=baseline_metrics
        pixel_delta=numeric_diff(baseline_metrics['baseline'],baseline_metrics['optimized'])
        second_delta=numeric_diff(*[final['pixel_metrics_on_common_sample_sets']['optimized_samples'][v] for v in ('baseline','optimized')])
        all_pixel_differences.extend([pixel_delta,second_delta])
        equivalence_rows.append([e(label),str(data['stages']['stage1']['complete_initial_state']['exact']),
                                 str(final['sampling']['exact']),str(final['sampling']['mismatch_count']),
                                 number(final['sampling']['max_numeric_abs_delta'],6),number(pixel_delta,6)])
        for key,text in (('global_points','全局关键点'),('sift','SIFT双向转移'),('all_markings','全部白线/弧线')):
            x,y=(baseline_metrics[v][key] for v in ('baseline','optimized'))
            metric_rows.append([e(label),text,str(x['n']),paired_value(x.get('mean_px'),y.get('mean_px'),6),
                                paired_value(x.get('p90_px'),y.get('p90_px'),6)])
        for fid,mark in ((39934,'Side line bottom'),(52006,'Side line bottom'),(52038,'Side line bottom'),
                         (52055,'Side line bottom'),(52104,'Side line bottom'),(8442,'Middle circle'),(151438,'Middle circle')):
            values=[]
            for variant in ('baseline','optimized'):
                values.append(next((r for r in baseline_metrics[variant]['per_frame_markings'] if r['frame_id']==fid and r['label']==mark),None))
            if all(values):
                focus_rows.append([e(label),f'{fid:05d} · {e(LABELS.get(mark,mark))}',str(values[0]['n']),
                                   paired_value(values[0]['mean_px'],values[1]['mean_px'],6)])

    markings=sorted(set().union(*(set(m['baseline']['markings']) for m in metrics.values())))
    marking_rows=[]
    for mark in markings:
        row=[e(LABELS.get(mark,mark))+f'<small>{e(mark)}</small>']
        for case in CASES:
            values=[metrics[case][v]['markings'].get(mark) for v in ('baseline','optimized')]
            row.append(paired_value(values[0]['mean_px'],values[1]['mean_px'],6)+f' <small>n={values[0]["n"]}</small>' if all(values) else '—')
        marking_rows.append(row)
    block_rows=[]
    for case,label in CASES.items():
        for stage,text in (('stage1','阶段1'),('stage2','阶段2')):
            models=comparison['cases'][case]['stages'][stage]['models']
            for block,name in (('global','全局点'),('local','SIFT'),('straight','直线'),('arc','圆弧'),('roll','roll先验')):
                a,b=(models[v]['block_costs'].get(block,0.) for v in ('baseline','optimized'))
                block_rows.append([e(label),text,name,number(a,6),number(b,6),number(b-a,6,True)])
    validations=[state for item in solver['results'] for state in item['validations']]
    residual_exact=all(x['residual_exact_equal'] for x in validations)
    jacobian_exact=all(x['jacobian_exact_equal'] for x in validations)
    solver_rows=[]
    for item in solver['results']:
        bench=item['final_state_benchmark']
        solver_rows.append([e(CASES[item['case']]),'阶段1' if item['stage']=='stage1' else '阶段2',
                            number(1000*bench['original_median_s']),number(1000*bench['optimized_median_s']),
                            f'{100*bench["time_reduction_fraction"]:.1f}%',
                            f'{bench["original_parse_calls"]} → {bench["optimized_parse_calls"]}'])

    exact_parameters=max(all_parameter_differences,default=0.)==0
    exact_costs=max(cost_differences,default=0.)==0 and blocks_exact
    exact_pixels=all(x==0 for x in all_pixel_differences)
    equal=exact_parameters and exact_costs and exact_pixels and comparison['all_sampling_identical']
    lead='本次只加速计算。两组全部52帧的最终参数、实际采样、能量及像素误差均保持完全相同。' if equal else \
         '已完成两组全部52帧的独立A/B重跑；下方同时报告计算耗时和数值差异，避免用耗时改善代替精度核对。'
    checks=[('完整协议',comparison['all_protocols_identical']),('全部采样字段',comparison['all_sampling_identical']),
            ('最终参数',exact_parameters),('各阶段总能量',exact_costs),('共同观测像素指标',exact_pixels),
            (f'原数据/旧结果 {comparison["protected"]["files_checked"]} 项哈希',comparison['protected']['unchanged'])]
    badges=''.join(f'<span class="badge {"pass" if passed else "review"}">{e(name)}：{"一致" if passed else "有差异"}</span>' for name,passed in checks)
    legend=''.join(f'<span><i style="background:{color}"></i>{e(label)}</span>' for (_,label),color in zip(MODULES[:4],COLORS))
    competing_archive=root/'baseline/mount_plus_contended'
    archive_link='<a href="baseline/mount_plus_contended/timing.json">受竞争旧运行</a>' if competing_archive.is_dir() else '受竞争旧运行归档'
    page=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>52帧计算优化：独立A/B报告</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f3f5f7;color:#203344;font:16px/1.7 "Segoe UI","Microsoft YaHei",sans-serif}}
main{{max-width:1180px;margin:auto;padding:34px 24px 60px}}h1{{font-size:32px;line-height:1.3}}h2{{font-size:23px;margin-top:38px}}h3{{font-size:17px;margin:0 0 8px}}
p{{margin:12px 0}}a{{color:#126b91}}.lead{{font-size:20px;max-width:1000px}}nav{{display:flex;flex-wrap:wrap;gap:18px;margin:20px 0}}.cards{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}
article,.chart{{background:white;padding:18px 22px;border:1px solid #dce3e8;border-radius:8px}}article strong{{font-size:31px;line-height:1.2}}article p{{margin:4px 0}}small{{font-size:12px;color:#617484}}td small{{display:block}}
.badges{{display:flex;flex-wrap:wrap;gap:8px;margin:20px 0}}.badge{{padding:5px 10px;border-radius:4px;font-size:13px}}.pass{{background:#dfede5;color:#245d40}}.review{{background:#ffebc9;color:#835000}}
.legend{{display:flex;flex-wrap:wrap;gap:16px;font-size:13px;margin:15px 0}}.legend i{{display:inline-block;width:12px;height:12px;margin-right:5px}}.chart{{margin:13px 0}}.barrow{{display:grid;grid-template-columns:64px 1fr 75px;gap:10px;align-items:center;margin:9px 0;font-size:14px}}.track{{height:25px;display:flex;background:#f3f5f7}}.track span{{display:block;height:100%}}.barrow b{{text-align:right;font-variant-numeric:tabular-nums}}
.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;background:white;font-size:14px}}th,td{{padding:9px 12px;border-bottom:1px solid #e0e6eb;text-align:left;vertical-align:top}}th{{background:#e2eaf0;white-space:nowrap}}td:not(:first-child){{font-variant-numeric:tabular-nums}}.delta{{display:block;color:#617484;font-size:12px}}.note{{padding:13px 17px;background:#e5edf4;border-left:4px solid #5c829e}}.small{{font-size:13px;color:#617484}}details{{margin-top:20px}}summary{{cursor:pointer;font-weight:600}}code{{font-size:.9em;overflow-wrap:anywhere}}@media(max-width:720px){{main{{padding:20px 12px}}.cards{{grid-template-columns:1fr}}article strong{{font-size:27px}}h1{{font-size:27px}}.barrow{{grid-template-columns:55px 1fr 65px}}}}
</style></head><body><main><h1>52帧计算优化：独立A/B报告</h1>
<p class="lead">{lead}</p><nav><a href="#time">模块耗时</a><a href="#equal">数值等价</a><a href="#changes">修改与测试</a><a href="comparison.json">完整比较JSON</a><a href="comparison.csv">CSV</a><a href="../joint_refine_result_cached_sift/gallery/index.html">原完整52帧图库</a></nav>
<div class="cards">{''.join(cards)}</div><div class="badges">{badges}</div>
<p class="note">匹配图复用同一份缓存SIFT <a href="../joint_refine_result_cached_sift/matching/hybrid/h10.npy">h10.npy</a>，本轮没有重新匹配、提取特征或测量匹配耗时；下表不含历史匹配时间 {protocol['matching']['historical_wall_seconds']:.2f} 秒。共享场长、场宽、PTZ、畸变曲线、权重、检测配置、边界及停止条件均按原协议保留。</p>
<h2 id="time">每模块实测耗时</h2><p>同一逻辑CPU24，数值库/OpenCV/PyTorch均为1线程，NumPy 2.2.6。各方案各初值完整运行一次，顺序执行；以下为本轮实测，非微基准推算。</p>
<div class="legend">{legend}</div>{''.join(bars)}
{table(['初值组','模块','原实现 / s','优化后 / s','耗时减少'],timing_rows)}
<p class="small">条形图统一时间尺度；检测函数调用已包含在检测与采样墙钟中，不重复相加。其余准备与写入为完整墙钟减去三个主阶段。完整墙钟不含Python导入、后置审计、评分和图库渲染；进程墙钟另列。单次A/B尚不提供重复运行置信区间。</p>
<h2 id="equal">结果和采样是否改变</h2>
<p>独立交付复核覆盖两组的阶段1/阶段2：每份输出的18个NPZ数组及52帧相机数据均逐元素一致，模型统计也一致。当前生产文件仍匹配已验证的优化快照：{delivery['production_matches_validated_snapshot']}。<a href="delivery_qa.json">交付复核明细</a></p>
{table(['组别','完整初值数组一致','全部采样逐元素一致','差异字段数','采样最大差','共同像素指标最大差'],equivalence_rows)}
<p>比较所有标线的点坐标、支撑点、置信度和独立支撑权重等全部缓存字段。两套相机分别在同一原采样集和同一优化后采样集评分；以下展示原采样集，完整JSON同时保留两个集合。</p>
{table(['组别','阶段','总能量：原 → 新','nfev/njev','残差调用次数','全局点 / SIFT对应 / 线点'],model_rows)}
<details><summary>实际优化能量分块</summary><p class="small">这里是带权残差的平方和能量，不等同于像素误差。</p>
{table(['组别','阶段','能量块','原实现','优化后','Δ'],block_rows)}</details>
<h3>关键参数变化（优化后 − 原实现）</h3>
{table(['组别','场长Δ / m','场宽Δ / m','机位位移 / m','roll Δ / °','焦距最大Δ / %','每帧k1最大Δ'],param_rows)}
<h3>全局点、SIFT及所有标线的像素误差</h3>
{table(['组别','指标','数量','均值 / px：原 → 新','P90 / px：原 → 新'],metric_rows)}
{table(['标线/圆弧，均值px','正常初值组：原 → 新','机位扰动组：原 → 新'],marking_rows)}
<details><summary>重点帧近侧边线及中圈</summary>{table(['组别','帧与标线','采样数','均值 / px：原 → 新'],focus_rows)}</details>
<p class="small">像素指标不带优化倍率。SIFT为旋转相机间双向转移距离的均值，直线为含畸变投影支撑线的精确法向距离，圆弧为图像法向距离。这些是固定观测上的一致性指标；计算加速本身不会改善原有白线偏差。</p>
<h2 id="changes">两处计算修改与验证</h2>
<p><b>旋转ROI：</b><a href="optimized/run_record/soccer_lsd.py">soccer_lsd.py:465 · crop_rotated_rect</a> 缩小中间仿射输出区域，保留原全局坐标、旋转矩阵、BORDER_REFLECT和getRectSubPix的两次插值。128列对齐和保护区保留当前OpenCV的像素结果。没有改检测阈值或采样规则。</p>
<p>固定相机的独立验证覆盖 {roi['frames']} 帧、{roi['real_rois']:,} 个真实ROI、{roi['real_roi_pixels']:,} 个RGB像素：ROI逐像素一致={roi['all_roi_pixels_exact']}，{roi['constraint_points']} 个最终约束点及支撑字段一致={roi['all_observations_exact']}，最大差={roi['max_pixel_difference']}。永久回归测试 {roi['permanent_regression_tests_passed']} 项通过。
<a href="roi_validation/summary.json">验证JSON</a> · <a href="roi_validation/findings.txt">实现说明</a> · <a href="roi_validation/source/tests/test_rotated_crop.py">回归测试</a> · <a href="roi_validation/source/analysis/validate_roi_crop.py">重放脚本</a></p>
<p><b>单次残差内相机复用：</b><a href="optimized/run_record/utils.py">utils.py:1279 · loss_func_offline</a> 每次残差计算为52帧分别解析一次相机，供全局点、SIFT边及标线复用；下一次参数状态重新建缓存。没有跨迭代复用旧相机，没有改残差顺序、能量权重或求解器。</p>
<p>独立验证涵盖两组、两阶段、每阶段4个状态，共 {len(validations)} 个状态：全部带权残差逐元素一致={residual_exact}，稀疏有限差分Jacobian全部存储元素一致={jacobian_exact}。
<a href="solver_validation/summary.json">验证JSON</a> · <a href="solver_validation/loss_func_offline.diff">实际修改diff</a></p>
{table(['组别','阶段','单次残差原中位数 / ms','优化后 / ms','耗时减少','parse_params调用次数'],solver_rows)}
<p class="small">上表为交替顺序、每项15对的独立残差微基准；只用于解释加速来源，完整估计耗时以上方真实A/B为准。</p>
<p>完整unittest回归检查：{tests['tests']} 项，失败 {tests['failures']}、错误 {tests['errors']}，状态 <code>{e(tests['status'])}</code>。<a href="tests.json">测试记录</a></p>
<h2>协议、旧结果和计时审计</h2>
<p>baseline 从原cached_sift的run_record复制，optimized从修改后的源码复制。每次子进程仅从对应快照导入，核心计算源仅utils.py和soccer_lsd.py改变；两套旧输入/结果保护哈希最终检查：{comparison['protected']['files_checked']} 项，未改变={comparison['protected']['unchanged']}。</p>
<p>一次导入探针曾在 {e(incident['observed_window_local'][0])} 至 {e(incident['observed_window_local'][1])} 与旧机位扰动组竞争CPU24。该次运行已保留为 {archive_link}，不纳入本报告；这里使用随后顺序完成的干净重跑。<a href="timing_incident.json">事件记录</a></p>
<p>审计状态：<code>{e(audit['audit_status'])}</code>。<a href="protocol_audit.json">独立协议审计</a> · <a href="protocol.json">固定协议</a> · <a href="protected_sha256.json">原文件哈希</a> · <a href="baseline/plan.json">baseline快照</a> · <a href="optimized/plan.json">optimized快照</a> · <a href="run_runtime_optimization.py">重放运行器</a></p>
<p class="small">报告生成：{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}。保留原完整图库；结果一致时无需重新渲染同一批图像。</p>
</main></body></html>'''
    roi_source = 'roi_validation/source/analysis/performance/validate_roi_crop.py'
    if (root / roi_source).is_file():
        page = page.replace('roi_validation/source/analysis/validate_roi_crop.py', roi_source)
    crop_test = 'roi_validation/source/tests/detection/test_rotated_crop.py'
    if (root / crop_test).is_file():
        page = page.replace('roi_validation/source/tests/test_rotated_crop.py', crop_test)
    target=root/'index.html'
    target.write_text(page,encoding='utf-8')
    script_copy=root/'report_runtime_optimization.py'
    if Path(__file__).resolve()!=script_copy.resolve():shutil.copyfile(__file__,script_copy)
    class Links(HTMLParser):
        def __init__(self):super().__init__();self.hrefs=[];self.ids=set()
        def handle_starttag(self,tag,attrs):
            attributes=dict(attrs)
            if 'id' in attributes:self.ids.add(attributes['id'])
            if tag=='a' and 'href' in attributes:self.hrefs.append(attributes['href'])
    links=Links();links.feed(page);broken=[]
    for href in links.hrefs:
        url=urlsplit(href)
        if url.scheme:continue
        if url.path and not (root/unquote(url.path)).exists():broken.append(href)
        if not url.path and url.fragment and url.fragment not in links.ids:broken.append(href)
    qa=dict(report=str(target),cases=list(CASES),parameters_exact=exact_parameters,costs_exact=exact_costs,
            pixel_metrics_exact=exact_pixels,sampling_exact=comparison['all_sampling_identical'],
            protocol_exact=comparison['all_protocols_identical'],protected=comparison['protected'],
            reports_matching_reused=True,contended_timing_excluded=True,
            roi_pixels_exact=roi['all_roi_pixels_exact'],roi_observations_exact=roi['all_observations_exact'],
            residual_states=len(validations),residuals_exact=residual_exact,jacobians_exact=jacobian_exact,
            unittest_tests=tests['tests'],unittest_status=tests['status'],
            delivery_qa=delivery['status'],
            local_links_checked=len(links.hrefs),broken_local_links=broken)
    (root/'report_qa.json').write_text(json.dumps(qa,indent=2),encoding='utf-8')
    print(json.dumps(qa,indent=2))
    if broken:raise AssertionError(f'Broken report links: {broken}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT)
    build(parser.parse_args().out.resolve())
