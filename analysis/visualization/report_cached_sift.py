"""Present the cache-only matching and complete two-stage calibration comparison."""
from pathlib import Path
import csv
import json

ROOT=Path('D:/work_data/virtualAds_data/joint_refine_result_cached_sift')
with (ROOT/'stage_summary.csv').open(encoding='utf-8-sig',newline='') as stream:
    rows={(r['case'],r['stage']):r for r in csv.DictReader(stream)}
CASES={'raw_original':'正常初值组','mount_plus':'机位正向扰动组'}
matching=json.loads((ROOT/'matching_audit.json').read_text(encoding='utf-8'))
parameters=json.loads((ROOT/'parameter_changes.json').read_text(encoding='utf-8'))


def table(fields):
    body=[]
    for key,label in fields:
        values=''.join(f"<td>{float(rows[c,'baseline'][key]):.3f} → {float(rows[c,'cached_sift'][key]):.3f}</td>" for c in CASES)
        body.append(f'<tr><td>{label}</td>{values}</tr>')
    return '<table><tr><th>指标，原图px</th><th>正常组：原二阶段 → 仅缓存</th><th>机位扰动组：原二阶段 → 仅缓存</th></tr>'+''.join(body)+'</table>'


main_table=table([('near39934','39934近侧'),('near_52006','52006近侧，旧固定位置'),('near_52038','52038近侧，旧固定位置'),
                  ('near_52055','52055近侧，旧固定位置'),('near_52104','52104近侧，旧固定位置'),('near52','四52xxx旧固定位置等帧均值'),
                  ('circle_8442','08442中圈底弧'),('circle_39934','39934中圈'),('circle_151438','151438中圈'),
                  ('Side line left','左球门线'),('Side line right','右球门线'),('Big rect. left main','左禁区前沿'),
                  ('Big rect. right main','右禁区前沿'),('left_box','左禁区下边'),('right_box','右禁区下边'),('all_common_markings_px','931共同标线位置')])
paint_table=table([('right_goal_strict_photo','右球门17个严格漆心'),('near_photo_52006','52006跨图严格漆心'),
                   ('near_photo_52038','52038跨图严格漆心'),('near_photo_52055','52055跨图严格漆心'),('near_photo_52104','52104跨图严格漆心'),
                   ('global_px','全局点823个'),('global_network_px','未重定位网络点786个'),('global_reviewed_px','重定位交点37个')])
sift_table=table([('sift_px','原15,926条固定SIFT'),('sift_full_weight_px','原全倍率1匹配'),('sift_supplemental_px','原补充倍率0.1匹配'),
                  ('sift_shared_matches_px','共同11,669条对应'),('sift_original_only_px','旧独有4,257条'),
                  ('sift_cached_only_px','新独有3,647条'),('sift_candidate_graph_px','新图15,316条，在两套相机上共同评分')])
ma,mb=matching['original_hybrid'],matching['cached_hybrid']
match_rows=[]
for key,label in [('edges','匹配帧对'),('matches','匹配对应'),('partial_edges','部分重叠帧对'),('partial_matches','部分重叠匹配'),
                  ('above5deg_edges','光轴夹角>5°帧对'),('median_cells_8x6','每帧匹配覆盖格中位数'),
                  ('frames_with_outer_endpoints','含外围匹配的帧数')]:
    match_rows.append(f'<tr><td>{label}</td><td>{ma[key]}</td><td>{mb[key]}</td></tr>')
match_rows.append(f"<tr><td>外围去重端点比例</td><td>{100*ma['outer_unique_fraction']:.2f}%</td><td>{100*mb['outer_unique_fraction']:.2f}%</td></tr>")
param_rows=[]; time_rows=[]
mt=json.loads((ROOT/'matching/timing.json').read_text())
for case,label in CASES.items():
    p=parameters[case]
    c=rows[case,'cached_sift']
    param_rows.append(f"<tr><td>{label}</td><td>{float(c['length_m']):.6f} × {float(c['width_m']):.6f}</td>"
                      f"<td>{100*p['length_delta_m']:+.3f} / {100*p['width_delta_m']:+.3f}cm</td>"
                      f"<td>{100*p['center_shift_m']:.3f}cm</td><td>{p['focal_delta_max_abs_percent']:.4f}%</td>"
                      f"<td>{p['roll_delta_deg']:+.5f}°</td><td>{p['actual_k1_max_abs_delta']:.5f}</td></tr>")
    t=json.loads((ROOT/case/'timing.json').read_text())
    old=json.loads((ROOT.parent/'joint_refine_result_two_stage'/case/'timing.json').read_text())
    time_rows.append(f"<tr><td>{label}</td><td>{t['stage1_solve_seconds']:.2f}</td><td>{t['detection_seconds']:.2f}</td>"
                     f"<td>{t['stage2_solve_seconds']:.2f}</td><td>{old['total_wall_seconds']:.2f} → {t['total_wall_seconds']:.2f}</td>"
                     f"<td>{t['end_to_end_with_matching_wall_seconds']:.2f}</td></tr>")

page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>仅原缓存SIFT：52帧对照</title><style>
body{margin:0;background:#f2f5f0;color:#203e37;font:17px/1.75 "Segoe UI","Microsoft YaHei",sans-serif}main{max-width:1200px;margin:auto;padding:36px 24px 70px}
h1{font-size:34px;line-height:1.3}h2{font-size:25px;margin-top:40px}a{color:#086e7a}table{width:100%;border-collapse:collapse;background:white;font-size:15px}
th,td{border-bottom:1px solid #dce4dc;padding:10px 13px;text-align:left}th{background:#dce9e0}.lead{font-size:20px}.note{padding:15px 20px;background:#dfebe2;border-left:4px solid #168475}
nav{display:flex;gap:18px;flex-wrap:wrap}img{width:100%;height:auto;border-radius:5px}figure{margin:25px 0}figcaption,.small{font-size:14px;color:#526a5e}li{margin:12px 0}code{font-size:.9em}
</style><main><h1>仅原缓存SIFT：52帧端到端对照</h1>
<p class="lead">已禁止新增特征提取，仅用原NPY中的缓存点重新匹配，并完成两组全部52帧的两阶段估计。匹配覆盖与连通性基本保住，最终标定整体接近原方案，但未观察到精度提升，少数白线和固定SIFT误差小幅增加。</p>
<nav><a href="gallery/index.html">52帧完整对照与各自匹配图</a><a href="#matching">匹配变化</a><a href="#metrics">线误差</a><a href="#sift">共同SIFT评分</a><a href="#time">耗时</a><a href="comparison.csv">完整CSV</a></nav>
<p class="note">旧二阶段结果未覆盖。本实验采用原共享L/W和PTZ模型、166参数、相同全局点及37个重定位交点权重。网络点降权、鲁棒损失和云台轴倾斜均未加入。</p>

<h2>对照只改变了什么</h2>
<ol><li>仍跳过旧local_features_mask的中心限制，并重新检查描述子有效性、人物bbox、转播图形和球场区域。</li>
<li>沿用8×6空间网格及每格最多30个缓存候选，保留原方案中的36,653个缓存候选。关闭之后的OpenCV SIFT新增提取分支，原方案17,849个新提取候选不再出现。这里的cap30是为保持纯开关对照；没有把此前审计的全部40,520个有效去重点都直接送进匹配器。</li>
<li>相同425个候选帧对、LightGlue、几何门限、MAGSAC、两端空间均衡和连接图选择规则。基础7,431条匹配保持原坐标和倍率1；新增缓存对应仍用残差倍率0.1。</li>
<li>把新匹配图安装到相同初始缓存，重新执行第一阶段、52帧白线检测采样、第二阶段。新图改变了第一阶段相机，因此最终采样也会变化。这是完整流程影响，不是冻结白线的单项残差实验。</li></ol>
<p>运行时将<code>cv2.SIFT_create</code>替换为一旦调用就报错的守卫，整个匹配成功完成；所有候选匹配端点到原NPY缓存坐标的最近距离均为0，native标志为0，已知人物/转播遮罩命中为0。<a href="independent_checks/audit.json">独立审计</a></p>

<h2 id="matching">匹配图变化</h2>
<table><tr><th>指标</th><th>原方案，含新提取</th><th>仅缓存</th></tr>MATCH_ROWS</table>
<p>混合图匹配数减少610条，约3.8%；两套图仍为单一52帧连通分量，所有帧仍有外围匹配。旧方案的空间子图225帧对/9,630匹配，缓存子图为219帧对/9,379匹配。仅缓存方案能够维持跨部分重叠画面的联系。</p>
<p>新旧图共同11,669条对应，旧独有4,257条，新独有3,647条；移除候选特征后，LightGlue配对及图选择也会变化，因此不是从旧图简单删掉610条。7,431条倍率1对应及所有共同对应的倍率已逐条确认相同。<a href="matching_audit.json">连接、遮罩、来源和权重检查</a></p>

<h2 id="metrics">全部52帧的固定位置评价</h2>
MAIN_TABLE
<p>正常组931个共同标线位置由3.010到3.021px，扰动组由3.007到3.023px，整体变化很小。39934、右球门线、52104及左禁区下边略退，08442基本不变。</p>
<h2>跨图真实漆心与全局点</h2>
PAINT_TABLE
<p>四52xxx旧少数冻结位置的均值虽然下降，但跨图严格漆心没有整体改善。52038、52055和52104略升，不能把少数位置的改善推广到整条近侧线。右球门17处真实漆心也略升。</p>
<p>全局点来自网络或图像重定位，误差上升/下降仅作为辅助指标。新旧两组全局输入及逐点倍率完全相同，当前没有实施针对网络波动的新权重方案。</p>

<h2 id="sift">SIFT使用共同坐标集合评分</h2>
SIFT_TABLE
<p>原15,926条固定SIFT的误差增加约0.035–0.037px，共同对应也略增。新图在原相机上本来就有较低均值，因此不能拿候选自图约2.62与原图约2.65直接比较，声称标定更准。表中的每一行都在两套相机上使用同一对应集合。</p>
<p>原匹配倍率1、补充倍率0.1仍被保留，平方倍率总量只下降约0.081%。原中心匹配仍承担大部分名义权重，因此本轮结论限定在当前低倍率补充配置；不能推断所有特征预算或权重配置下新增提取都没有作用。</p>

<h2>原图局部与完整可视化</h2>
<figure><a href="gallery/detail_raw_original_52104.png"><img src="gallery/detail_raw_original_52104.png" alt="52104原图和两个方案投影"></a><figcaption>52104近侧线：原图、原二阶段、仅缓存两阶段。每侧绘制各自真正用于优化的采样，图像区域相同，右端残差仍存在。</figcaption></figure>
<figure><a href="gallery/detail_raw_original_08442.png"><img src="gallery/detail_raw_original_08442.png" alt="08442中圈对照"></a><figcaption>08442中圈的投影变化很小，既有下弧残差没有解决。</figcaption></figure>
<p><a href="gallery/index.html">完整图库</a>可切换两个初值组、52帧、并排/叠加及各类图层。保留相机信息、全局点、原/补充匹配端点、实际白线及中圈采样。匹配图已改变，图库每侧使用各自真实图，并提供各自独立帧对查看器。</p>

<h2>关键参数</h2>
<table><tr><th>组别</th><th>最终L×W，m</th><th>ΔL/ΔW</th><th>机位移动</th><th>焦距最大相对变化</th><th>Δroll</th><th>每帧k1最大变化</th></tr>PARAM_ROWS</table>
<p>场长变化约2.07cm，场宽变化约0.66–1.15cm，机位变化约1.5–1.8cm。像素投影整体接近，畸变曲线仍有小幅补偿变化，不能把参数接近当作真实物理标定误差的测量。</p>

<h2 id="time">耗时</h2>
<p>缓存准备、LightGlue匹配、图选择及匹配质量报告合计31.76秒，混合图生成约1.32秒，总计33.10秒。这部分图只生成一次，两组共享。没有重新计时原含补提取的匹配流程，因此不据此报告匹配加速比例。</p>
<table><tr><th>组别</th><th>阶段1 s</th><th>检测调用 s</th><th>阶段2 s</th><th>两阶段完整墙钟：旧→新 s</th><th>新匹配+两阶段墙钟 s</th></tr>TIME_ROWS</table>
<p>数值库单线程，两组分核运行，各一次。最后一列为同一份匹配时间加该组两阶段时间，不应把两组最后一列再相加当作总墙钟。计时不含开发、评分和可视化。检测和求解时间有波动，本轮未显示统一的标定加速。</p>

<h2>本轮结论</h2>
<p class="note">原缓存足以构建连接完整、覆盖较广的匹配图。新增提取对当前结果的边际作用较小；关闭它后标定整体接近，存在小幅退化和局部取舍，未见精度提升。保留仅缓存实验结果，并继续保留原二阶段基准。</p>
<p>后续不补提取的匹配可使用<code>match_spatial_frames.py --no-supplement</code>。完整重放脚本为<a href="run_record/analysis/run_cached_sift.py">run_cached_sift.py</a>，匹配输出为<a href="matching/hybrid/h10.npy">本次h10.npy</a>。原NPY及原二阶段结果均未更改。</p>
<p><a href="plan.json">协议与哈希</a> · <a href="stage_summary.csv">完整评分</a> · <a href="parameter_changes.json">参数明细</a> · <a href="score_details.json">分组评价</a> · <a href="evaluation_qa.json">评分检查</a> · <a href="gallery/qa.json">图库检查</a> · <a href="independent_checks/protocol_review.json">对照范围</a></p>
</main></html>'''
for key,value in [('MAIN_TABLE',main_table),('PAINT_TABLE',paint_table),('SIFT_TABLE',sift_table),
                  ('MATCH_ROWS',''.join(match_rows)),('PARAM_ROWS',''.join(param_rows)),('TIME_ROWS',''.join(time_rows))]:
    page=page.replace(key,value)
source_link = 'run_record/analysis/matching/run_cached_sift.py'
if (ROOT / source_link).is_file():
    page = page.replace('run_record/analysis/run_cached_sift.py', source_link)
(ROOT/'index.html').write_text(page,encoding='utf-8')
print(ROOT/'index.html')
