"""Publish the measured 52-frame shared-axis comparison without adopting the candidate."""
from pathlib import Path
import csv
import json
import html

ROOT=Path('D:/work_data/virtualAds_data/joint_refine_result_axis_tilt')
with (ROOT/'stage_summary.csv').open(encoding='utf-8-sig',newline='') as stream:
    rows={(r['case'],r['stage']):r for r in csv.DictReader(stream)}
names={'raw_original':'正常初值组','mount_plus':'机位正向扰动组'}


def pairs(field):
    return ''.join(f"<td>{float(rows[c,'stage2'][field]):.3f} → {float(rows[c,'axis_tilt'][field]):.3f}</td>" for c in names)


def table(fields):
    return '<table><tr><th>指标，原图px</th><th>正常组：二阶段 → 轴倾斜</th><th>机位扰动组：二阶段 → 轴倾斜</th></tr>'+''.join(f'<tr><td>{name}</td>{pairs(key)}</tr>' for key,name in fields)+'</table>'


focus=table([('near39934','39934近侧线'),('near_52006','52006近侧线'),('near_52038','52038近侧线'),
             ('near_52055','52055近侧线'),('near_52104','52104近侧线'),('near52','四个52xxx等帧均值'),
             ('circle_8442','08442中圈底弧'),('circle_39934','39934中圈'),('circle_151438','151438中圈'),
             ('Side line left','左球门线，共同参考'),('Side line right','右球门线，共同参考'),
             ('Big rect. left main','左禁区前沿'),('Big rect. right main','右禁区前沿'),
             ('left_box','左禁区下边'),('right_box','右禁区下边'),('all_common_markings_px','全部931个共同标线位置')])
photo=table([('right_goal_strict_photo','右球门线17个严格漆心'),('near_photo_52006','52006跨图严格漆心'),
             ('near_photo_52038','52038跨图严格漆心'),('near_photo_52055','52055跨图严格漆心'),('near_photo_52104','52104跨图严格漆心'),
             ('global_px','全局点823个'),('sift_px','SIFT全部15926条'),('sift_p90_px','SIFT P90'),
             ('sift_full_weight_px','SIFT原全倍率1'),('sift_supplemental_px','SIFT补充倍率0.1')])
parameters=json.loads((ROOT/'parameter_changes.json').read_text(encoding='utf-8'))
param_rows=[]
timing_rows=[]
controls=[]
for case,label in names.items():
    folder=ROOT/case/'axis_tilt'
    m=json.loads((folder/'model.json').read_text(encoding='utf-8'))
    p=parameters[case]
    roll=p['world_orientation_changes']['effective_roll_range_deg']
    a=m['pan_axis_tilt_deg']
    param_rows.append(f"<tr><td>{label}</td><td>[{a[0]:+.5f}, {a[1]:+.5f}]°</td><td>{sum(x*x for x in a)**.5:.5f}°</td>"
                     f"<td>{m['length_m']:.6f} × {m['width_m']:.6f}</td><td>{p['center_shift_m']:.4f}m</td>"
                     f"<td>{roll[0]:+.5f}° ～ {roll[1]:+.5f}°</td></tr>")
    t=json.loads((folder/'timing.json').read_text(encoding='utf-8'))
    bt=json.loads((ROOT/case/'baseline_refit/timing.json').read_text(encoding='utf-8'))
    old=json.loads((Path(m['source_stage2']).parent/'timing.json').read_text(encoding='utf-8'))
    timing_rows.append(f"<tr><td>{label}</td><td>{t['source_stage2_solve_seconds']:.2f}</td><td>{bt['solve_seconds']:.2f}</td>"
                      f"<td>{t['solve_seconds']:.2f}</td><td>{t['wall_seconds']:.2f}</td><td>{m['nfev']}</td>"
                      f"<td>{old['total_wall_seconds']+t['wall_seconds']:.2f}</td></tr>")
    before=float(rows[case,'stage2']['cost'])
    polished=float(rows[case,'baseline_refit']['cost'])
    controls.append(f"<tr><td>{label}</td><td>{before:.6f}</td><td>{polished:.6f}</td><td>{m['cost']:.6f}</td>"
                    f"<td>{100*(before-m['cost'])/before:.4f}%</td></tr>")

page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>52帧共享云台轴倾斜对照</title><style>
body{margin:0;background:#f3f5f1;color:#203b38;font:17px/1.75 "Segoe UI","Microsoft YaHei",sans-serif}main{max-width:1200px;margin:auto;padding:36px 24px 70px}
h1{font-size:33px;line-height:1.35}h2{font-size:25px;margin-top:40px}a{color:#096d77}table{width:100%;border-collapse:collapse;background:white;font-size:15px}
th,td{border-bottom:1px solid #dce5dd;padding:10px 13px;text-align:left}th{background:#dde9e1}.lead{font-size:20px}.note{padding:15px 20px;background:#e1ece4;border-left:4px solid #198174}
.small,figcaption{font-size:14px;color:#50685f}nav{display:flex;gap:18px;flex-wrap:wrap}img{width:100%;height:auto;border-radius:5px}figure{margin:24px 0}li{margin:12px 0}code{font-size:.88em}
</style><main><h1>52帧共享云台轴倾斜对照</h1>
<p class="lead">实验改善了部分近侧边线和SIFT，却加重两侧球门线、左禁区下边，08442中圈也没有改善。两组结论一致，当前保留原二阶段结果，轴倾斜候选不替代基准。</p>
<nav><a href="gallery/index.html">全部52帧完整可视化</a><a href="#lines">线误差</a><a href="#parameters">参数</a><a href="#time">耗时</a><a href="comparison.csv">完整CSV</a><a href="model_checks/final_output_audit.json">独立审计</a></nav>
<p class="note">两组各完成166参数原模型续算及168参数轴倾斜拟合，合计4次52帧优化。全部观测、检测采样、置信度、SIFT倍率和近侧参考权重冻结，未重新检测白线。二阶段原模型、NPZ、frames、缓存及near权重哈希均未改变。</p>

<h2>只改变两个共享机械参数</h2>
<p>以各组二阶段最终参数为初值，保留52帧各自三PTZ、共享机位xyz、共享光轴roll、三次k1(f/H)曲线、共享场长宽。新增两个共享基座倾斜角rx/ry：</p>
<p><code>B = Exp(rotvec([rx, ry, 0]))；Rc2w_new = B × Rc2w_old；C_new = C_old。</code></p>
<p>相当于将原竖直pan轴整体倾斜为B×[0,0,1]。不转动球场、不改变共同光心定义。省去共同偏航角，避免其与所有pan的常数平移重复。两角从0°开始，范围±3°，未增加软先验，两个解均未触边。每次残差求值仍同步更新与当前L/W对应的全局点、直线和圆心。</p>
<p>零角精确复现原始能量。共享光心下，公共B从SIFT相对射线投影中抵消，两个新增参数直接由对地观测约束；SIFT随后通过原有PTZ/镜头共同调整而变化。这次没有额外逐帧roll或机位自由度。</p>

<h2 id="lines">原图同位置误差</h2>
<p>以下是二阶段 → 轴倾斜，单位原图像素。近侧、中圈、禁区下边采用既有冻结漆心，球门线和禁区前沿采用共同固定标线坐标。正常组946点、机位扰动组944点逐项不变，931个共同参考位置对所有状态完全相同。</p>
FOCUS_TABLE
<p>四个52xxx帧的等帧均值下降约6%，39934下降约0.095px，但正常组右球门线增加0.685px、左球门线增加0.800px、左禁区下边增加1.296px。08442仍约8.8px。整体共同标线MAE反而由3.010升到3.169px，不能仅凭近侧平均数采用新模型。</p>

<h2>真实白漆与全局点、SIFT复核</h2>
PHOTO_TABLE
<p>右球门线的恶化也出现在17个清晰白漆中心，不能解释为旧共同参考点没有贴白线。四个52xxx跨图读数支持近侧有所改善；它们与此前少量冻结位置的覆盖不同，不能混用数值。新读数靠近已有采样，属于固定原图复核，不是新建的严格独立留出。</p>
<p>全局点均值略增约0.032px。正常组真实圆/中线交点31/34的66条观测由4.643增到4.796px，圆辅助source-list之外442点由9.594到9.631px，中圈辅助点法向由2.181到2.231px。圆几何没有显示整体改善。</p>
<p>SIFT全体均值约下降1.7%，主要来自补充倍率0.1的点，全倍率1的均值只下降约0.001px。二阶段与候选的全部匹配坐标和倍率均相同。较低SIFT误差仍不能验证场地尺寸或真实机械轴。</p>
<p>既有11个reserve站点也记录了距训练线点、全局点、SIFT及LSD支撑的间隔。保守空间筛查后，正常组仅2处、扰动组仅3处满足全部间隔要求，两组该小子集变化方向不一致。它们不是新一次留出拟合，也不足以证明泛化改善，详见<a href="score_details.json">评分细节</a>。</p>

<h2>原图与实际采样的局部对照</h2>
<figure><a href="gallery/detail_raw_original_52104.png"><img src="gallery/detail_raw_original_52104.png" alt="52104原图及前后投影"></a><figcaption>52104，左为无标记原图，中为二阶段，右为轴倾斜。实际采样完全相同；右端仍有明显残差。</figcaption></figure>
<figure><a href="gallery/detail_raw_original_151438.png"><img src="gallery/detail_raw_original_151438.png" alt="151438右球门线前后投影"></a><figcaption>151438右球门线，两个模型投影仍偏离白漆，轴倾斜未消除该现象。</figcaption></figure>
<figure><a href="gallery/detail_raw_original_08442.png"><img src="gallery/detail_raw_original_08442.png" alt="08442中圈前后投影"></a><figcaption>08442顶弧基本贴合，下弧仍内缩。完整图保留相机参数、GB、SIFT、直线和中圈采样，<a href="gallery/index.html">可切换全部52帧及两个初值组</a>。</figcaption></figure>

<h2 id="parameters">关键参数及其解释</h2>
<table><tr><th>组别</th><th>轴倾斜[rx,ry]</th><th>轴角幅值</th><th>最终L×W，m</th><th>机位移动</th><th>实际world-up roll范围</th></tr>PARAM_ROWS</table>
<p>相对二阶段，正常组场长−1.76cm、场宽+8.57cm；扰动组分别−1.72cm、+8.67cm。机位主要沿y方向移动约15cm，焦距最大相对变化约0.189%。</p>
<p>正常组机械roll由−0.05051°到+0.31149°，扰动组由−0.04970°到+0.33892°。它与基座倾斜发生补偿，不能把这两个变化直接当作画面roll。由真实w2c计算，52104的有效画面roll增量仅约+0.0975°/+0.0985°。新的云台pan/tilt也属于倾斜底座坐标系，应使用真实w2c比较世界姿态。</p>
<p>独立姿态雅可比检查显示，基座Y倾斜与常roll存在明显弱方向，去除各帧pan/tilt后的条件数约58.7。两组收敛接近只能表明数值结果相似，不能把约0.5°解释为云台实测倾斜。<a href="parameter_changes.json">全部参数与逐帧世界姿态变化</a></p>

<h2>总能量为何下降，而球门线变差</h2>
<table><tr><th>组别</th><th>原二阶段cost</th><th>原模型继续迭代</th><th>轴倾斜cost</th><th>相对二阶段下降</th></tr>CONTROL_ROWS</table>
<p>原模型续算只降低约0.036/0.033，关键像素指标几乎不变；新增参数确实产生了区别。正常组检测中圈成本2064.90→1952.14、全局66950.90→66901.09、SIFT29802.81→29721.59、全部直线359.31→327.35。不同类别的成本都下降，仍不代表每条白线、每处位置都改善。</p>
<p>当前普通直线仍用地面米制残差，可靠近侧有额外增强，中圈用像素法向，全局点和SIFT数量及倍率又不同。候选沿原目标改善了较有利的方向，把部分像素误差转移到了球门和禁区下边。总成本下降和平均像素误差上升并不矛盾。</p>
<p>两个解以xtol或ftol+xtol停止，全168维的报告optimality分别约681/266，不能宣称获得全局最优。独立固定其余166变量、只细化新两轴时，额外成本收益仅3.4×10⁻⁶/4.4×10⁻⁷，角度变化在微度量级；因此当前结果不属于新增角度基本未优化的情况。<a href="model_checks/conditional_axis_gradient.json">条件梯度与小步检查</a></p>

<h2 id="time">52帧耗时</h2>
<table><tr><th>组别</th><th>原二阶段优化s</th><th>原模型续算s</th><th>轴倾斜优化s</th><th>候选完整调用墙钟s</th><th>候选nfev</th><th>此前二阶段+候选累计墙钟s</th></tr>TIME_ROWS</table>
<p>均为单次数值库单线程、两个进程分核运行。候选从已经完成的二阶段结果开始，没有重新检测。累计值相加的是已记录执行时长，不含任务间等待、代码开发、评价、可视化，也不包含用于诊断的原模型续算对照。model.json保留了原二阶段历史检测字段，本次新增检测耗时为0，以各候选timing.json为准。</p>

<h2>结论与下一步</h2>
<p class="note">轴倾斜能解释部分近侧方向残差，但没有解释右球门线和08442中圈，也没有形成整体白线精度提升。本轮不采用该候选，原二阶段继续作为基准。</p>
<ol><li>下一步先单独检验最终采样遮挡/支撑筛选与圆辅助全局点语义修正，避免让新增机械参数吸收不可靠的观测偏差。保留真实交点的完整二维残差。</li>
<li>用固定高质量漆心和真实交点，隔离普通直线的残差单位、独立支撑权重与近侧增强。此前像素法向试验混合了权重变化，新的对照应分别检验形式和尺度，并逐条守住左右球门及禁区下边。</li>
<li>若可靠观测仍表现出稳定空间误差，再逐项检验共享主点/低阶zoom主点漂移和受限镜头项。以分区或时间段留出评分选择模型，不继续直接增加自由逐帧roll/机位。</li></ol>
<p><a href="plan.json">实验协议和源哈希</a> · <a href="evaluation_qa.json">评分检查</a> · <a href="gallery/qa.json">可视化检查</a> · <a href="model_checks/independent_geometry_checks.json">几何数值验证</a> · <a href="run_record/analysis/fit_pan_axis_tilt.py">拟合脚本快照</a> · <a href="run_record/pan_axis_tilt.py">模型实现快照</a></p>
<p class="small">候选的真实相机已保存在refined_frames.npy，并在NPZ显式保存pan_axis_tilt_deg。单独用四元tripod调用旧parse_params无法重建候选；后续使用需采用新轴模型或直接读取保存的K/w2c。当前生产默认流程保持原样。</p>
</main></html>'''
for key,value in [('FOCUS_TABLE',focus),('PHOTO_TABLE',photo),('PARAM_ROWS',''.join(param_rows)),
                  ('CONTROL_ROWS',''.join(controls)),('TIME_ROWS',''.join(timing_rows))]:
    page=page.replace(key,value)
for previous in ('analysis/fit_pan_axis_tilt.py', 'pan_axis_tilt.py'):
    current = 'run_record/analysis/geometry/' + Path(previous).name
    if (ROOT / current).is_file():
        page = page.replace('"run_record/' + previous + '"', '"' + current + '"')
(ROOT/'index.html').write_text(page,encoding='utf-8')
print(ROOT/'index.html')
