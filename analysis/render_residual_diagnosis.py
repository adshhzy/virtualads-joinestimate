"""Package the read-only stage-two residual evidence and proposed next experiments."""
from pathlib import Path
import json
import html

ROOT=Path('D:/work_data/virtualAds_data/two_stage_residual_diagnosis')
near=json.loads((ROOT/'near52104/summary.json').read_text(encoding='utf-8'))
probes=json.loads((ROOT/'near52104/production_energy_neighbors.json').read_text(encoding='utf-8'))
probes['52104']=json.loads((ROOT/'near52104/production_energy_probe.json').read_text(encoding='utf-8'))['raw_original']
rows=[]
for fid in (52006,52038,52055,52104):
    before=next(r for r in near if r['case']=='raw_original' and r['frame_id']==fid)
    after=probes[str(fid)]['runs']['ptz_plus_local_roll']
    rows.append(f"<tr><td>{fid}</td><td>{after['delta_deg'][3]:+.5f}°</td>"
                f"<td>{before['paint_projection_mae_px']:.3f} → {after['near_paint_mae_px']:.3f}</td>"
                f"<td>{before['sample_paint_offset_mean_abs_px']:.3f}</td></tr>")
roll_table=''.join(rows)

page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>二阶段残余偏差诊断</title>
<style>
body{margin:0;background:#f1f4f0;color:#183735;font:17px/1.75 "Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1160px;margin:0 auto;padding:36px 24px 80px}h1{font-size:34px;line-height:1.3}h2{font-size:25px;margin-top:44px}
h3{font-size:20px;margin-top:28px}p{margin:16px 0}a{color:#086d79}table{border-collapse:collapse;width:100%;font-size:15px;background:white}
th,td{padding:10px 13px;border-bottom:1px solid #d9e1dc;text-align:left}th{background:#dce9e1}
.lead{font-size:20px}.note{padding:14px 20px;background:#e0ebe3;border-left:4px solid #167b71}.small,figcaption{font-size:14px;color:#45625c}
figure{margin:25px 0}img{display:block;width:100%;height:auto;background:#152622;border-radius:5px}figcaption{padding:8px 0}
li{margin:10px 0}code{font-size:.9em}nav{display:flex;gap:18px;flex-wrap:wrap}details{background:white;padding:15px;margin:20px 0}summary{cursor:pointer;font-weight:600}
</style><main>
<h1>保留二阶段结果，诊断三处残余偏差</h1>
<p class="lead">主体偏差发生在多处确有白漆支撑的点上。右球门线和08442中圈体现出较强的跨观测折中；52104另有“恒定共享roll约束偏紧”的直接容量线索。当前证据支持分开检验采样有效性、观测语义、能量尺度和低维机械模型。</p>
<nav><a href="#goal">右球门线</a><a href="#circle">08442中圈</a><a href="#near">52104近侧线</a><a href="#energy">能量与关联</a><a href="#next">下一步实验</a><a href="../joint_refine_result_two_stage/gallery/index.html">二阶段52帧完整可视化</a></nav>
<p class="note">正常组和机位正向扰动组的二阶段输出均保留，模型、NPZ及求解缓存共6个SHA256与此前记录完全一致。本轮只新增诊断文件和局部反事实，没有重跑52帧联合优化，也没有采用探针参数。<a href="retained_stage2.json">基准与哈希</a></p>

<h2>结论与证据强度</h2>
<table><tr><th>对象</th><th>已确认的图像事实</th><th>判断</th></tr>
<tr><td>右球门线</td><td>13帧68个实际采样中67个有同号投影残差。17个严格支持位置的采样漆心偏移平均0.73px，投影到漆心仍5.07px。</td><td>检测偏移只解释一小部分。普通直线约束弱、跨帧SIFT牵制明确；共享镜头/机械几何仍待区分。</td></tr>
<tr><td>08442中圈</td><td>顶弧中央约0.02–0.36px，主要底弧训练点约6.9–9.0px；多个底弧点的漆心偏移不足0.35px。</td><td>主体没有错认白线。覆盖及少量弱点需改进，但单纯重检难以解决各观测的冲突。</td></tr>
<tr><td>52104近侧线</td><td>5个可确认点的采样漆心偏移平均0.119px，投影误差由左侧−2.28px增至右侧+11.48px。</td><td>主要是投影位置/方向问题。增加局部roll后原同权多类能量同时降低，提供共享恒定roll模型过紧的线索。</td></tr></table>
<p class="small">以下主表使用正常组。机位扰动组复现了相同主要结论。独立剖面仍是自动图像读数，弱白带、草地损伤和压缩可能影响读数；没有通过严格检查的位置不据此宣布错检。</p>

<h2 id="goal">右球门线：白漆已经采到，投影仍有系统偏差</h2>
<figure><a href="right_goal/right_goal_crops.png"><img src="right_goal/right_goal_crops.png" alt="右球门线原图、采样和投影放大对照"></a>
<figcaption>左栏保留原图。黄十字为实际采样，青圈为严格支持的漆心，紫线为二阶段投影。前三处白线身份清楚；最后一处位于图像边缘且读数不稳定，不视作可靠漆心。</figcaption></figure>
<p>在17个严格支持位置，采样到漆心的平均绝对偏移为0.733px，投影到漆心的平均距离仍为5.066px。151438的一个点，采样偏移约0.55px而投影偏9.32px。机位扰动组的16个严格支持点也呈同样情况，分别为0.675px和5.198px。</p>
<p>保留全部共享参数，只改变08773已有的三PTZ，按局部完整目标的二次近似选择校正右线平均残差的最低代价方向，再非线性复算：右线5点MAE可由4.487降到0.542px，但SIFT能量增加1643.05。151438可由8.976降到0.379px，但全局点和SIFT能量分别增加1723.94和6803.71。单线本身欠约束，这只是敏感性证据；它说明现有模型能贴近这条线，却不能保持其他观测同样满意。</p>
<p>只把右球门线沿世界x方向平移、固定全部相机及其他几何，统一偏移约−0.277m时，17点漆心误差由5.07降到2.35px；各帧单独需要的偏移约−0.15到−0.89m，差异很大且部分帧仅1个支持点。该反事实打破共同球场几何，不能用来估计真实场长，也不足以证明场长设错。</p>
<p>普通直线仍有检测缺陷：融合多项式后的最终点未重新做bbox及真实漆带支撑检查，会跨遮挡或在边缘外推。两组各9个最终普通直线点重入原bbox，其中右球门线1点；该点只占右线能量的0.30%，不能解释整批同向偏差。普通线ROI及裁剪逆变换还沿用旧分支，也需统一验证。</p>
<p><a href="right_goal/summary.json">剖面和几何探针</a> · <a href="right_goal/right_goal_points.csv">逐点读数</a> · <a href="model_audit/right_goal_local_ptz.json">原能量PTZ敏感性</a></p>

<h2 id="circle">08442：顶弧贴合，底弧内缩</h2>
<figure><a href="circle08442/raw_original/circle08442_evidence.png"><img src="circle08442/raw_original/circle08442_evidence.png" alt="08442原图、中圈实际点和二阶段投影"></a>
<figcaption>紫线为二阶段投影，黄圈为9个实际训练点，绿色为此前冻结漆心。8.756px评分针对相邻底弧四点，不能解读为整个中圈的平均误差。<a href="circle08442/raw_original/circle08442_evidence_details.png">原图与投影局部放大</a></figcaption></figure>
<p>9个训练点的平均误差为3.812px；主要底弧三点约6.88–8.96px。7点得到独立双边缘支撑，其中6点漆心偏移仅0.05–0.35px。左下第3点偏移约4.20px、白带偏宽，另2点有竞争白带或切向不稳定，应该降权或移除。这些问题无法解释其余准确底弧点仍有约9px偏差。</p>
<table><tr><th>只用9个圆点改变该帧三PTZ，共享量固定</th><th>二阶段 → 反事实</th></tr>
<tr><td>冻结底弧四点</td><td>8.756 → 1.703px</td></tr><tr><td>右侧冻结点</td><td>4.985 → 6.926px</td></tr>
<tr><td>14个全局点</td><td>6.992 → 9.700px</td></tr><tr><td>694条相连SIFT</td><td>1.789 → 6.500px</td></tr></table>
<p>改善底弧会明显牺牲其他证据，连右侧弧也会变差。再自由增加该帧k1，训练误差只能从1.438降到1.072px，却需k1改变约−2.17、SIFT增至约9.95px，参数混淆明显。这个圆点专用拟合没有检验真实共享镜头曲线，不能据此采用逐帧自由k1。</p>
<p>圆弧辅助全局点另有观测语义问题。ID52/53是约45°的辅助圆周点；同ID在原始各帧的世界圆周角会变化。对08442用原始相机反投影并径向归一化，全部10个辅助点与NPY坐标最大差仅1.3×10⁻¹⁵m，说明固定下来的角位置等同于初始相机拟合值。它们不宜被当作精确、固定物理身份的3D点；中线与圆的真实交点31/34应保留完整二维对应。</p>
<p>不过受限局部消融没有改善底弧：固定其他51帧和全部共享量，仅将52/53改为圆法向时8.756→8.795px，将10个辅助点都改法向时到8.806px。语义问题值得修正，但它尚未被证明是该帧残差的主因。下一步需要让相邻帧共同调整的受控实验。</p>
<p><a href="circle08442/findings.md">详细说明</a> · <a href="circle08442/raw_original/analysis.json">数值与局部消融</a> · <a href="circle08442/global_semantics.json">辅助点来源核查</a></p>

<h2 id="near">52104：整幅方向偏差比已有两处评分更严重</h2>
<figure><a href="near52104/52104_native_crops.png"><img src="near52104/52104_native_crops.png" alt="52104近侧线各采样点原图和投影放大"></a>
<figcaption>左栏无标记原图，右栏显示实际采样及二阶段投影。最右侧白线仍清楚，技术区虚线在其下方；这些主要点没有采到虚线，也没有落入bbox。</figcaption></figure>
<p>6个实际样本中5个通过独立漆心检查，平均偏置仅0.119px，最大0.311px。投影对漆心的有符号误差约为−2.28、+0.76、+3.82、+7.50、+11.48px，呈跨图近线性方向误差；去掉位置与斜率差后RMS约0.319px。当前镜头下自由拟合图像直线可到RMS0.299px。这突出位置/方向问题，但不能单独证明镜头模型完全正确。</p>
<p>此前冻结评分只有x≈1068和1281的两处，均值3.823px；新增5处严格读数横跨画面，均值5.166px。两种采样口径不同，不应把数值差异当作这次结果变差。</p>
<p>复现完整原能量与保存值完全一致。在其他51帧及共享量固定的条件下，只重新优化原三PTZ，解基本不动，排除了简单的局部未收敛。增加一个仅用于诊断的该帧roll自由度，得到+0.14652°，原同权全局点、SIFT、直线及中圈四类能量同时降低。两组结论一致。</p>
<table><tr><th>52104像素指标</th><th>二阶段 → 原能量增加局部roll</th></tr>
<tr><td>5个严格近侧漆心</td><td>5.166 → 4.101</td></tr><tr><td>全局点</td><td>8.131 → 8.062</td></tr>
<tr><td>相连SIFT</td><td>4.759 → 4.550</td></tr><tr><td>实际中圈训练点</td><td>4.476 → 2.243</td></tr>
<tr><td>左球门线</td><td>3.150 → 4.564</td></tr><tr><td>左禁区下边</td><td>0.480 → 1.768</td></tr></table>
<p>这提供了恒定共享roll约束过紧的模型容量线索，但每一条白线并未同时改善。邻近三个52xxx帧做同样的局部探针，所需roll修正也为正：</p>
<table><tr><th>帧</th><th>局部roll修正</th><th>各自严格近侧漆心MAE，px</th><th>采样漆心偏移，px</th></tr>ROLL_TABLE</table>
<p>这些变化不是随pan严格单调，不能直接证明云台竖轴倾斜就是真实成因。当前外参以世界竖直构造up，再施加恒定光轴roll；它确实缺少底座/竖轴倾斜引起的视向相关roll。使用两个所有帧共享的轴倾斜参数，是比放开52个独立roll更明确、可检验的下一步。</p>
<p><a href="near52104/production_energy_probe.json">52104原能量探针</a> · <a href="near52104/production_energy_neighbors.json">邻帧探针</a> · <a href="near52104/summary.csv">原图剖面</a> · <a href="near52104/52104_overview.png">52104完整原图对照</a></p>

<h2 id="energy">为何可见偏差没有被优化消除</h2>
<p>当前166自由度由52×三PTZ、共享xyz/roll、三次k1曲线和共享L/W构成。主点固定(960,540)、fx=fy、k2及切向畸变为0、光心轴偏移为0、场地为平面。每帧k1仍随该帧f/H变化，曲线参数共享。</p>
<table><tr><th>正常组原目标，½Σr²</th><th>成本</th></tr><tr><td>全局点</td><td>66,950.90</td></tr><tr><td>SIFT</td><td>29,802.81</td></tr>
<tr><td>检测中圈约束</td><td>2,064.90</td></tr><tr><td>全部直线，其中近侧298.12</td><td>359.31</td></tr><tr><td>其中右球门线68点</td><td>35.36</td></tr></table>
<p>普通直线用地面米制距离，中圈用像素法向，近侧另有像素尺度增强。各类误差的尺度和点数不同，目标也没有整体点数归一化或鲁棒损失。右球门线能量仅占总量约0.036%。成本占比不能替代雅可比或梯度分析，但结合局部探针，证实当前目标愿意保留明显白线偏差以维持其他观测。</p>
<p>补充SIFT的0.1是残差倍率，平方能量系数为0.01。08442关联694条SIFT，画面中间半宽半高区域占名义平方倍率总量约84.7%，外侧20%边带虽有约16%的点，却仅占0.26%的平方倍率总量。52104相应为80.9%和2.96%。这些比例只描述倍率分配，不是实际信息量或梯度；它提示边缘点增加后，几何牵制仍主要来自中部高倍率点。</p>
<p>共享光心下SIFT的单位射线重投影会抵消共同平移，因此SIFT直接约束旋转和镜头，不能直接给出机位和球场尺度。全局点和白线承担物理几何约束。模型冲突也可能来自错误物理对应、镜头近似、机械轴或场地平面，不能仅凭低SIFT误差验证这些假设。</p>
<p><a href="model_audit/report.md">模型和能量审计</a> · <a href="model_audit/energy_audit.json">逐项能量及bbox</a> · <a href="sift_spatial_scale.json">SIFT空间倍率统计</a></p>

<h2 id="next">下一步建议：先做可归因的对照</h2>
<ol>
<li><b>保留A基准。</b>固定当前二阶段相机、观测、原始权重、52帧顺序和评分位置。补充右球门线不同zoom段、08442左右弧与下弧、52104左右端的原图读数；把无清晰双边缘、遮挡、插值外推点标明，最终输出必须重新通过bbox和局部白漆支撑检查。</li>
<li><b>B组只处理观测有效性与语义。</b>修复普通线重采样后的遮挡重入，按真实支撑弧段采样，去除明确坏点。对已确认没有固定物理身份的圆辅助全局点使用图像法向残差；真实交点仍保留二维对应。先单独量化这一组的作用，不假定能解决08442。</li>
<li><b>C组优先检验共享云台轴倾斜。</b>保持A的全部观测、权重、场长宽和共享光心/镜头结构，仅增加两个共享轴倾斜参数（166→168）。它应产生随pan/tilt变化的方向修正。用正常及机位扰动两种初值检验，并重点检查52104近侧与左禁区下边、左右球门线是否一起改善。若只降低训练成本而牺牲未拟合白线，不采用。</li>
<li><b>再检验镜头假设。</b>若C不能解释右球门线或08442，在相同高质量冻结观测下，分别测试共享主点、低阶随zoom主点漂移、受限k2。每次只增加一种假设，并检查残差是否随图像半径、zoom或pan呈预期模式。逐帧自由k1/xyz会混淆问题，目前不适合作为默认解法。</li>
<li><b>能量调整单独成组。</b>普通线可比较统一像素法向和当前ground目标，按独立白漆支撑及每条线有效信息定标，同时审计SIFT的残差倍率与能量权重含义。此前像素法向试验改变了多项尺度并使近侧退化，下一次必须隔离“残差形式”和“权重”，不把二者混在一组。</li>
</ol>
<p>模型选择以未参与拟合的连续弧段/线段和相隔时间段为主，排除附近全局点及SIFT造成的空间泄漏；同时分别报告真实交点、圆辅助点法向、原/补充SIFT和不同图像区域的误差。自由单帧投影可作为可表达误差的参照，但训练误差下降不代表真实机械模型正确。</p>
<p class="note">最值得先做的模型实验是C组的共享轴倾斜，两参数、观测和权重不变，因果关系最清楚。采样漏洞和辅助圆点语义在B组单独检验。随后决定是否合并B+C或继续镜头扩展；当前二阶段继续保留为基准。</p>
<details><summary>复现代码与数据</summary><p><a href="run_record/analysis/diagnose_right_goal.py">右球门剖面</a>、<a href="run_record/analysis/diagnose_circle08442.py">08442诊断</a>、<a href="run_record/analysis/diagnose_near52104.py">52104诊断</a>、<a href="run_record/analysis/audit_two_stage_energy.py">能量复算</a>。所有诊断位于本目录，原二阶段输出未修改。</p><p>本轮局部探针没有新的独立实测地标或场地尺寸。固定漆心评分属于相对图像比较，部分与现有拟合点空间邻近，不称作严格独立留出。</p></details>
</main></html>'''
page=page.replace('ROLL_TABLE',roll_table)
(ROOT/'index.html').write_text(page,encoding='utf-8')
print(ROOT/'index.html')
