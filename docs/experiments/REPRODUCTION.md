# 离线命令与历史实验

以下记录按实验发生时的模型、匹配图和权重描述。当前业务输入、输出和二阶段默认参数见[接入说明](../INTEGRATION.md)。

这个子项目用于足球转播画面的多帧相机联合标定。入口用已知球场关键点和帧间匹配估计逐帧相机姿态与视场角，并共享一组三脚架参数。提供原始图像后，还可以用球场白线和圆弧约束拟合。

四份原始附件来自[原始对话《代码效率分析》](https://chatgpt.com/c/6aedbcfd-bc7c-83ec-845b-19cc1423ff20)。下表的大小是下载时核验的原件大小。项目另附[分享正文的代码摘录](shared_snippets.md)和本地新增的[关键帧匹配脚本](../../joinestimate/matching/match_frames.py)。

## 文件构成

| 原始附件 | 附件大小（字节） | 在流程中的职责 |
| --- | ---: | --- |
| [joint_refine_estimate.py](../../joint_refine_estimate.py) | 17,596 | 离线估计入口。读取相机初值和匹配记录，筛选帧对，准备关键点和可选的白线观测，调用 `utils.estimate()`，并比较优化前后的重投影误差。 |
| [soccer_lsd.py](../../soccer_lsd.py) | 55,470 | 白线观测提取。根据初始相机投影定位候选场线，在局部图像区域检测和采样，将图像点与球场线或圆弧配对。入口按帧收集为 `paired_lines_lst`。 |
| [utils.py](../../utils.py) | 95,283 | 几何与求解核心。`parse_params()` 构造相机内参、外参和畸变系数。`project()` 和 `unproject()` 用于计算残差。`estimate()` 根据在线或离线模式选择残差函数，调用 SciPy 最小二乘求解器。文件还包含关键帧管理、共享内存和特征提取工具。 |
| [viz_compare_frames.py](../../viz_compare_frames.py) | 14,085 | 结果检查。按帧编号关联初始记录和估计结果，用初始相机重新检测场线，分别绘制初始和优化后的投影，输出原图及去畸变图的左右对照。 |

## 一次离线估计的数据流

1. **准备观测。** 入口从相机初值生成逐帧参数，按 `min_matches` 筛选帧间匹配。它将图像、初始相机矩阵、畸变系数和遮挡框传给 `SoccerLSD`，在优化前提取白线观测。
2. **构造残差。** 全局关键点约束要求已知球场点投影到图像后接近观测像素。帧间匹配约束使用两个相机的投影和反投影，衡量同一观测在两帧间的像素误差。白线约束把检测到的图像点反投影到地面，衡量其与对应球场直线或圆弧的偏差。
3. **联合求解。** 每帧的 `fovy`、`pan`、`tilt` 与共享的三脚架位置及横滚角默认参与优化。入口用归一化焦距初始化一条 `k1` 畸变曲线，默认三次，曲线系数在求解时保持固定。`--update_distort` 开启系数优化，`--enable_k2` 增加第二条曲线。`estimate(online=False)` 将三类观测交给 `loss_func_offline()`，用 SciPy 的 `least_squares(method="lm")` 求解。
4. **检查结果。** 入口比较优化前后的误差。可视化脚本使用估计结果和原图生成逐帧对照，便于定位哪些帧的球场线或关键点仍有偏移。

## 输入与输出

- **逐帧数据**由 `--data_dir` 指定。入口按文件名排序读取每个 `.npy`，使用 `index`、`pts3d`、`pts2d`、`kpidx`、`K`、`w2c` 和 `dist_coeffs`。启用白线检测时还可提供 `bboxes`。
- **帧间匹配**由 `--match_result` 指定。省略参数时，入口仍会读取 `data_dir` 上一级的 `warmup_matching_result/match_result.npy`。每条记录使用 `num_matches`、`frame_id_i`、`frame_id_j`、`pts_cur` 和 `pts_nb`。默认至少保留有 10 个匹配点的帧对。
- **原图与三脚架初值**均为估计入口的可选输入。`--frame_dir` 中按五位帧编号查找 JPG、PNG 或 JPEG；没有原图目录时跳过白线约束。缺少 `--tripod_path` 检查点时，入口取各帧初始光心的均值，并将横滚角置零。
- **估计结果**默认写入 `results/joint_refine_result/`。`refined_result.npz` 保存参数，`refined_frames.npy` 保存各帧的 `K`、`w2c`、畸变和相机参数，`summary.json` 记录帧数、匹配帧对数及优化前后的像素误差。
- **可视化**需要 `--data_dir`、`--frame_dir`、`--refined`，最后一个参数指向 `refined_frames.npy`。它分别向 `distorted/` 和 `undistorted/` 写入对照 JPEG。

## 在本机运行

工作区已在 `env/lightglue` 安装带 CUDA 的 PyTorch、SIFT LightGlue、OpenCV、SciPy、Shapely、loguru 和 tqdm。下载的数据把特征保存成 CUDA 张量，本机从这个环境读取。离线流程直接复用特征，可以跳过 CUDA SIFT 提取和共享内存模块的安装。

```powershell
Set-Location E:/dev/virtualAds/joinestimate
$py = 'E:/dev/virtualAds/env/lightglue/Scripts/python.exe'
$data = 'D:/work_data/virtualAds_data'
& $py match_frames.py --data_dir "$data/warmup_frames_dir" --neighbors 3 --max_angle_deg 5
& $py -X faulthandler joint_refine_estimate.py --data_dir "$data/warmup_frames_dir" --frame_dir "$data/warmup_frames" --tripod_path "$data/tripod_params_checkpoint2.npy" --update_distort --circle_residual image_normal --out_dir "$data/joint_refine_result_new_run"
```

1. **按相机朝向选邻帧。** 每帧从所有其他标定帧中选取世界坐标系光轴夹角最小的 3 帧，夹角上限默认 5°。光轴是 `w2c[2, :3]` 的单位向量，等价于相机到世界旋转矩阵的第三列。夹角相同时，优先选择归一化焦距更接近的帧，再用帧号稳定排序。两帧中的任意一方选中另一方，就匹配一次，结果中保存 `look_angle_deg`。帧号 `index` 用于关联观测与原图，例如 `00090.npy` 的 `index=8442`，对应 `08442.png`。
2. **生成局部匹配。** 将 `loc_feats` 中保存的关键点、尺度、方向、描述子和原图尺寸直接传给 SIFT LightGlue。应用 `local_features_mask`，排除无效及常量描述子，并对同一像素位置的多方向匹配去重。用逐帧的 `K`、`w2c`、`dist_coeffs` 做宽松的几何检查。点对可满足共享光心旋转或球场地面单应性预测，两者使用 80 像素的双向容差，再对去畸变坐标做 3 像素阈值的单应性 RANSAC。写入 `pts_cur`、`pts_nb` 的是两张原图中的**带畸变像素坐标**，分别对应 `frame_id_i` 和 `frame_id_j`。默认输出 `warmup_matching_result/match_result.npy`，联合估计会自动找到它。
3. **初始化共享参数。** 这份数据的 `tripod_params_checkpoint2.npy` 是四元向量 `[x, y, z, roll]`，横滚角单位是度。联合估计从它初始化所有帧共享的位置和横滚角。共享畸变曲线由各帧 `dist_coeffs[0]` 对 `K[0,0] / 图像高度` 拟合得到，示例命令用 `--update_distort` 让一条三次 `k1` 曲线随三脚架和逐帧相机参数一同优化。白线检测使用按帧号找到的原图和初始相机。
4. **读误差。** `summary.json` 的 `reprojection_error_*_px` 是球场已知点的平均像素误差。`loc_rotation_only_reproj_error_*_px` 在共享光心假设下评估双向帧间匹配，适合比较优化前后。原有 `loc_reproj_error_before_px` 使用各帧各自的初始位置，单位深度反投影会放大位置差异。

本次比赛数据有 52 个标定关键帧。按光轴最近的 3 帧选邻，得到 98 对候选，最大夹角 4.01°。其中 92 对达到 10 点门槛，共 7,429 对匹配，覆盖全部 52 帧。比如第 8130 帧和第 65567 帧的光轴夹角为 1.88°，两者有 37 对有效匹配。通过几何检查的帧对形成了三个连通分量，各有 27、17 和 8 帧。求解时三组仍共同使用全局球场坐标和共享相机参数。

旧版联合估计使用 823 个全局关键点观测和 1,131 个球场标线采样点。810 个点来自 51 帧的直线，321 个点来自 35 帧的中圈，合计覆盖全部 52 帧。`summary.json` 的 `white_lines` 字段按标线名称列出实际点数和权重。在默认的 `--line_weight 0.25` 下，求解器把采样点反投影到地面，直线距离残差乘 2，中圈径向残差乘 4。

按共享光心评估，帧间误差从 52.99 降到 1.64 像素，全局重投影误差从 11.14 降到 10.83 像素。与此前仅中圈提供标线观测的标定相比，在相同的采样点上加入直线约束后，直线地面距离 RMS 从 0.5290 降到 0.5274 米，中圈径向距离 RMS 从 0.4456 升到 0.4488 米。两组误差都基于参与拟合的数据。

旧版估计保存在 `D:/work_data/virtualAds_data/joint_refine_result`。已有的前三帧对照图在其 `preview/` 子目录。以下命令从新版标定和实际求解输入生成同样的三帧预览。

```powershell
$result = "$data/joint_refine_result_circle_v2"
& $py viz_compare_frames.py --data_dir "$data/warmup_frames_dir" --frame_dir "$data/warmup_frames" --solver_cache "$result/analysis/solver_benchmark/problem.npy" --refined "$result/refined_frames.npy" --max_frames 3 --out_dir "$result/preview"
```

全部 52 帧的对照图库位于 `joint_refine_result/visualization_52/index.html`。橙色圆圈是参与求解的直线采样点，青色菱形是中圈采样点，洋红线是当前相机投影的球场标线。左右分别显示初始相机和优化后的相机。原图视图保留观测的原始像素坐标，去畸变视图用各自相机的畸变参数同时变换图像和观测点。`line_observations.csv` 保存每帧、每条标线的原图采样坐标。

亮蓝色加号标出离线求解器局部项使用的 SIFT 匹配端点。图库默认开启 SIFT，直接打开 `distorted/` 或 `undistorted/` 下的对照图也会看到这些点。关闭图层时才显示 `distorted_no_sift/` 或 `undistorted_no_sift/` 的版本。每帧按原始亚像素坐标去重绘制，跨邻帧重复使用的同一位置只画一次。`sift_pairs.html` 可按帧对查看原图，选择一个端点即可查看对应点和连线。92 个有效帧对的 7,429 组匹配均保留在 `sift_correspondences.csv` 中，每行记录两个帧号、帧对内的匹配序号和两端的原图坐标。

两种视图都绘制全局球场关键点。黄色实点是图像观测，绿色圆环是对应三维关键点在当前相机下的投影。每幅图的左上方按原版布局直接叠加重投影误差、pan、tilt、垂直视场角、焦距、逐帧畸变系数、共享三脚架位置与 roll、共享畸变曲线系数（`focal / height` 的幂次从高到低），以及本帧去重后的 SIFT 匹配端点数。运行时同时打印逐帧参数，并保存到 `camera_parameters.txt`。

```powershell
$result = "$data/joint_refine_result_circle_v2"
& $py viz_compare_frames.py --data_dir "$data/warmup_frames_dir" --frame_dir "$data/warmup_frames" --refined "$result/refined_frames.npy" --solver_cache "$result/analysis/solver_benchmark/problem.npy" --out_dir "$result/visualization_52"
```

本次中圈更新使用原始帧中有 LSD 线段支撑的白漆中心点。线段上前、中、后三处须见到两侧为草地的单一漆带，剖面需在图内并避开无效像素和球员框；两侧草地的判据另检查蓝色广告以及过弱的草纹。最终选取的点至少相距 18 px，避免同一位置重复计权。52 帧保留了 35 帧中的 220 个中圈点、原有 810 个直线点及 7,429 组 SIFT 匹配。输入阶段还将旧数据中 20 个 51 号关键点从 `(9,0,0)` 修正到 `(9.15,0,0)` m。

`joint_refine_result/` 是旧标定，`joint_refine_result_circle_v2/` 是本次标定。后者的 `run_record/run_estimate.py` 使用上述生产入口并记录实际传给求解器的观测缓存，可供 `--solver_cache` 使用。旧、新中圈的投影叠加和固定白漆截线比较可用以下命令生成。

```powershell
& $py -m analysis.circle.compare_circle_calibrations --data "$data" --old "$data/joint_refine_result" --new "$result"
```

新版的[52 帧中圈对照](D:/work_data/virtualAds_data/joint_refine_result_circle_v2/center_circle_comparison/index.html)可切换未标注原图、旧/新投影和两版实际中圈采样点；[对照报告](D:/work_data/virtualAds_data/joint_refine_result_circle_v2/center_circle_comparison/result.md)列出了 51 号点复核、漆带误差和求解耗时。固定的 204 个漆心平均投影误差为 6.291 → 6.294 px；采样更靠近漆带，但三张重点帧上的大偏差并没有消失。

**只替换中圈能量的对照。** `--circle_residual image_normal` 是离线入口默认值：将半径 9.15 m 的场地圆经本帧的相机、畸变曲线投到原图，在连续曲线上找距实测漆心最近的位置，取其有符号法向像素距离。在默认 `--line_weight 0.25` 下，偏离 1 px 对应 1 个残差单位；权重固定，不根据验证误差调参。`--circle_residual ground` 可使用 V2 的旧中圈项。其余输入、能量及 LM 求解器相同。

严格复算脚本检查从原始数据重新提取的观测与已保存的 V2 一致，然后使用原 V2 的初值和观测求解，输出到新目录。历史结果使用 NumPy 2.2.6、SciPy 1.18.1；本机可使用已有的 NumPy 2.2.6 环境路径复现。

```powershell
$env:PYTHONPATH = Join-Path $env:TEMP 'joinestimate-benchmark-numpy226-cp312'
& $py -B -u -X faulthandler analysis/circle/refit_circle_normal.py --data "$data" --out "$data/circle_normal_replay"
```

这次 52 帧的[对照报告](D:/work_data/virtualAds_data/joint_refine_result_circle_normal/comparison/report.md)和[逐帧原图叠加](D:/work_data/virtualAds_data/joint_refine_result_circle_normal/comparison/index.html)位于独立的 `joint_refine_result_circle_normal` 目录。三条预先留出短弧的等权平均误差为 8.78 → 7.35 px，其中 151438 上弧退步；全局点平均误差增加 0.122 px，SIFT 平均误差增加 0.00076 px。

**其他球场直线。** [52 帧的完整直线误差图库](D:/work_data/virtualAds_data/joint_refine_result_circle_normal/straight_line_review/index.html)保留了相机文字、全局点、SIFT、标线及采样点。可选帧、线名、采样点或可确认的原图漆心，并放大查看到投影的真实像素距离。[逐线汇总图](D:/work_data/virtualAds_data/joint_refine_result_circle_normal/straight_line_review/marking_overview.png)按旧版和新版显示 10 种直线的误差，[白漆原图复核](D:/work_data/virtualAds_data/joint_refine_result_circle_normal/straight_line_review/paint/review.md)另外统计可读漆心。`straight_line_review/full_frames/` 中的 52 张 JPG 可脱离网页直接查看。标准 `visualization_52` 图库也能从当前帧跳到对应的直线误差视图。

**近侧边线和禁区下边。** 离线入口默认用 `--lower_sampling coherent` 从原图的连续白漆段取点。中圈使用 `--circle_residual image_normal`，近侧三条线默认使用 `--lower_residual ground`。`--lower_sampling legacy` 可复现原直线采样。对于 coherent 采样，可用 `--lower_residual weighted_normal` 试验按漆心定位误差、有效支撑长度及单条线有效观测数加权的像素法向距离。

要在新目录复算并保存图库需要的观测，可运行如下命令。

```powershell
$result = "$data/lower_lines_replay"
& $py -B analysis/lines/run_lower_refit.py prepare --data "$data" --out "$result"
& $py -B analysis/lines/run_lower_refit.py fit --data "$data" --out "$result" --lower-residual ground --solver sparse_trf
& $py -B viz_compare_frames.py --data_dir "$data/warmup_frames_dir" --frame_dir "$data/warmup_frames" --refined "$result/refined_frames.npy" --solver_cache "$result/analysis/solver_benchmark/problem.npy" --out_dir "$result/visualization_52"
```

以上复算按本次比赛的历史基线核对观测。也可以直接用 `joint_refine_estimate.py --save_solver_cache` 在原始输入上检测和估计。正式结果记录在 `joint_refine_result_lower_v3`。比赛的实际场宽未知，生产模板采用名义 105 × 68 m，checkpoint 作为共享位置和 roll 的初值。[留出验证](D:/work_data/virtualAds_data/joint_refine_result_lower_v3/validation/selection.json) · [场地与三脚架核对](D:/work_data/virtualAds_data/joint_refine_result_lower_v3/geometry/review.md)

发布的 52 帧使用稀疏 TRF。在这台 Windows 主机上，无 CPU 亲和性限制的部分全量提取遇到原生访问异常，此次在单核进程内完成了提取与输入验证，后续估计直接重放已保存的观测。[实际结果与复核](D:/work_data/virtualAds_data/joint_refine_result_lower_v3/comparison/report.md) · [新版完整直线图库](D:/work_data/virtualAds_data/joint_refine_result_lower_v3/straight_line_review/index.html)

## 实验选项：空间分散匹配与共享场宽

在 `joinestimate` 目录运行以下 PowerShell 示例。空间匹配器根据可见球场重叠选帧对，在图像边缘补充原图 RootSIFT 特征，再用 LightGlue 和几何一致性筛选。示例输出到独立目录。

```powershell
$data = "D:/work_data/virtualAds_data"
$py = "E:/dev/virtualAds/env/lightglue/Scripts/python.exe"
$trial = "$data/spatial_width_replay"
& $py match_spatial_frames.py --data-dir "$data/warmup_frames_dir" --frame-dir "$data/warmup_frames" --reference "$data/warmup_matching_result/match_result.npy" --output "$trial/distributed/match_result.npy"
```

下面从原图重测 52 帧，加载已保存的混合匹配，联合拟合一个共享场宽、逐帧 PTZ、共享机位和三次 `k1` 曲线。场宽从 68 m 起步，范围为 60–75 m。场长固定，默认 105 m。`h40` 与 `moderate` 是实验配置示例。

```powershell
$exp = "$data/joint_refine_result_spatial_width"
$env:PYTHONPATH = Join-Path $env:TEMP "joinestimate-benchmark-numpy226-cp312"
& $py joint_refine_estimate.py --data_dir "$data/warmup_frames_dir" --frame_dir "$data/warmup_frames" --match_result "$exp/matching/hybrid/h40.npy" --tripod_path "$data/tripod_params_checkpoint2.npy" --corner_readings "$data/joint_refine_result_corners_v4/run_record/corner_readings.csv" --corner_information_multiplier 2 --update_distort --pitch_width_mode joint --pitch_width_m 68 --near_weight moderate --out_dir "$trial/calibration"
```

`--pitch_width_mode fixed --pitch_width_m 65.5` 用于固定场宽对照。近侧边线的 `base` 保留原地面残差。`moderate`、`strong`、`high` 对有连续原图漆心支撑的采样分别采用 1、2、4 倍附加像素权重，再按原相机处的局部 px/m 折算，与原权重平方相加。`h25/h40/h60` 中原有 SIFT 点的残差倍率为 1，新增独立点分别为 0.25、0.4、0.6，对应的信息倍率为 0.0625、0.16、0.36。每对匹配可在 `residual_weights` 中提供逐点倍率，缺省为 1。单独测试新匹配时，将 `--match_result` 改为第一条命令生成的文件。

生产入口默认固定场长 105 m。`--pitch_length_m 102` 指定固定场长 102 m，固定值须大于两个禁区的总深度 33 m。`--pitch_length_mode joint --pitch_length_m 102` 则将 102 m 作为共享场长的起点，随逐帧 PTZ、共享机位和已启用的镜头参数一同求解。场宽模式独立选择，单独指定场长时场宽固定为 68 m；再加 `--pitch_width_mode joint --pitch_width_m 68` 即可同时估计 L 和 W。联合场长的求解范围为 90–120 m，联合场宽为 60–75 m。这两个范围是工程边界。

球场中心为原点，长度沿 x 轴，宽度沿 y 轴。地标按零基 `kpidx` 解释。四个场角和中线两端（ID 0、1、2、27、28、29）随宽度移到 y = ±W/2。ID 37、38、41、42 是从中线两端向中圈作切线得到的切点。中圈半径 r = 9.15 m，切点的理论绝对坐标为 |y| = 2r²/W 和 |x| = √(r² − y²)。改变场长时，球门线以及同侧的球门、大小禁区、罚球点和罚球弧一同沿 x 移动半个场长差，左侧向负 x、右侧向正 x（场长增加时）。禁区各自的宽深、球门高度和中圈半径保持其物理尺寸。

逐帧 warmup 的 `pts3d` 和求解缓存中 `gb_matching_dict["pts3d"]` 保存 105 × 68 m 参考系下的输入。入口会修正旧 ID 51 的名义半径，保留已沿圆弧调整的逐帧坐标。尺寸求解从这份基准构造各次残差使用的世界点和标线端点，并保留原图像素观测。四个切点的标准观测使用精确切点公式。已有逐帧调整的观测随切点转动，保留输入半径及相对理论切点的角偏移。比较 `summary.json` 的优化前后重投影时，前者使用输入几何，后者使用结果尺寸。

`model.json` 记录 `length_m` 和 `width_m`，`refined_result.npz` 记录 `pitch_length_m` 和 `pitch_width_m`。其中 `gb_world_xyz` 是最终参与重投影的逐行三维坐标，可按同一行的 `gb_frame_ids` 和 `gb_kpidx` 对应到原始帧和地标。逐点近侧边线权重在 `near_weights.csv` 中。冻结观测入口 `analysis/run_shared_width.py` 在常规 `full` 和 `held` 条件下默认固定场长 105 m 并估计场宽。`--length-m 102` 可复算固定场长，`--length-mode joint --width-mode fixed --width-m 68` 可在固定场宽下估长。`--condition prepared` 继承缓存中的宽长模式、起始尺寸、近侧权重以及迭代上限，命令行可逐项覆盖。早期缓存缺少场长设置时按固定 105 m 处理。`viz_compare_frames.py --solver_cache` 使用求解缓存和结果中的场地尺寸绘图。

在本场比赛已冻结的 52 帧观测上复算联合场长场宽，可从 `joinestimate` 目录运行以下命令。`--condition held` 使用同一套留出规则移除部分观测后重新估计。

```powershell
$checked = "$data/joint_refine_result_spatial_width/bbox_checked"
& $py analysis/run_shared_width.py --condition full --match-result "$checked/hybrid/h10.npy" --length-mode joint --length-m 105 --width-mode joint --width-m 68 --near-weight strong --out "$trial/dimensions_full"
```

这批 52 帧的低权重联合估宽对照使用 `matching/hybrid/h10.npy` 和 `--near_weight strong`。新增匹配的残差乘 0.10，旧匹配保持 1。它与固定 65.5 m、原边线权重的同图对照均已导出。[实验报告](D:/work_data/virtualAds_data/joint_refine_result_spatial_width/index.html) · [实际匹配与相机图层](D:/work_data/virtualAds_data/joint_refine_result_spatial_width/visualization_52/index.html)

人物及物体遮罩直接使用每个 warmup NPY 的 `bboxes`（兼容 `bbox`），按 NPY 的 `index` 关联原图。框坐标为原图 `[x0,y0,x1,y1]`，四周留 7 px。两帧中任一端点落入遮罩即删除整条匹配，匹配分数、逐点残差权重同步筛除。该规则用于旧特征、空间补点、混合图及求解入口复核。

转播台标、比分和字幕单独屏蔽。这批数据的 `sift_broadcast_masks` 只补充逐帧复核的转播图形，PNG 的非零像素表示遮挡。对已逐帧核对滚动字幕的素材，按其实际出现情况屏蔽底部。[52 帧分帧记录](D:/work_data/virtualAds_data/sift_broadcast_masks/manifest.json) · [字幕掩码和 NPY 原框示例](D:/work_data/virtualAds_data/sift_broadcast_masks/qa_examples.jpg)

## 计算性能优化与复现

`SoccerLSD.crop_rotated_rect()` 限制旋转中间图右侧和下侧的输出范围，保留原来的全局坐标、两次插值及边界行为。为保持 OpenCV 的向量运算舍入一致，1920 px 等可对齐行宽保留完整的 128 列块和一个保护块；其他行宽保留完整宽度。当前 52 帧的全部真实 ROI 均已逐像素对照原始整图旋转实现。`utils.loss_func_offline()` 在每次残差求值内按帧索引复用相机矩阵和畸变参数，下次求值重新构造，避免使用旧参数状态。

这些实现默认用于当前离线流程。两阶段实验仍使用缓存 SIFT、共享场长和场宽、共享 PTZ 模型以及现有能量权重；原始数据和历史结果保留。运行记录和比较结果写入独立的 [runtime_optimization](D:/work_data/virtualAds_data/runtime_optimization/index.html) 目录。

以下命令在**新输出目录**中复现本机的旧、新代码对照。旧代码来自已保留的 `joint_refine_result_cached_sift/run_record`，新代码从当前项目冻结快照，两个版本在独立进程中加载。匹配图共用已有的 `h10.npy`，禁止新提取 SIFT。脚本固定 NumPy 2.2.6、数值线程 1 和逻辑 CPU 24；`--cpu` 可指定其他有效核心编号。计时包含两阶段求解、原图检测采样、加载和保存，匹配、进程启动及可视化单独处理。

```powershell
Set-Location E:/dev/virtualAds/joinestimate
$py = 'E:/dev/virtualAds/env/lightglue/Scripts/python.exe'
$trial = 'D:/work_data/virtualAds_data/runtime_optimization_replay'
& $py analysis/run_runtime_optimization.py prepare --out $trial
& $py analysis/run_runtime_optimization.py run-all --out $trial --cpu 24
& $py analysis/run_runtime_optimization.py compare --out $trial --cpu 24
```

`comparison.json` 和 `comparison.csv` 核对完整初值、固定观测、模型和能量设置、求解器选项、检测采样、最终参数、分块能量及公共采样集上的像素误差。`runtime_audit.json` 保存每次实际导入的源码路径和运行环境。细分验证分别在 `analysis/performance/validate_roi_crop.py`、`analysis/performance/validate_camera_cache.py`，永久回归测试为 `tests/detection/test_rotated_crop.py` 和 `tests/solver/test_camera_cache.py`。

本机同核、单线程的完整 52 帧复跑，正常初值的流程墙钟为 125.30 → 70.37 秒，机位正向扰动为 119.27 → 66.32 秒，均复用同一匹配图。正常组第一阶段求解 22.66 → 12.27 秒、检测采样（含读图）66.43 → 34.21 秒、第二阶段求解 35.14 → 23.05 秒。两组的全部最终参数、采样及误差指标逐元素一致；完整回归测试 51 项通过。单次复跑属于本机实测，不是多次统计均值。

当前两阶段入口默认用四个进程检测白线。每个进程使用自己的检测器和一个 OpenCV 线程，按帧号设置随机种子。可在 `analysis/run_two_stage.py` 传 `--detection-workers 1|2|4` 设置并行度，或用 `--detector-cpus` 指定各工作进程的逻辑核心。离线求解对固定的 SIFT 端点一次建立索引，按照当前参数逐帧计算反投影和目标图像投影，再以原帧对及双向顺序生成残差。

在相同的 52 帧和缓存匹配上，正常初值的流程耗时为 71.27 → 33.17 秒，机位正向扰动为 66.46 → 30.27 秒。检测阶段的经过时间见 `detection_wall_seconds`。并行进程记录的逐帧耗时会重叠。对照入口为 `analysis/run_parallel_batch_study.py`，其 `prepare` 与 `run` 均支持 `--variant baseline|optimized`，`run` 分别指定 `--case raw_original` 或 `--case mount_plus`。在同一个新目录 `--out` 下运行两组后，用 `compare` 核对实际观测、标定和像素误差。[四进程与 SIFT 批处理实测](D:/work_data/virtualAds_data/runtime_parallel_batch/index.html)

在两阶段计划中指定 `"partial_jacobian": true` 可启用局部数值差分。求解器按同一稀疏列分组和步长扰动参数，复用本次基点的加权残差，只更新对应观测的行。各阶段一次建表的耗时、累计求导时间及求导次数见 `model.json` 的 `partial_jacobian_stats`。实验入口为 `analysis/run_partial_jacobian_study.py`。它采用与上段相同的 prepare、run、compare 命令和初值选择。测试在两版上使用相同的四个独立检测子进程及临时文件传输，两组的所有原图均重新检测。[分阶段耗时与逐帧逐线误差](D:/work_data/virtualAds_data/runtime_partial_jacobian/index.html)

## 二阶段圆周关键点法向约束的 A/B 对照

同一场比赛的 A、B 各 52 帧分别标定。每批使用同一组输入帧、已匹配的 SIFT、机位初值及一次 k1 畸变曲线，开启自动 T/L 判定、共享场长场宽和两侧弧心估计。在相同输入上分别调用下列两次。两组一阶段参数、二阶段检测像素及阶段间权重一致。点的编号、残差定义和返回字段见[接入说明](../INTEGRATION.md)。

```python
from joinestimate import calibrate_keyframes

options = dict(matches=matches, tripod_init=tripod, distort_init=lens,
               auto_junctions=True, detection_workers=2)
baseline = calibrate_keyframes(frames, **options)
normal = calibrate_keyframes(frames, **options, curve_keypoint_normals=True)
```

白线误差为冻结的原图漆心到带畸变投影轮廓的平均距离，单位 px。另在选定帧去掉相应曲线白漆及直接相关的圆周网络点，保留圆心、其他标线及 SIFT，重新比较两种解。每批罚球弧选取已有原图复核的 10 帧，中圈按有检测的帧序每四帧取一帧。

| 曲线 | 全量复核点数 | 二维 → 法向 | 留出复核点数 | 二维 → 法向 |
|---|---:|---:|---:|---:|
| 中圈 | 43 | 3.749 → 2.407 | 11 | 4.060 → 2.780 |
| 左罚球弧 | 10 | 1.012 → 0.765 | 10 | 1.005 → 0.869 |
| 右罚球弧 | 10 | 2.333 → 2.083 | 10 | 2.319 → 2.003 |

中圈全量复核在 A、B 均改善。罚球弧每侧每批仅有 5 个复核点，B 左弧全量误差从 0.772 增至 0.908 px，A 右弧从 2.337 增至 2.372 px。两批全量解的左弧心绝对差从 7.5 增至 10.0 cm，右弧心从 5.3 降至 3.4 cm，机位 Y 从 0.695 降至 0.638 m，场宽从 0.572 增至 0.589 m。在共有的 `focal/height` 区间 3.778–6.974 上，两批 k1 曲线的平均绝对差从 0.0138 增至 0.0168。这些参数差衡量对两批选帧的敏感性，现场无实测真值。生产默认沿用二维关键点约束。
