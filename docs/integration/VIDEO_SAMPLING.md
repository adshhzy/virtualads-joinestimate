# 从整场录像扩充主镜头关键帧

运行子包位于 `joinestimate.video_sampling`，支持作为业务代码库的子目录整体引入。输入为完整录像、已有预热帧及其联合估计、SIFT 匹配，以及宿主提供的人物和转播图形遮罩。输出为扫描审计、覆盖不同焦距与朝向的新增关键帧、与参考帧的匹配，以及包含全部参考帧的联合标定。

## 帧号与坐标

模块使用录像的零基解码帧号作为唯一 ID。上游预热 ID 与录像索引不同的情况下，调用前须用内容核验过的映射同时转换帧 ID、相机结果 ID 和匹配边的两个端点。全局三维地标保留输入模板的名义坐标，使用当前估计的相机作为参考相机初值。

所有 SIFT、bbox、字幕遮罩和白漆坐标都在带畸变原图中。PTZ 顺序为 `[fovy, pan, tilt]`，单位弧度。共享 `tripod_params` 中的 roll 使用原系统的度数。焦距曲线的自变量为 `K[0,0]/H`。

## 处理流程

1. `features.ReferenceMatcher` 对参考图构建描述子检索索引。FLANN 检索候选视图，再调用 SIFT LightGlue 建立精细对应，按双方像素网格保留分散的匹配。参考像素要落在实际场长宽内，并通过人物、字幕和草地邻域过滤。
2. `pipeline.scan_video` 顺序读取录像，默认每 2 秒处理一帧。草地颜色预筛选通过后，调用人物/字幕遮罩提供者和参考匹配器。扫描目录保存逐帧成功及失败的原因，支持同配置恢复。
3. `ptz.fit_candidate_ptz` 固定共享机位、roll 和畸变多项式，每次按试探 fov 更新本帧 k1，求解三个 PTZ 参数。Homography RANSAC 清理初始对应，多个初值的有界鲁棒求解后，用几何预筛后的空间留出诊断、双向像素误差、有效匹配数和跨度检查结果。
4. `selection.select_keyframes` 从通过几何检查的候选中按 log-zoom、pan、视频时间分桶，默认选最多 300 帧，优先覆盖稀缺焦段。宽窄视角可超出参考焦距区间。
5. `pipeline.load_selected_frames` 按原录像索引重新读取原始像素。新帧没有网络全局点时，`kpidx` 为 `(0,)`，`pts3d` 与 `pts2d` 分别为 `(0,3)`、`(0,2)`。相机初值、参考匹配、人物框及字幕遮罩送入原有两阶段联合接口，重新检测白线，联合估计共享参数及全部帧的 PTZ。

## 接口

```python
from joinestimate.video_sampling import calibrate_video_keyframes, ScanConfig, PTZFitConfig

expanded = calibrate_video_keyframes(
    video_path,
    reference_frames,
    reference_matches,
    reference_calibration,
    output_dir=scan_directory,
    mask_provider=mask_provider,
    reference_mode="reextract",  # 本场历史 CUDA SIFT 缓存与新 OpenCV SIFT 不兼容
    scan_config=ScanConfig(interval_seconds=2.),
    fit_config=PTZFitConfig(),
    max_new_frames=300,
    distortion_degree=3,
    auto_junctions=True,
    curve_keypoint_normals=True,
    visualization_dir=gallery_directory,
)
result = expanded.calibration
print(result.distort_params, result.pitch_width_m, result.pitch_length_m)
```

复制为业务子目录时使用宿主的相对包路径，例如 `from virtualads.calibration.ptz_joint.video_sampling import calibrate_video_keyframes`。`ReferenceMatcher`、`ScanConfig`、`PTZFitConfig`、`scan_video`、`load_selected_frames`、`select_keyframes` 及遮罩辅助函数也从此子包公开导出，按宿主的包路径延迟加载。

参数 `reference_calibration` 为已有的 `CalibrationResult`。扫描固定使用其中的机位、roll、畸变曲线和参考相机。最终联合估计以这些值及已估计的场长宽为初值，继续优化。输入的 `gbpts_3d/pts3d` 描述名义模板，与原二维观测和匹配边一起传给联合接口。结果中按估计尺寸更新的三维坐标供后续渲染和在线估计使用。参考 ID、相机矩阵、图像分辨率、全局观测和匹配形状在扫描前校验，加载新增帧后再次校验合并输入。

`distortion_degree` 指定最终重新拟合的多项式次数，升阶在现有曲线前补零。降阶在参考帧的实际 `fx/H` 上重新拟合初始曲线，参考焦距种类不足时明确报错。`detection_workers`、`device`、`auto_junctions`、`curve_keypoint_normals`、`estimate_penalty_arc_center_offsets`、`export_dir`、`visualization_dir` 传给 `calibrate_keyframes`。弧心偏移沿用原联合接口的默认初值并重新估计。

返回的 `VideoCalibrationResult` 包含四个字段。`calibration` 是全批次的新 `CalibrationResult`，`selected_frame_ids` 是新增录像帧号，`coverage` 汇总焦距、pan、时间覆盖，`scan_directory` 是扫描目录。没有新增合格帧时抛出 `ValueError`。

`mask_provider(image_bgr)` 返回字典，包含原图 `bboxes` 和布尔 `sift_mask`，True 表示排除。`UltralyticsPersons` 可加载本地 COCO 模型，`exclusion_mask` 组合人物和转播图形矩形。完整遮罩同时供 SIFT 和白线检测使用。宿主可以传入自己的语义遮罩，合并后以 packbits 保存，重新加载时逐像素还原。自定义提供者通过 `signature` 字典或无参数方法记录模型文件、阈值和规则版本，闭包及外部配置也在其中声明。扫描恢复会校验提供者、匹配器、PTZ 和几何源码指纹以及参考数据，源码或设置变化使用新目录。

参考描述子与新提取器须兼容。高层 `calibrate_video_keyframes` 默认使用 `reference_mode="reextract"`，直接从参考原图提取与查询端一致的 SIFT，也支持参考帧没有缓存特征。确认缓存使用兼容提取器时，可显式传 `reference_mode="cached"`。单独创建 `ReferenceMatcher` 时，其默认模式为 `cached`。本次比赛的历史缓存来自 CUDA SIFT，同帧实测与 LightGlue 内置 OpenCV SIFT 的描述子匹配不足，示例明确使用 `reextract`。该选项配置内部新建的匹配器，传入 `matcher=` 时以该实例自己的配置为准。统一提取用于视频检索参考索引，原预热全局观测和原 SIFT 匹配图继续参与最终联合估计。

当前完整录像实验的自定义 `ReferenceMatcher` 先提取 8192 个候选点，再按遮罩、实际球场区域和像素网格筛选为最多 2048 个分散有效点。需要这些细节时，可预先用已估计的相机更新参考记录副本，再创建相应配置的 `ReferenceMatcher`，通过 `matcher=` 注入。

视频检索要求运行环境可导入 `lightglue`，并具备其 SIFT/LightGlue 权重与 PyTorch、OpenCV、NumPy、SciPy。`UltralyticsPersons` 使用的 `ultralytics` 是可选依赖，在调用该人物检测器时按需导入。宿主也可自行提供 `mask_provider`。模型文件由调用方配置本地路径。

### 用更新后的共享参数复核指定录像帧

旧畸变曲线外推导致候选被拒绝时，可以在一次扩充联合完成后复核指定录像帧。`ScanConfig.frame_indices` 接受非空、唯一、非负整数序列，按录像的零基帧号解释。ID 可选择录像及配置的 `[start_seconds, stop_seconds)` 时间范围内的任意帧。内部按帧号排序，逐个 seek/read。默认 `None` 使用顺序解码和等间隔采样，同版实现、同配置的扫描目录可继续恢复。

```python
from joinestimate.video_sampling import ReferenceMatcher, ScanConfig, scan_video, load_selected_frames

# 更新参考相机，但保留原图、名义全局三维点和原始 ID。
updated_references = [
    dict(frame, **{key: updated_result.cameras[frame["index"]][key]
                   for key in ("K", "w2c", "dist_coeffs")})
    for frame in reference_frames
]
updated_matcher = ReferenceMatcher(
    updated_references, reference_mode="reextract", device="cuda",
    pitch_length_m=updated_result.pitch_length_m,
    pitch_width_m=updated_result.pitch_width_m,
)
rechecked = scan_video(
    video_path, updated_references,
    updated_result.tripod_params, updated_result.distort_params,
    matcher=updated_matcher, mask_provider=mask_provider,
    output_dir=recheck_directory,  # 新共享参数使用新目录
    config=ScanConfig(frame_indices=tuple(rejected_recording_ids)),
)
accepted = [row for row in rechecked if row["accepted"]]
extra_frames, extra_matches = load_selected_frames(video_path, recheck_directory, accepted)
```

候选经过草地、遮罩、匹配和固定共享参数 PTZ 检验。输出 `scan_complete.json` 记录 `sampling_mode="frame_indices"`、`requested_frame_indices`、`requested_frame_count` 和 `full_recording_scan=False`。恢复使用相同目标集合，损坏或缺失的候选重读相应目标。加载阶段验证请求 ID 属于目标集合。共享参数、参考相机或匹配配置改变时，使用新输出目录分别记录各次模型及判断。新增观测可以与原参考帧及匹配图合并，再传给 `calibrate_keyframes`。

## 选中帧的遮挡复核

分步接入时，可在 `load_selected_frames` 之后增加一次高分辨率人物检测，并调用 `large_field_objects(frame, pitch_length_m, pitch_width_m)` 检查投影球场范围内的大块非草色区域。该函数返回原图 xyxy 框和审计字典。内部先用形态学处理去掉细白线，再按连通区域的面积、尺寸与填充率识别大遮挡。`pitch_mask` 提供按当前相机和畸变投影的球场区域。两者都从当前业务包的 `video_sampling` 子包导出。

将额外框和已有遮罩通过 `exclusion_mask` 合并，按新遮罩过滤匹配的两个端点，再用同一共享模型调用 `fit_candidate_ptz` 复核。通过的帧与匹配可以交给 `calibrate_keyframes`。本次录像的最终选帧使用 1920 分辨率、0.10 置信度的人物检测，配合大遮挡检测，排除了抽检中出现的小人物和开场旗帜上的误匹配。场长宽参数使用该轮共享模型的估计值。

高层 `calibrate_video_keyframes` 组合一次扫描、覆盖选择和联合估计。针对旧曲线外推造成的候选遗漏，本次整场实验另外组合了宽角曲线初始化、指定帧重扫和最终遮挡复核，各次固定共享模型及候选来源分别保存在审计中。

## 验证与边界

`quality.holdout_median_px/holdout_p90_px` 记录几何预筛后的空间留出诊断。全部匹配先参加 Homography RANSAC 和初值生成，再将部分图像格子的点排除于 PTZ 训练，计算留出误差。最终重拟合使用全部通过门限的点。独立验收使用另行冻结的观测。`holdout_count` 统计匹配行，`unique_holdout_count` 统计去除跨参考重复后的查询像素轨迹，`inlier_fraction` 的分母是 RANSAC 后的独立查询点。非法相机矩阵、共享参数、初值、数组形状或配置抛出 `ValueError`，点坐标或匹配分数中的非有限值按对应行剔除。

扫描中的低 SIFT 误差支持对应点符合固定镜头的 PTZ 模型。对仅有平面球场对应的画面，共心投影中的平移会抵消，极近机位也可能得到近似解。应结合实际白漆投影、跨时段结果和共享参数的变化检查最终标定。参考焦段以外的候选会使用已有畸变曲线外推，这些候选须在扩充联合后再评估。

调用中的草地阈值、像素阈值和容量均为工程配置。数据稀缺的焦段记录实际接受与拒绝数量，审计文件可用于查看哪些时段或画面缺少可验证的静态纹理。

## 本场录像验收

2026-11-18 使用 1920×1080、25 fps、8223.28 秒录像，每 2 秒采样，共检查 4112 帧。原始 A/B 预热合计 104 帧，其业务 ID 经内容验证映射为录像帧号。首次固定模型扫描接受 1488 帧，扩充曲线后对 220 帧定点复核，候选池增至 1574 帧。按焦距、pan 和时间预选 360 帧，强化遮罩后统一固定共享参数复核，最终选 300 帧，与原预热组成 404 帧、2449 条 SIFT 边。

本机结果位于 `D:/work_data/virtualAds_full_video/final_video_fit`，统计、曲线和 29 帧原图对照位于同级 `final_video_summary`。比赛专用执行脚本位于 `E:/dev/virtualAds/research/full_video_calibration`，最终入口为 `final_fit.py`。参考特征使用统一 OpenCV SIFT 索引，原预热匹配同时参与拟合。两次拟合使用现有联合能量配置，`auto_junctions=True`、`curve_keypoint_normals=False`。

一次模型为 `k1(x)=0.3652982858*x-0.7175495062`。三次模型的降幂系数为 `[0.000042318364, -0.017348882863, 0.475024549525, -0.843929946285]`，其中 `x=fx/H`。三次拟合后垂直 FOV 覆盖 6.68°–37.62°，场长 103.126 m、场宽 64.149 m、机位 Y 87.377 m。20°–35°的过渡焦段相对稀疏，主要为正中视角。

下表使用原 A/B 图像上的固定复核白漆及跨批留出 SIFT，单位均为像素。这些复核点覆盖原预热视角，新宽角区仍需要独立测点验证。

| 复核指标 | 原 104 帧一次 | 404 帧一次 | 404 帧三次 |
|---|---:|---:|---:|
| 全部 129 个白漆点 | 3.047 | 2.559 | 2.564 |
| 近侧边线 42 点 | 3.157 | 1.358 | 1.427 |
| 中圈 43 点 | 3.709 | 3.248 | 3.143 |
| 跨批 SIFT 3466 对 | 2.367 | 1.981 | 1.971 |
| 右禁区前沿 3 点 | 2.025 | 5.308 | 6.025 |
| 中场直线 4 点 | 2.252 | 6.672 | 6.462 |

一次和三次的联合标定调用分别耗时 221.9 秒和 232.8 秒，计时范围涵盖两阶段求解、白线检测及阶段间处理。两者由 `ftol` 停止。全局网络点重投影均值从约 8.78 px 升至约 10.28 px，SIFT 项约占二阶段代价的 94%。近侧线及中圈的改善伴随禁区前沿、中场直线的退步。两条新曲线在共同完整焦段的理想图角位移差均值为 4.06 px。当前验收支持报告这些区域差异及曲线差异，主镜头身份还需结合白线与跨时段一致性核查。

代码回归覆盖视频采样恢复、遮罩回放、指定帧复核、参考描述子兼容、PTZ 输入校验、覆盖选择及业务子包嵌入。完整测试集 143 项通过，源码部署 ZIP 收录运行子包。
