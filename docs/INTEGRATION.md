# 两阶段联合标定接入说明

宿主在收齐同一比赛、同一 PTZ 机位的预热帧后，同步调用一次 `calibrate_keyframes`。需要单独生成或复用帧间匹配时，先调用 `match_keyframes`，将返回的列表作为 `matches` 交给标定器。匹配、两次求解和中间的白漆检测都消费内存对象。成功返回后，按原视频帧号取得二阶段相机。[标定入口](../joinestimate/calibration_api.py) · [输入与返回类型](../joinestimate/frames.py)

高层接口仍采用 `focal / height` 畸变曲线。底层新增的 `fovy_rad` 对照选项、系数保存标签及在线消费限制见 [畸变曲线自变量](models/DISTORTION_VARIABLE.md)。

## 嵌入业务代码库

复制仓库内层的整个 `joinestimate/` 目录到宿主的 Python 包，保留里面的 `__init__.py` 和子目录。外层目录名可改为合法的 Python 包名。例如放在宿主的 `virtualads/calibration/ptz_joint/` 时，安装或正常启动宿主后，可从以下路径直接导入。

```python
from virtualads.calibration.ptz_joint import calibrate_keyframes, match_keyframes
from virtualads.calibration.ptz_joint import CalibrationResult, global_world
```

宿主同级模块 `virtualads/calibration/warmup.py` 也可以写 `from .ptz_joint import calibrate_keyframes`。包内的检测子进程、匹配、求解、导出和图库按当前模块的完整包名解析。业务只需让宿主自身按常规方式可导入，启动目录可以在仓库外。若用 Git 子模块引入整个仓库，宿主同样从子模块根导入，例如 `from virtualads.vendor.ptz_joint import calibrate_keyframes`。选择一种接入路径并在宿主代码中统一使用。

保留 `joinestimate` 目录名并将其作为顶级包部署时，可直接 `from joinestimate import calibrate_keyframes`。仓库根的历史 `calibration_api`、`utils` 等入口和文件 CLI 供既有离线脚本继续使用。宿主可继续使用自己的同名模块。[运行包源代码](../joinestimate/) · [在线部署 ZIP](../online_integration/joinestimate_online_integration.zip)

VirtualAds 示例的 `init_key_frame_online_process.py` 与运行包放在同一目录时优先导入同一业务包下的 `.joinestimate`，原来的顶级 `joinestimate` 布局也可使用。若把运行包改名或放在其他位置，将示例中读取标定函数的导入改为宿主实际包路径即可。示例自身的 `utils`、`utils_dir` 是 VirtualAds 业务依赖，由业务工程提供。启动时仍使用原有的机位 checkpoint 判断。[宿主调用示例](../online_integration/init_key_frame_online_process.py)

匹配、白线检测、球场坐标和求解实现分别位于运行包的 `matching`、`detection`、`geometry` 和 `solver` 子包。已有工程可从公共包入口取得 `ResultPitch`、`physical_wireframe`、`PITCH_GEOMETRY_VERSION`，标注接口类型可从同一入口导入 `KeyframeInput`、`MatchFrameInput`、`SiftMatch` 和 `CalibrationResult`。[匹配](../joinestimate/matching/) · [白线检测](../joinestimate/detection/) · [球场几何](../joinestimate/geometry/) · [联合求解](../joinestimate/solver/)

## 环境与模型

使用 Python 3.12 或以上版本。在仓库根执行 `python -m pip install .` 安装标定包。如果本进程还要运行匹配，执行 `python -m pip install ".[matching]"` 安装 PyTorch 和 NetworkX，另由宿主提供 LightGlue 及模型权重。直接复制源码时，在宿主环境中准备所用功能的依赖。已验证的包版本见[完整环境清单](../requirements-calibration.txt)，最小依赖和扩展声明见[打包配置](../pyproject.toml)。

| 输入条件 | 需要准备的组件 |
|---|---|
| 宿主已经提供帧间对应和全局点 | 基础标定依赖，直接传 `matches`。 |
| 已有同一种局部特征，标定前需要匹配 | PyTorch、NetworkX。默认匹配器还需上游 LightGlue，或通过 `matcher=` 提供兼容且已加载的匹配器。自动匹配使用与点类型对应的权重，可在 CPU 或 CUDA 上运行。 |
| 需要从图像生成 SuperPoint 特征 | 宿主提供已加载的 SuperPoint 前端和权重，前端需支持 `run(gray)`，返回 `(points, descriptors, heatmap)`。 |
| 需要 PnLCalib 网络地标或渲染广告 | 宿主分别提供 PnLCalib 检测器或 VirtualAds 渲染器。白线检测使用本包的 SoccerLSD。 |

## 系统调用

需要从整段录像扩充预热视角时，可调用同包下的 `video_sampling.calibrate_video_keyframes`。该模块先固定已有共享参数检验候选 PTZ，再按焦距、朝向与时间覆盖选帧，最后将新帧及参考帧送入本接口联合估计。遮罩由宿主提供，录像帧号和原有匹配端点需要在调用前统一。[视频输入、选帧与输出契约](integration/VIDEO_SAMPLING.md)

以下示例采用上面的宿主包名。默认匹配器按特征类型选择 SIFT 或 SuperPoint 权重。已验证的 LightGlue 提交为 `5a650c444718caffc2669dc0094cde908f42dd73`。[LightGlue 源码](https://github.com/cvg/LightGlue/tree/5a650c444718caffc2669dc0094cde908f42dd73)

```python
from virtualads.calibration.ptz_joint import calibrate_keyframes

def calibrate_warmup(records, images_by_id, graphics_by_id, tripod, *, matches=None):
    frames = []
    for record in records:
        fid = int(record["index"])
        frames.append(dict(record, image_bgr=images_by_id[fid],
                           sift_mask=graphics_by_id.get(fid)))
    return calibrate_keyframes(
        frames, tripod_init=tripod, matches=matches,
        auto_junctions=True, detection_workers=4,
    )
```

`records` 是本批关键帧记录，`images_by_id` 是解码器保留的原始 BGR 帧，`graphics_by_id` 是业务提供的字幕、台标等遮罩字典。省略 `matches` 时，标定器从记录中读取同一种局部描述子。未标注类型的旧记录按 SIFT 处理。已持有通过几何检验的匹配时，直接传 `matches`。两种调用都经过遮罩复查、点约束求解、按新相机检测白线和第二次联合求解。

### 批次及可选参数

| 参数 | 类型、默认值和用途 |
|---|---|
| `frames` | 至少两个关键帧的序列，同一机位、同一球场、同一原图分辨率。调用期间由宿主保持输入有效。传入的顺序用于求解，帧号可以不连续、乱序。 |
| `tripod_init` | 可选 `(4,)`，顺序为世界坐标 `[x_m, y_m, z_m, roll_deg]`。可直接传检查点的数组。省略时由各帧初始光心的均值和零 roll 起步。此项是可优化初值。 |
| `distort_init` | 可选 `(C,P)`，一行是 k1，多一行是 k2。每行有 P 个按降幂排列的系数，变量是 `fx / H`。省略时从逐帧初值拟合 k1，最高三次，独立焦距不足四个时降低阶数。 |
| `pitch_length_m`、`pitch_width_m` | 共享长宽初值，默认 105 m、68 m。两阶段都联合优化，搜索范围分别为 [90,120] m、[60,75] m。 |
| `estimate_penalty_arc_center_offsets` | 布尔值，默认 `True`。二阶段同时估计全批共享的左、右罚球弧纵向圆心偏移。传 `False` 可固定两侧偏移为零，同时保留罚球弧检测、采样和残差。 |
| `matches` | 可选匹配记录序列。传入时逐帧可以省略 `loc_feats`。省略时从原始缓存描述子运行 LightGlue。 |
| `post_stage1_filter` | 默认 `True`。用一阶段拟合后的相机和球场评估全局点及每个 SIFT 对应，为二阶段确定残差乘数。传 `False` 可复现沿用原始权重的流程。 |
| `post_stage1_global_px`、`post_stage1_sift_px` | 1080p 下的全局点、SIFT 软降权阈值，默认分别为 8 和 16 px。接受有限正数，按原图高度缩放。 |
| `post_stage1_global_reject_px` | 地面直线交点进入白漆冲突检查的阈值，默认 65 px（1080p），须为不小于全局软阈值的有限数。传 `None` 仅做软降权。 |
| `auto_junctions` | 布尔值，默认 `False`。设为 `True` 启用二阶段地面 T/L 点自动判定，仅用本批内存输入。VirtualAds 宿主示例通过 `config.joinestimate_auto_junctions = True` 启用。 |
| `curve_keypoint_normals` | 默认为 `False`。开启后，二阶段对指定中圈及罚球弧网络点使用图像法向约束。见[约束定义](#左右罚球弧)。 |
| `visualization_dir` | 默认为 `None`。指定目录时，拟合后直接生成完整对照图库。 |
| `export_dir` | 可选目录路径（字符串或 `Path`），默认 `None`。指定时，二阶段拟合成功后同步写入 `<export_dir>/calibration_viz.zip`，供 `viz_compare_frames.py` 读取。 |
| `reviewed_corners` | 默认空。每条包含 `frame`、`key_id`、`target`（标称 XYZ，米）、`paint`（原图 XY，像素）。复核接口支持地标 1、4、5、24、25、28，在该帧已有观测上替换坐标，残差乘数设为 √2。已由上游完成替换的，可直接传逐帧 `pts2d` 和 `observation_weights`。 |
| `detection_workers` | 1、2 或 4，默认 4。1 在调用进程中处理图像。2、4 使用 spawn 工作进程，按帧通过进程间通信传 BGR 数组，收回采样点。Windows 脚本用 `if __name__ == "__main__":` 保护启动入口。多进程传图会产生内存复制。 |
| `device`、`matcher` | 仅生成匹配时使用。默认在可用的 CUDA 设备上运行，否则使用 CPU。可传 `device="cuda:0"` 和同设备、同特征类型的 LightGlue 实例。自动加载使用 LightGlue 的权重下载和缓存机制。 |

### 单帧 KeyframeInput

数值几何字段使用 CPU 数组或可转换的数值序列。像素原点在图像左上角，点按 `(x,y)` 排列，图像数组按 `(H,W)` 排列。球场中心为世界原点，x 沿场长、y 沿场宽，地面 z=0。本模板中高于球场的机位 z 为负。

| 字段 | 形状及含义 |
|---|---|
| `index` 或 `frame_id` | 唯一、非负整数，使用原视频帧号。 |
| `image_bgr` | CPU NumPy `uint8[H,W,3]`，原始、带畸变的 BGR 画面。两阶段均使用这套像素坐标。 |
| `K`、`w2c`、`dist_coeffs` | 初始内参 `(3,3)`、世界到相机齐次变换 `(4,4)`、该帧的 OpenCV 畸变向量（1 至 5 项，依次 k1、k2、p1、p2、k3）。拟合 PTZ 的内参采用方形像素、零斜切、主点 `(W/2,H/2)`。 |
| `kpidx`、`pts3d`、`pts2d` | 逐行对应的 `N` 个整数 PnL ID（0…56）、`(N,3)` 标称 105×68 m 模板世界坐标、`(N,2)` 原图观测。接受 `gbpts_3d`、`gbpts_2d` 别名。求解器每次迭代按当前共享长宽重建物理坐标。某帧缺少全局点时使用相应形状的空数组。 |
| `observation_weights` | 可选 `(N,)` 非负逐点残差乘数，默认 1。网络检测或已经复核的坐标均由宿主提供。 |
| `bboxes` 或 `bbox` | 可选 `(B,4)` 原图 xyxy 人员及物体框，支持单框和空列表。SIFT 每侧外扩 7 px，白漆检测使用原始框。 |
| `sift_mask` | 可选 `(H,W)` 布尔或整数数组，非零表示排除。它与人员框合并，用于筛选 SIFT 匹配的两个端点，也提供普通直线和罚球弧的原图排除区域。业务可在此处提供本路转播的图形位置。 |
| `loc_feats` 或 `loc_feat` | 自动匹配必需。同一批使用同一种特征。共用 `keypoints (M,2)`、`image_size (2,)`（W,H）及可选 `local_features_mask (M,)`。SIFT 省略标签或设 `feature_type="sift"`，另需 `descriptors (M,128)`、`scales (M,)`、弧度制 `oris (M,)`。SuperPoint 设置 `feature_type="superpoint"` 并传 `descriptors (M,256)`。数组可带前导批次维 1，支持 NumPy 与 CPU/CUDA Torch。 |
| `pan_deg` | 可选原记录的水平转角（度），用于左右方向的部分重叠选边。缺省时按本数据约定从初始外参推导。 |

光轴近邻分支在 5° 范围内为每帧提名最多 3 帧，使用已有的 `local_features_mask`。空间分支按可见球场重叠选帧对，从完整缓存里按球场网格筛选特征，两端都排除遮挡。

复现本场 52 帧时，可在输入适配层从 `virtualads.calibration.ptz_joint.matching.sift_occlusions` 导入 `frame_occlusions`，调用 `frame_occlusions(records, broadcast_mask_dir)` 一次性取得原方案的完整遮罩，然后按 ID 传入 `sift_mask`。历史逐帧 PNG 只存附加图形，这个适配器还合并了固定台标区域和字幕复核结果。其他比赛由宿主提供各自的完整图形遮罩。

### 可选的 PnLCalib 全局点补录

宿主已加载 PnLCalib 检测器时，可在调用标定前批量补录缺少全局点的记录。直接调用 `calibrate_keyframes` 仍沿用宿主提供的记录。补录函数返回按原顺序排列的新字典，图像和未替换的数组由宿主继续持有。完整的非空全局点记录默认保留，包含原坐标和观测权重。需要显式替换时传 `replace_existing=True`。

```python
from virtualads.calibration.ptz_joint import attach_pnlcalib_keypoints, calibrate_keyframes

frames = attach_pnlcalib_keypoints(records, detector, confidence_threshold=0.3434, batch_size=4)
result = calibrate_keyframes(frames, tripod_init=tripod, matches=matches)
```

检测器由宿主实例化。`detector.predict(images_bgr, *, confidence_threshold=...)` 按输入顺序为每张原始 BGR 图像返回一项字典，各项包含 `kpidx (N,)`、`pts2d (N,2)` 和 `confidence (N,)`。`kpidx` 使用模型通道的零基整数 ID，`pts2d` 使用原图像素，`confidence` 使用 `[0,1]` 的检测置信度。图像预处理、缩放还原、设备和权重加载由检测器处理。补录后仍可使用原帧的初始相机、遮罩和 SIFT 记录。

标定使用标准地标 ID `0…56`，把这些 ID 映射到本包标称球场坐标。ID 11、14、15、18 对应球门横梁，`z=-2.44 m`。ID 51 使用中圈半径 `9.15 m`。独立处理已缓存检测时，可调用 `pnlcalib_world_points(kpidx)` 构造对齐的 `(N,3)` 坐标。补录记录中的 `pnlcalib_confidence` 仅用于诊断和阈值筛选，新增点的 `observation_weights` 均为 1。额外的辅助 ID 写入 `pnlcalib_unsupported_ids`。[补录实现与检测器契约](../joinestimate/detection/pnlcalib_keypoints.py)

### 独立匹配接口 match_keyframes

`match_keyframes(frames, *, device=None, matcher=None)` 同时搜索光轴近邻和球场部分重叠的帧对，返回带原图像素坐标和权重的匹配记录。可复用缓存 SIFT 或 SuperPoint 描述子。两个分支都检查人员和字幕遮罩。SuperPoint 使用提点策略复查场界；SIFT 光轴分支沿用宿主的 `local_features_mask`。上游已有匹配时直接传 `matches`。

#### 仅按球场模板和显式遮挡提点

使用最新 SuperPoint 预热配置时，先在画外保留约 32 px 纹理，再按实际场界、人物和字幕遮罩后筛，每帧最多 1024 个点。LightGlue 根据 `feature_type="superpoint"` 选择专用权重。[完整配置、提点和复用示例](integration/LOCAL_FEATURES.md#仅按球场模板和显式遮挡提点)

### 一阶段后的几何一致性检查

第一阶段完成后，系统按拟合的场长、场宽和逐帧带畸变相机重新检测白漆，同一次检测既提供二阶段线约束，也提供全局交点核查依据。全局点的分数为检测位置与一阶段投影的欧氏像素距离。SIFT 将两端视线分别投影到对方帧，取双向欧氏像素误差的均方根。光轴近邻和部分重叠匹配沿用各自的初始残差乘数。[一致性检查实现](../joinestimate/solver/stage1_consensus.py)

普通直线沿带畸变的投影建立搜索区域，在原图上读取可见白漆中心。检测使用人员框和宿主提供的转播遮罩，输出仍为原图浮点像素坐标。中圈、罚球弧和近侧线使用各自的采样方法。磁盘回放可用 `SoccerLSD(ordinary_sampling="legacy")` 对照旧版普通直线检测。[白漆检测](../joinestimate/soccer_lsd.py)

所有像素阈值按原图高度乘以 `H/1080`。在 1080p 下，分数 `r` 超过全局 8 px 或 SIFT 16 px 时，将原残差乘数乘以 `sqrt(t/r)`，其中 `t` 为对应软阈值。几何有效、低于或等于软阈值的点保留原乘数。相机后方的投影和原有零权继续按零权处理。各乘数在二阶段固定，点坐标和顺序保留。

全局偏差严格大于 65 px 时，只有可见的固定地面交点才可能被排除。程序在去畸变像素上拟合与该地标相交的具名白线，要求至少有三个分离的有效漆心，沿线跨度至少 40 px，最大法向离散不超过 4 px。检测点及白漆支撑都排除人员框和 `sift_mask`。若一阶段投影距其中一条受支撑的同名线不超过 12 px，而网络点距该线至少 18 px、且比投影多偏至少 10 px，则将该观测的残差乘数置零。无可靠同名线、超出实际采样范围、圆弧或非地面地标均保留软权重。通过 `reviewed_corners` 显式标识的复核交点同样保留软权重；只传替换后的坐标及权重不会标识复核身份。

复现前版软降权配置时，显式传入 `post_stage1_global_px=25, post_stage1_sift_px=12, post_stage1_global_reject_px=None`。设 `post_stage1_filter=False` 则二阶段直接使用原始点权重。新默认基于同一场比赛的两批采样选定，跨比赛使用可用下列报告核对实际影响。

```python
audit = result.stage2["post_stage1_filter"]
if audit["enabled"]:
    for name in ("global", "sift"):
        group = audit[name]
        print(name, group["downweighted"], group["active_before"], group["p90_px"])
    for point in audit["global"]["candidates"]:
        if point["reason"] == "paint_conflict":
            print(point["frame_id"], point["key_id"], point["error_px"], point["lines"])
weights = result.matches[0]["stage2_residual_weights"]
```

`total` 是该类观测数量，`active_before/active_after` 是非零乘数数量，`downweighted` 包含本次降至零的点。`global.hard_rejected` 仅统计因白漆冲突排除的点。`global.candidates` 逐个列出超出硬阈值的有效候选、原始行号、地标 ID、判断依据和同名线法向距离。中位数和 P90 使用原来有权、能投影到相机前方的观测。`mass_before/mass_after` 是原、新乘数的平方和。关闭时报告为 `{"enabled": false}`。标准求解报告中的全局点与 SIFT 像素均值继续按原观测集合评估，供开关前后比较。

### 预热中的自动地面 T/L 点判定

在 `calibrate_keyframes(..., auto_junctions=True)` 中，一阶段仍使用宿主的全局点与 SIFT。进入二阶段前，对模板中由两条具名直线相交的地标，用一阶段的实际场长、场宽和带畸变相机预测两条线在原图中的方向，从网络观测及邻近的预测位置搜索白漆。检测读取原始帧，在人员框、字幕等遮罩外识别两侧有草地支撑的亮脊，用多个截面拟合各臂，并检查 T 点贯通方向、L 点终止方向和边界可见性。各动作按输入地标行对齐。[像素判定](../joinestimate/detection/auto_junctions.py) · [二阶段观测装配](../joinestimate/solver/junction_observations.py)

| 动作 | 二阶段使用的约束 |
|---|---|
| `keep` | 沿用输入的二维坐标和现有权重。遮挡、证据不足或无法确认线的归属时可以出现该动作。 |
| `intersection` | 用两条白漆中心线的交点替换二维观测，两方向均计入误差。 |
| `normal` | 只使用具名白线的图像单位法向。若 `p` 为当前投影、`q` 为漆线锚点、`n` 为该法向，像素残差为 `n · (p − q)`。切向位置自由。 |
| `drop` | 两条受支撑的漆线在画框内仍分离，两段不同长度的外推均确认交点在画外时，将该行残差权重置零。行号、原始观测和证据保留以便追查。 |

自动动作沿用已有类别权重和阶段间异常点乘数，原有零权点继续为零。显式提供的 `reviewed_corners` 具有优先级；常规无人预热可以省略此参数。自动复核开关独立于 `post_stage1_filter`。原有直线、中圈和 SIFT 项仍由各自的检测和求解路径提供。

```python
result = calibrate_keyframes(frames, matches=matches, auto_junctions=True)
audit = result.stage2["auto_junctions"]
print(audit["counts"], result.timing["auto_junction_seconds"])
for obs in audit["frames"][frame_id]:
    print(obs["row"], obs["kid"], obs["action"], obs["line"], obs["reason"])
```

`audit["frames"]` 按原视频帧号返回 T/L 候选，含原网络坐标 `original_uv`、拟合坐标 `u/v`、法向 `nx/ny`、逐线漆心支撑像素 `support`、判定信息 `evidence`、`consensus_weight` 和 `stage2_weight`。在开启自动判定时，`cameras[frame_id]["stage2_global_xy"]` 和 `["stage2_global_normals"]` 均为与所有输入地标同序的 `(N,2)` 数组。单线点用单位法向，其他行法向为零；剔除由 `observation_weights` 的零值表示，具体原因见审计记录。`stage2["global_reprojection_px"]` 仍可与基线原输入点的二维误差比较；`stage2["global_active_residual_px"]` 对二阶段有权观测按实际约束维度统计，单线项取绝对法向距离。

### 上游提供的 SiftMatch

每条记录使用 `frame_id_i`、`frame_id_j` 标识两个不同的业务帧号，`pts_cur (M,2)` 属于 i 帧，`pts_nb (M,2)` 属于 j 帧，均为原图带畸变像素。`residual_weights (M,)` 是可选非负残差乘数，默认 1；历史混合图复算时应原样传入其 1 和 0.1 权重。接口按照实际数组重算 `num_matches`，同步过滤两端坐标和权重，保留至少 10 对有效点的边。未知帧号、自环、重复无向边会抛出 `ValueError`。外部点对的描述子匹配和 RANSAC 由提供方完成。

## 返回的 CalibrationResult

| 字段 | 含义及后续用途 |
|---|---|
| `cameras[frame_id]` | 二阶段相机字典，含原始 `frame_id`、CPU float64 `K (3,3)`、`w2c (4,4)`、逐帧 `dist_coeffs (C,)`、`camera_params (3,)`。后者依次为垂直视场角、pan、tilt，全部用弧度。 |
| `cameras[frame_id]["gbpts_3d"]` | `(N,3)`，按最终长宽与弧心计算的物理世界坐标，行序与该帧输入地标一致，可直接使用。 |
| `cameras[frame_id]["observation_weights"]` | `(N,)`，二阶段实际使用的全局点残差乘数，与输入 `kpidx` 同序。 |
| `cameras[frame_id]["line_samples"]` | 实际参加第二阶段拟合的标线名 → CPU NumPy `float64 (P,2)` 带畸变原图像素。中圈键为 `Middle circle`，左、右罚球弧分别为 `Circle left`、`Circle right`。方向按球场世界坐标区分。仅有可靠测点的标线才会出现。 |
| `pitch_length_m`、`pitch_width_m` | 本批共享的物理场长、场宽，单位米。下游用它们定位边线、禁区和固定广告。 |
| `penalty_arc_center_offsets_m`、`pitch` | 前者为 `(左, 右)` 两个偏移值，单位米，正值朝中场。后者为含长宽及偏移的 `ResultPitch` 对象，用于后续帧的地标坐标、有限弧和场线投影。 |
| `tripod_params`、`distort_params` | 共享机位及 roll 的 `(4,)` 数组、共享畸变多项式 `(C,P)`。逐帧 k 值满足 `np.polyval(distort_params[c], K[0,0] / H)`。 |
| `matches` | 通过遮罩的帧对与两端坐标。逐点 `residual_weights` 保留一阶段原始乘数，`stage2_residual_weights` 给出二阶段实际乘数。可原样作为下一次调用的 `matches`，标定器从原始乘数重新计算，避免重复降权。 |
| `stage1`、`stage2` | 求解报告。含 `nfev`、`njev`、`block_costs`、`observations`、`global_reprojection_px`（全局点平均欧氏像素误差）、`sift_bidirectional_px`（共享光心下双向对应点的平均欧氏像素误差）。`block_costs` 是加权代价。 |
| `timing` | 秒。包括 `matching_seconds`（含图的最终过滤与组装）、`stage1_solve_seconds`、`post_stage1_filter_seconds`（关闭时为零）、`detection_wall_seconds`、`stage2_solve_seconds` 和整个调用的 `total_wall_seconds`。总时间另含输入整理、初始化和结果组装。 |

调用同步返回完整批次。输入形状、遮罩尺寸、帧号关系无效，或数据缺少约束共享长宽的观测时会抛出异常；求解未收敛时抛出 `RuntimeError`。宿主在成功返回后整体替换该机位的标定结果。调用过程中保持解码缓冲区稳定，返回后可以释放本批原图和 SIFT 描述子。

### 左右罚球弧

常规两阶段调用默认检测两侧大禁区前沿外的白漆弧段，可与 `auto_junctions` 独立使用。一阶段使用同心模板定位搜索区域，人员框及业务提供的 `sift_mask` 屏蔽遮挡。二阶段以零偏移开始，只在有该侧有效罚球弧漆心的情况下估计对应参数，搜索范围为 [−1, +1] m。无观测的一侧保持零。两侧的启用情况及漆心数可从 `stage2["penalty_arc_center_offsets_active"]` 和 `stage2["penalty_arc_sample_counts"]` 读取。

点球点距本侧球门线 11 m，禁区前沿距球门线 16.5 m，半径固定为 9.15 m。画弧圆心距球门线为 `11 + offset` 米。在每次迭代中，弧与前沿的交点、弧上切点、弧顶和有限弧投影均随相机与场地几何更新。残差使用原图实测像素至带畸变有限弧的距离。

默认罚球弧像素残差乘以 0.5，再使用现有白线总权重。同样的像素偏差在二次代价中的贡献为中圈单点的四分之一。该设置用于控制罚球弧与相邻禁区前沿之间的拟合权衡。采样点存储为实测像素，导出坐标不乘权重。

二阶段可通过 `calibrate_keyframes(..., curve_keypoint_normals=True)` 将指定网络关键点改用原图上的有符号法向像素残差。默认值为 `False`，使用逐点二维重投影。一阶段继续使用二维关键点，其结果仍用于检测白漆及确定阶段间权重。

| 地标（零基 PnL ID） | 开启后的二阶段约束 |
|---|---|
| 中圈圆心 50、中线交点 31/34 | 二维重投影 |
| 中圈其余圆周点 37/38/41/42/47/48/49/51/52/53 | 至完整投影中圈的法向距离 |
| 左罚球弧 30/33/36/40/46，右罚球弧 32/35/39/43/54 | 至本侧有限投影弧最近点的法向分量。包含弧与禁区前沿的交点，到达端点时切向分量仍自由 |

该选项沿用每个网络点的全局权重及阶段间乘数，白漆仍使用各标线自身的残差与权重。开启后，中圈四个理论切点提供圆形轮廓信息，不再由它们的沿弧位置直接约束场宽。每轮投影均使用当前场地几何、帧外参与畸变。`stage2["curve_keypoint_counts"]` 给出三条曲线各自启用的非零权重网络点数。`stage2["global_reprojection_px"]` 保留原始二维地标误差的口径，适合跨模式比较。`stage2["global_active_residual_px"]` 按各观测实际约束的方向汇总有权点的未加权像素误差。

```python
marks = result.cameras[frame_id]["line_samples"]
for name in ("Circle left", "Circle right"):
    if name in marks:
        print(name, len(marks[name]), marks[name][0])  # 第一个实测原图像素 (x, y)
```

通过 `export_dir` 导出的观测包以及 `visualization_dir` 生成的完整图库都会包含这些测点。图库以青色菱形标出弧线采样，并按标线名分别列出数量。[物理场线](../joinestimate/geometry/pitch_result.py) · [弧线像素残差](../joinestimate/solver/projected_circle.py)

## 导出一次联合估计的可视化数据

在线接口和命令行共用 `joinestimate.visualization` 绘图库。运行联合估计及生成图库均可独立于 `analysis/` 目录。

要在联合优化结束后直接生成完整图库，传入 `visualization_dir`：

```python
result = calibrate_keyframes(frames, tripod_init=tripod, visualization_dir="outputs/match01/gallery")
```

函数返回后打开 `outputs/match01/gallery/index.html`。仅传图库目录时，绘制使用的临时观测包会自动清理。同时传 `export_dir` 可保留观测包，供以后重新绘制。准备观测包和绘制图库的耗时分别见 `result.timing["export_seconds"]` 和 `result.timing["visualization_seconds"]`。在在线初始化进程中设置 `config.joinestimate_visualization_dir` 即可启用，图库按 checkpoint 文件名分子目录。命中 checkpoint 时跳过求解和绘制。

部署 ZIP 中的 `joinestimate/` 与仓库内层运行包使用同一份源码，同级提供 VirtualAds 适配示例、传统图库命令和核心依赖清单。维护者在仓库根运行 `python online_integration/build_bundle.py` 可从当前源码重建 ZIP。[下载在线部署包](../online_integration/joinestimate_online_integration.zip)

```python
result = calibrate_keyframes(frames, tripod_init=tripod, export_dir="outputs/match01")
```

宿主安装后，可从任意工作目录用模块命令重绘。输入、输出可以传绝对路径。

```bash
python -m virtualads.calibration.ptz_joint.viz_compare_frames --export_dir outputs/match01 --out_dir outputs/match01/gallery
```

从仓库根目录或配套的在线部署目录也可使用原命令。

```bash
python viz_compare_frames.py --export_dir outputs/match01 --out_dir outputs/match01/gallery
```

打开 `outputs/match01/gallery/index.html` 查看每帧的初始与最终投影、相机参数、全局点、SIFT 和白线约束点。`sift_pairs.html` 可逐对核对两帧的匹配位置。压缩包按原视频帧号保存无损原图、输入和最终相机、共享机位、畸变曲线、场地尺寸，以及求解实际采用的全局点、过滤后的 SIFT 对应和二阶段白线采样。可把压缩包复制到另一台机器的目录，再对该目录运行同一条命令。绘制时直接使用记录的观测。

同一导出目录对应一个 `calibration_viz.zip`。再次成功导出到该目录会替换这个文件；需要比较多次结果时，为每次调用传不同目录。`result.timing["total_wall_seconds"]` 统计标定耗时，另外通过 `result.timing["export_seconds"]` 读取本次写盘耗时。默认内存调用不产生导出文件。

归档内 `observations.json` 的 `matches[].residual_weights` 和每帧 `global.observation_weights` 对应二阶段有效乘数；原始值分别在 `matches[].input_residual_weights` 和帧级 `input_observation_weights`。归档保留零权行供核对，图库绘制非零权约束。打开旧版归档仍可使用原有字段。

通过 `InitKeyFrameOnlineProcess` 接入时，可设置 `config.joinestimate_export_dir = "outputs/online"`。宿主按照 checkpoint 文件名分目录，例如首轮导出到 `outputs/online/tripod_params_checkpoint1`。命中已有 checkpoint 时沿用原有短路逻辑，只有实际运行联合优化的轮次会生成归档。

## 在内存中接入 VirtualAds

下面的例子消费已准备好的渲染业务包。构造该包时，先用本帧二阶段相机和最终场长、场宽更新广告版位的 `bbox` 和 `m_inv`。球场平面到无畸变像素的矩阵为 `K @ w2c[:3, [0, 1, 3]]`，`m_inv` 将广告 ROI 局部坐标映射到素材像素。原图交给渲染器做一次畸变映射。[render_img 字段定义](https://github.com/adshhzy/VirtualAds/blob/main/docs/RENDER_IMG.md)

```python
def render_calibrated_keyframe(result, renderer, packet, frame_bgr, imgs_raw):
    camera = result.cameras[packet["frame_id"]]
    packet = dict(packet, K=camera["K"], w2c=camera["w2c"],
                  dist_coeffs=camera["dist_coeffs"])
    return renderer.render_img(packet, frame_bgr, imgs_raw)
```

广告上的白线保留使用白线分割模块的 `process_projected` 生成保护 alpha。使用相同相机把端点投到去畸变画面，再将 alpha 映射回原图，随前景遮罩参加渲染。`line_samples` 用于标定残差和复核。若直接调用 OpenCV 的 `projectPoints`，可将返回的一项或两项径向系数补零至五项；传给 `render_img` 的是该帧原有的 `dist_coeffs`。

返回的相机覆盖本批 ID。对后续视频帧，宿主提供该帧的 `[fovy,pan,tilt]`，从 `virtualads.calibration.ptz_joint.utils` 导入 `parse_params`，调用 `parse_params((H,W), ptz_rad, result.tripod_params, result.distort_params)` 生成其 `K,w2c,dist_coeffs`。离散关键帧单独回放时，每帧前调用 `renderer.reset_history()`。连续视频沿用该路的相机历史。

在线估计持有一次预热得到的 `pitch`，每帧从原始标称世界坐标变换一次。预热返回的 `gbpts_3d` 已经变换。点球点 ID 44/56 仅随本侧球门线更新，ID 30/33、32/35 的弧端点，36/40、39/43 的切点以及 46/54 的弧顶同时应用圆心偏移。

```python
pitch = result.pitch
online_pts3d = pitch.anchors(nominal_pts3d, kpidx)
# 等价的函数接口
online_pts3d = global_world(nominal_pts3d, kpidx, result.pitch_width_m, result.pitch_length_m,
                           penalty_arc_center_offsets_m=result.penalty_arc_center_offsets_m)
```

若在线步骤基于原图反投影把特定点吸附到圆弧，可向运行包 `utils.update_pts3d_for_curve_points(..., pitch=pitch)` 传同一个几何对象。该函数会原地更新传入的三维点。场线生成使用 `physical_wireframe(pitch)`。

可将 `pitch.as_model()` 的 JSON 字典传给实时进程，或随检查点保存，再用 `ResultPitch.read(model)` 恢复。宿主示例每次完成新的联合估计时，在机位检查点旁写入同名 `.pitch.json`，如 `tripod_params_checkpoint2.pitch.json`。旧版场地记录未保存弧偏移时按两侧零偏移重放。示例配置 `estimate_penalty_arc_center_offsets=False` 可关闭估计。

同进程 GPU 联调使用 Python 3.12、NumPy 2.2.6、SciPy 1.18.1、OpenCV 5.0.0、PyTorch 2.9.1+cu128 和 triton-windows 3.5.1.post24。渲染器单独部署的锁文件固定 NumPy 2.5.2，复现本页逐元素基准时请在联合环境选用 2.2.6。此次固定版位使用 `RenderOptions(frame_layout="HWC", ad_layout="HWC", warp_align_corners=True, distortion_align_corners=True)`。

## 白漆观测的数值精度

白漆检测、关联和采样完成后，生产入口将所有非 `None` 的 `2d_pts` 复制为 `float64`，再交给阶段间处理和二阶段求解。坐标仍是原始带畸变像素，采样点位置、顺序、数量、置信度和能量权重保持各自原有定义；宿主无需新增调用参数。`line_samples` 以及可视化归档使用这套实际观测。[精度约定与验证方法](models/PAINT_PRECISION.md)

历史求解输入中的 `float32` 白漆观测仍可读取。`OfflineProblem` 及旧入口 `utils.estimate`、`utils.estimate_bound` 的离线路径在求解边界复制并提升 `paired_lines_lst` 中的 `2d_pts` 精度，保留调用方数组。已有坐标数值不会因此增加检测信息，但参数扰动经过 OpenCV 去畸变时可避免单精度输出量化干扰数值 Jacobian。该修复不改变 SIFT 匹配、阶段间权重规则或默认 SIFT 权重。历史版本的逐元素复现记录仍对应当时的数值实现；升级后应比较采样、误差和最终参数，不要求最终解逐位相同。

## 文件 CLI 与历史缓存

已保存的 NPY、二阶段运行计划和模型可通过文件 CLI 重放。[输入、命令和输出文件](experiments/FILE_REPLAY.md#文件-cli-与历史缓存)

### 运行文件 CLI

磁盘任务支持预先生成相机观测、重放两阶段和单独生成图库。[PowerShell 运行示例](experiments/FILE_REPLAY.md#运行文件-cli)

## 验收

在仓库根目录运行 `python -m unittest discover -s tests -v`。嵌入式导入、检测、几何和求解均有专项回归。[测试索引](../tests/README.md) · [历史验收数据](experiments/FILE_REPLAY.md#验收)

### 独立匹配的 52 帧对照

查看同一批缓存 SIFT 的帧号、点对、端点坐标、观测权重和两阶段复现结果。[52 帧对照](experiments/FILE_REPLAY.md#独立匹配的-52-帧对照)
