# 两阶段联合标定接入说明

宿主在一场比赛的同一 PTZ 机位预热结束时，同步调用一次 `calibrate_keyframes`。需要单独生成或复用帧间匹配时，先调用 `match_keyframes`，将返回的列表作为 `matches` 交给标定器。匹配、两次求解和中间的白漆检测都消费内存对象。成功返回后，按原视频帧号取得二阶段相机。[接口定义与类型](../joinestimate/calibration_api.py)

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

## 系统调用

以下示例采用上面的宿主包名。已有基准使用 Python 3.12、NumPy 2.2.6。内部生成匹配使用 NetworkX。默认匹配器通过安装在宿主环境的 `lightglue` 加载 SIFT LightGlue 权重；已知工作版本的提交为 `5a650c444718caffc2669dc0094cde908f42dd73`。宿主已加载兼容模型时，可通过 `matcher=` 注入。直接传入上游 `matches` 可跳过描述子匹配。[核心依赖](../requirements-calibration.txt) · [LightGlue](https://github.com/cvg/LightGlue)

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

`records` 是本批关键帧记录，`images_by_id` 是解码器保留的原始 BGR 帧，`graphics_by_id` 是业务提供的字幕、台标等遮罩字典。默认从记录里的缓存 SIFT 生成匹配。已持有通过几何检验的匹配时，直接传 `matches`。两种调用都经过遮罩复查、点约束求解、按新相机检测白线和第二次联合求解。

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
| `export_dir` | 可选目录路径（字符串或 `Path`），默认 `None`。指定时，二阶段拟合成功后同步写入 `<export_dir>/calibration_viz.zip`，供 `viz_compare_frames.py` 读取。 |
| `reviewed_corners` | 默认空。每条包含 `frame`、`key_id`、`target`（标称 XYZ，米）、`paint`（原图 XY，像素）。复核接口支持地标 1、4、5、24、25、28，在该帧已有观测上替换坐标，残差乘数设为 √2。已由上游完成替换的，可直接传逐帧 `pts2d` 和 `observation_weights`。 |
| `detection_workers` | 1、2 或 4，默认 4。1 在调用进程中处理图像。2、4 使用 spawn 工作进程，按帧通过进程间通信传 BGR 数组，收回采样点。Windows 脚本用 `if __name__ == "__main__":` 保护启动入口。多进程传图会产生内存复制。 |
| `device`、`matcher` | 仅生成匹配时使用。默认在可用的 CUDA 设备上运行，否则使用 CPU。宿主可传 `device="cuda:0"` 和已在同一设备执行 `.eval()` 的 SIFT LightGlue 实例，复用权重。默认模型遵循 LightGlue 的首次权重下载和缓存机制。 |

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
| `sift_mask` | 可选 `(H,W)` 布尔或整数数组，非零表示排除。它与人员框合并，作用于匹配的两个端点。省略此字段时只由框排除遮挡。业务应在此处提供本路转播的图形位置。 |
| `loc_feats` 或 `loc_feat` | 自动匹配必需。字典含 `keypoints (M,2)`、`descriptors (M,128)`、`scales (M,)`、`oris (M,)`（弧度）、`image_size (2,)`（W,H）。均可有前导批次维 1，支持 NumPy 或 CPU/CUDA Torch 张量。可选 `local_features_mask` 长度 M。 |
| `pan_deg` | 可选原记录的水平转角（度），用于左右方向的部分重叠选边。缺省时按本数据约定从初始外参推导。 |

光轴近邻分支在 5° 范围内为每帧提名最多 3 帧，使用已有的 `local_features_mask`。空间分支按可见球场重叠选帧对，从完整缓存里按球场网格筛选特征，两端都排除遮挡。

复现本场 52 帧时，可在输入适配层从 `virtualads.calibration.ptz_joint.matching.sift_occlusions` 导入 `frame_occlusions`，调用 `frame_occlusions(records, broadcast_mask_dir)` 一次性取得原方案的完整遮罩，然后按 ID 传入 `sift_mask`。历史逐帧 PNG 只存附加图形，这个适配器还合并了固定台标区域和字幕复核结果。其他比赛由宿主提供各自的完整图形遮罩。

### 独立匹配接口 match_keyframes

`match_keyframes(frames, *, device=None, matcher=None) -> list[SiftMatch]` 一次完成光轴近邻和球场部分重叠两种匹配，以及两分支的去重、加权和遮挡复查。

```python
from virtualads.calibration.ptz_joint import match_keyframes, calibrate_keyframes

matches = match_keyframes(frames, device="cuda:0")
result = calibrate_keyframes(frames, tripod_init=tripod, matches=matches)
```

单独匹配使用 `MatchFrameInput`。每帧提供 `index` 或 `frame_id`、`image_bgr`、初始 `K/w2c/dist_coeffs` 和 `loc_feats`（兼容 `loc_feat`）。空间分支用原图确定可见草坪区域。两分支都只使用已有 SIFT 描述子。全局地标、三脚架初值和复核交点在随后调用标定时提供。

人物框直接放在每帧的 `bbox` 或 `bboxes`，字幕和台标直接放在同一帧的 `sift_mask`。接口内部把外扩 7 px 的人员框与非零图形像素合并，检查两端。调用者只传 `frames` 即可使用默认设备和模型；宿主已有模型时可传同设备的 `matcher` 复用权重。

返回列表中每项包含整数 `frame_id_i`、`frame_id_j`、`num_matches`，以及 CPU NumPy float64 数组 `pts_cur (M,2)`、`pts_nb (M,2)`、`residual_weights (M,)`。两端对应原视频帧号，坐标在原始带畸变图像上，三个数组逐行对齐。近邻对应权重为 1，空间分支新加入的对应权重为 0.1。同一帧对内，空间匹配任一端距已有近邻端点 ≤ 2 px 时剔除。遮挡复查后至少保留 10 个点对的边才返回，整批没有合格边时抛出 `ValueError`。

`calibrate_keyframes(..., matches=matches)` 使用传入的点对，按当前 `frames` 的遮罩复查后求解，宿主此时可以省略描述子。相同帧、相同遮罩下，独立入口的返回值与自动匹配路径的 `result.matches` 逐行一致。需要单独查看候选时，光轴分支的 `camera_neighbor_pairs` 返回输入列表下标和夹角，空间分支的 `overlap_pairs` 同时返回球场重叠信息。[光轴近邻](../joinestimate/matching/match_frames.py) · [球场部分重叠](../joinestimate/matching/match_spatial_frames.py)

### 一阶段后的几何一致性检查

第一阶段完成后，系统按拟合的场长、场宽和逐帧带畸变相机重新检测白漆，同一次检测既提供二阶段线约束，也提供全局交点核查依据。全局点的分数为检测位置与一阶段投影的欧氏像素距离。SIFT 将两端视线分别投影到对方帧，取双向欧氏像素误差的均方根。光轴近邻和部分重叠匹配沿用各自的初始残差乘数。[一致性检查实现](../joinestimate/solver/stage1_consensus.py)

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
| `cameras[frame_id]["line_samples"]` | 实际参加第二阶段拟合的标线名 → `(P,2)` 带畸变原图像素。中圈键为 `Middle circle`，左、右罚球弧分别为 `Circle left`、`Circle right`。方向按球场世界坐标区分。仅有可靠测点的标线才会出现。 |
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

## 文件 CLI 与历史缓存

复现已归档的磁盘结果时，在项目根目录运行文件 CLI。本场原始 NPY 含 CUDA 张量，读取它们需要相应的 PyTorch 环境。数值 Jacobian 使用 SciPy 的差分实现，升级 SciPy 后应重新核对数值。

| 输入 | 约定 |
|---|---|
| 数据根目录 | `warmup_frames_dir/*.npy` 保存逐帧记录。用记录内的 `index` 关联 `warmup_frames/{index:05d}.png`；文件排序号和图像帧号可能不同。并行检测入口使用 `bboxes`，上游若仅提供 `bbox`，需先规范化为原图 xyxy 框。 |
| 准备好的求解输入目录 | 包含 `analysis/solver_benchmark/problem.npy` 和 `model.json`。本场可使用 `joint_refine_result_cached_sift/prepared_source`。这是已有缓存的接入点，普通图片目录不能代替它。只加载可信的 NumPy 对象文件。 |
| 求解输入契约 | `frame_ids` 决定相机顺序；`estimate_kwargs` 包含全局三维/二维点、地标 ID、相机和镜头初值、匹配图及能量设置；`loc_residual_weights` 与每条边的点序一致；`pitch_width_options` 指定共享长宽模式、初值和边线权重。模型 JSON 中的 `match_result`、`match_sha256` 记录匹配来源。生成此格式可参考 [准备缓存的实现](../analysis/matching/run_cached_sift.py)。 |

新比赛需由上游提供相应观测和初值。本场匹配取自 NPY 的缓存 SIFT，按相机朝向及球场重叠选邻帧，过滤人物和转播遮罩。匹配点使用原始带畸变像素。球场中心为坐标原点，长度沿 x、宽度沿 y，单位米；`w2c` 从世界系变换到相机系。各帧有自己的焦距和畸变值，畸变曲线系数、机位和 roll 共享。长宽变化时全局点和白线的世界坐标随模板更新。

### 运行文件 CLI

以下 PowerShell 示例使用三个显式路径。替换为部署位置；输出目录须尚不存在。

```powershell
$data = 'D:/work_data/virtualAds_data'
$source = "$data/joint_refine_result_cached_sift/prepared_source"
$out = "$data/integration_run_001"
python analysis/run_two_stage.py prepare --data-root $data --prepared-source $source --out $out --partial-jacobian
python analysis/run_two_stage.py raw_original --out $out --detection-workers 4
```

`prepare` 将输入位置、缓存哈希和 Jacobian 模式写入 `plan.json`。省略 `--partial-jacobian` 时使用原稀疏数值差分。检测支持 1、2、4 个工作进程。Windows 宿主若在 Python 中调用，应从受 `if __name__ == "__main__"` 保护的入口启动；已有服务也可以直接启动上述 CLI。遇到 Windows 进程池无效句柄时，可用新的任务目录和 `--detection-workers 1` 重跑。任务完成以进程成功退出并生成二阶段结果为准。

新建文件任务默认启用一阶段后的几何检查。在 `prepare` 时传 `--no-post-stage1-filter` 可创建原始权重对照。读取未记录此选项的历史 `plan.json` 时沿用原先的权重。

| 文件（位于输出目录的 `raw_original/` 下） | 消费方式 |
|---|---|
| `stage2/refined_frames.npy` | 每项含 `frame_id`、`K`、`w2c`、`dist_coeffs`、`camera_params`。按 `frame_id` 建索引，投影到原图时传入该帧的畸变。 |
| `stage2/refined_result.npz` | 保存共享机位/roll、畸变多项式、场长场宽和逐帧参数。 |
| `stage2/model.json`、`sampling.json` | 记录拟合能量、观测数、实际采样及迭代计数。生成覆盖图时使用同一次运行的求解缓存和相机文件。 |
| `timing.json` | 读取 `total_wall_seconds` 与 `detection_wall_seconds`。并行 worker 的逐帧计算时间有重叠。 |

## 验收

先运行 `python -m unittest discover -s tests -v`。有比赛数据时，在相同准备缓存上比较 `raw_original` 和 `mount_plus` 两组。核对二阶段全部帧号、采样坐标、参数、nfev/njev、各标线与中圈的原图像素误差、全局点及 SIFT 双向误差。已有 52 帧对照中，局部差分与全量差分得到逐元素一致的结果。正常组局部差分实测 31.99 秒，使用独立四子进程对照；另一轮原进程池与全量差分耗时 33.17 秒。耗时依赖硬件和工作进程传输方式。

2026-11-11 内存接口验收使用同一正常初值、37 个复核交点、原始人员框及本场转播遮罩。已有匹配和缓存 SIFT 两条路径都复现 52 帧、823 个全局点、239 条边、15,316 对 SIFT 对应和 939 个标线采样点。两阶段 nfev/njev 分别为 6/6 和 12/7。两种调用与原文件基准逐元素比较，相机矩阵、逐帧畸变和 PTZ、共享参数、全局物理坐标、匹配端点及权重、逐线采样坐标全部相等。最终场长 102.88239061885001 m，场宽 65.27380389387136 m。四个检测进程下的单次调用墙钟分别为 21.53 s 和 43.09 s。后者使用预加载的 CUDA SIFT LightGlue，内含 21.77 s 的匹配及图组装。两项都从输入已在内存时开始计时。

在同一 Python 进程中将返回值接入 RTX 4090 渲染和中场线、两侧禁区线的白线保护。52 张 1920×1080 广告合成图与原文件回放逐像素相等，包括 39934 和四个 52xxx 关键帧。

使用同一批匹配，将机位初值加 `[3 m, 8 m, 3 m, 0.3°]` 后复算 52 帧，得到 951 个白线采样点。两阶段 nfev/njev 为 7/7 和 12/5，耗时 20.04 s。采样、相机与共享参数均逐元素复现对应的机位扰动文件基准。

### 独立匹配的 52 帧对照

从原记录取缓存 SIFT 与 `bbox`，把本场台标、字幕遮罩单独传给 `sift_mask`。在 RTX 4090 上复用已加载的 LightGlue，单次匹配耗时 21.35 s。对照改动前自动流程的 `result.matches` 和归档的 `joint_refine_result_cached_sift/matching/hybrid/h10.npy`，均得到 239 个帧对、15,316 对对应点。其中 7,431 对权重为 1，7,885 对权重为 0.1。

逐帧对、逐行比较，帧号、顺序、点数全部相同，两端坐标最大差为 0 px，权重最大差为 0。30,632 个匹配端点中命中人员框或图形遮罩的为 0。把返回列表直接传入两阶段估计后，52 帧相机、共享参数、939 个白线采样点和两阶段迭代次数均与改动前自动流程一致。

同机使用默认调用 `match_keyframes(frames)` 再次验证，本地权重已缓存，耗时 21.81 s，得到相同的匹配列表。将列表用于机位正向扰动组，得到 951 个白线采样点，两阶段 nfev/njev 为 7/7 和 12/5，52 帧相机与该组归档相机逐元素相等。
