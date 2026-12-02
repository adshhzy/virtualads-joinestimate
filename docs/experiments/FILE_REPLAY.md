# 从文件及缓存重放预热标定

## 文件 CLI 与历史缓存

复现已归档的磁盘结果时，在项目根目录运行文件 CLI。本场原始 NPY 含 CUDA 张量，读取它们需要相应的 PyTorch 环境。数值 Jacobian 使用 SciPy 的差分实现，升级 SciPy 后应重新核对数值。

| 输入 | 约定 |
|---|---|
| 数据根目录 | `warmup_frames_dir/*.npy` 保存逐帧记录。用记录内的 `index` 关联 `warmup_frames/{index:05d}.png`；文件排序号和图像帧号可能不同。并行检测入口使用 `bboxes`，上游若仅提供 `bbox`，需先规范化为原图 xyxy 框。 |
| 准备好的求解输入目录 | 包含 `analysis/solver_benchmark/problem.npy` 和 `model.json`。本场可使用 `joint_refine_result_cached_sift/prepared_source`。这是已有缓存的接入点，普通图片目录不能代替它。只加载可信的 NumPy 对象文件。 |
| 求解输入契约 | `frame_ids` 决定相机顺序；`estimate_kwargs` 包含全局三维/二维点、地标 ID、相机和镜头初值、匹配图及能量设置；`loc_residual_weights` 与每条边的点序一致；`pitch_width_options` 指定共享长宽模式、初值和边线权重。模型 JSON 中的 `match_result`、`match_sha256` 记录匹配来源。生成此格式可参考 [准备缓存的实现](../../analysis/matching/run_cached_sift.py)。 |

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
