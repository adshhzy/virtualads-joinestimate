# 两阶段联合标定接入说明

本模块是离线批任务。建议系统把一次标定作为独立进程执行，以一个新的输出目录标识一次任务。第一阶段用全局点和帧间 SIFT 求解相机及球场尺寸，随后用第一阶段相机在原图上重新检测白线。第二阶段从第一阶段参数出发，联合使用点、直线和中圈观测。下游按原始帧号读取第二阶段的相机。

## 环境与输入

在项目根目录运行。已验证环境为 Windows、Python 3.12、NumPy 2.2.6。安装与输入张量及本机 CUDA 匹配的 PyTorch，再执行 `python -m pip install -r requirements-calibration.txt`。本场原始 NPY 含 CUDA 张量，读取它们也需要相应环境。仅在重新生成匹配时需要额外安装 [LightGlue](https://github.com/cvg/LightGlue)，本机测试的提交为 `5a650c444718caffc2669dc0094cde908f42dd73`。数值 Jacobian 用到 SciPy 的差分实现，升级 SciPy 后应重新做数值核对。

| 输入 | 约定 |
|---|---|
| 数据根目录 | `warmup_frames_dir/*.npy` 保存逐帧记录。用记录内的 `index` 关联 `warmup_frames/{index:05d}.png`；文件排序号和图像帧号可能不同。并行检测入口使用 `bboxes`，上游若仅提供 `bbox`，需先规范化为原图 xyxy 框。 |
| 准备好的求解输入目录 | 包含 `analysis/solver_benchmark/problem.npy` 和 `model.json`。本场可使用 `joint_refine_result_cached_sift/prepared_source`。这是已有缓存的接入点，普通图片目录不能代替它。只加载可信的 NumPy 对象文件。 |
| 求解输入契约 | `frame_ids` 决定相机顺序；`estimate_kwargs` 包含全局三维/二维点、地标 ID、相机和镜头初值、匹配图及能量设置；`loc_residual_weights` 与每条边的点序一致；`pitch_width_options` 指定共享长宽模式、初值和边线权重。模型 JSON 中的 `match_result`、`match_sha256` 记录匹配来源。生成此格式可参考 [准备缓存的实现](../analysis/run_cached_sift.py)。 |

新比赛需由上游提供相应观测和初值。本场匹配取自 NPY 的缓存 SIFT，按相机朝向及球场重叠选邻帧，过滤人物和转播遮罩。匹配点使用原始带畸变像素。球场中心为坐标原点，长度沿 x、宽度沿 y，单位米；`w2c` 从世界系变换到相机系。各帧有自己的焦距和畸变值，畸变曲线系数、机位和 roll 共享。长宽变化时全局点和白线的世界坐标随模板更新。

## 运行与系统消费

以下 PowerShell 示例使用三个显式路径。替换为部署位置；输出目录须尚不存在。

```powershell
$data = 'D:/work_data/virtualAds_data'
$source = "$data/joint_refine_result_cached_sift/prepared_source"
$out = "$data/integration_run_001"
python analysis/run_two_stage.py prepare --data-root $data --prepared-source $source --out $out --partial-jacobian
python analysis/run_two_stage.py raw_original --out $out --detection-workers 4
```

`prepare` 将输入位置、缓存哈希和 Jacobian 模式写入 `plan.json`。省略 `--partial-jacobian` 时使用原稀疏数值差分。检测支持 1、2、4 个工作进程。Windows 宿主若在 Python 中调用，应从受 `if __name__ == "__main__"` 保护的入口启动；已有服务也可以直接启动上述 CLI。遇到 Windows 进程池无效句柄时，可用新的任务目录和 `--detection-workers 1` 重跑。任务完成以进程成功退出并生成二阶段结果为准。

| 文件（位于输出目录的 `raw_original/` 下） | 消费方式 |
|---|---|
| `stage2/refined_frames.npy` | 每项含 `frame_id`、`K`、`w2c`、`dist_coeffs`、`camera_params`。按 `frame_id` 建索引，投影到原图时传入该帧的畸变。 |
| `stage2/refined_result.npz` | 保存共享机位/roll、畸变多项式、场长场宽和逐帧参数。 |
| `stage2/model.json`、`sampling.json` | 记录拟合能量、观测数、实际采样及迭代计数。生成覆盖图时使用同一次运行的求解缓存和相机文件。 |
| `timing.json` | 读取 `total_wall_seconds` 与 `detection_wall_seconds`。并行 worker 的逐帧计算时间有重叠。 |

## 对接 VirtualAds 渲染器

宿主的 [ImageRenderer.render_img 接口](https://github.com/adshhzy/VirtualAds/blob/fc64c198c0c5858285038cde3c43781ab655d36e/docs/RENDER_IMG.md) 从 `data_dict` 读取 CPU 数组 `K`、`w2c`、`dist_coeffs`。对于已标定的关键帧，可在宿主已有的广告和素材配置上覆盖这三个字段。调用者需要提供与标定像素尺寸一致的原图和本场比赛的帧号。

```python
records = np.load(result_dir / "refined_frames.npy", allow_pickle=True)
cameras = {int(row["frame_id"]): row for row in records}  # 场次初始化时建立
camera = cameras[frame_id]
packet = dict(data_dict)
packet.update({key: camera[key] for key in ("K", "w2c", "dist_coeffs")})
result = renderer.render_img(packet, frame, imgs_raw)
```

这个映射仅覆盖离线关键帧。其他视频帧的 PTZ 和焦距需要由宿主逐帧估计，并按其焦距计算畸变。接线验收时，用同一关键帧做白线投影叠图，检查图像缩放、相机方向及畸变符号。这一段给出字段映射，实际 GPU 广告合成仍需在宿主环境联调。

## 验收

先运行 `python -m unittest discover -s tests -v`。有比赛数据时，在相同准备缓存上比较 `raw_original` 和 `mount_plus` 两组。核对二阶段全部帧号、采样坐标、参数、nfev/njev、各标线与中圈的原图像素误差、全局点及 SIFT 双向误差。已有 52 帧对照中，局部差分与全量差分得到逐元素一致的结果。正常组局部差分实测 31.99 秒，使用独立四子进程对照；另一轮原进程池与全量差分耗时 33.17 秒。耗时依赖硬件和工作进程传输方式。

历史复现实验使用固定的数据、初值和本机目录；`analysis/run_partial_jacobian_study.py` 属于这种实验入口。接入其他系统时使用上面的显式路径入口，并由宿主负责准备输入和持久化结果。
