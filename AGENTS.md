# joinestimate 维护与集成

本文件适用于当前目录。先阅读 [集成契约](docs/INTEGRATION.md)。系统内存调用从 [运行包接口](joinestimate/calibration_api.py) 跟踪。磁盘实验与历史缓存回放从 [run_two_stage.py](analysis/run_two_stage.py) 跟踪。

| 改动位置 | 首先检查 |
|---|---|
| 宿主接口、输入类型、相机和实际观测返回 | [calibration_api.py](joinestimate/calibration_api.py)、[内存接口测试](tests/test_memory_calibration.py)、[接入契约](docs/INTEGRATION.md) |
| 光轴近邻、球场重叠、遮挡和匹配图合并 | [matching](joinestimate/matching/) |
| PTZ、投反投影和球场坐标 | [utils.py](joinestimate/utils.py)、[geometry](joinestimate/geometry/) |
| 共享长宽、角点和直线/圆弧残差、局部求导 | [solver](joinestimate/solver/)，从 `shared_pitch_width.fit` 和 `problem.OfflineProblem` 跟踪 |
| 两阶段之间的全局点与 SIFT 权重、同名白线交点核查 | [stage1_consensus.py](joinestimate/solver/stage1_consensus.py)、[专项测试](tests/test_stage1_consensus.py)。使用一阶段结果、本次检测的白漆、原图遮罩和复核 ID。调整默认阈值时，核对留出白漆、跨帧传递和互补抽样，并同步接入文档与部署包。 |
| 白线检测、遮挡、漆心采样和并行执行 | [soccer_lsd.py](joinestimate/soccer_lsd.py)、[detection](joinestimate/detection/) |
| 二阶段 T/L 地标的自动保留、二维替换、单线法向和画外剔除 | [图像证据](joinestimate/detection/auto_junctions.py)、[逐帧安装和审计](joinestimate/solver/junction_observations.py)。判定只依赖宿主内存输入和一阶段几何。更改规则时用原始图像和独立留出测点复核，并在全局残差、局部雅可比、观测导出三处核对法向语义。 |
| 按帧号组装 SIFT 观测和权重、从初始相机求 PTZ | [运行包共享观测函数](joinestimate/solver/observations.py)，供内存接口与离线工具共用 |
| 文件输入、快照和缓存 | [joint_refine_estimate.py](joinestimate/joint_refine_estimate.py)、[快照源码清单](joinestimate/sources.py)、[缓存](joinestimate/solver/calibration_cache.py) |
| 逐帧复核与性能实验 | [viz_compare_frames.py](viz_compare_frames.py)、[专题索引](analysis/README.md) |

仓库内层的 `joinestimate/` 是可整体复制、改名的业务运行包。包内模块之间用显式相对导入，含按需导入、工作进程入口和可视化。第三方依赖使用各自的正常包名。包资源相对于所属模块或包解析。通过公开包入口或同包子模块调用；仓库根的兼容入口保留已有离线导入与 CLI。修改运行包后，从仓库根用 `python online_integration/build_bundle.py` 重建源码 ZIP，部署包直接收录运行包源文件。[打包入口](online_integration/build_bundle.py)

可复用的逻辑放入对应的运行子包，比赛专用诊断、探针、图库和实验报告放入 `analysis/` 对应专题目录。读取历史快照时，以快照自己的哈希、相对路径和源码为准。

改变残差布局时同步更新稀疏依赖、行权重和两方向的 SIFT 排序；按帧索引可以缓存，射线和相机矩阵只在当前参数状态内复用。球场长宽和畸变要在所有投影路径中使用相同约定。检测进程按帧号设种子，回收结果按输入帧序。采样坐标保留在原始图像，图像读取是 BGR，进入 SoccerLSD 前转换 RGB。

宿主输入按原视频 ID 关联。内存接口复用 `fit`、`stage2_problem` 和同一检测器，匹配和检测均直接消费上游的数组。对外契约变更须同步更改类型、集成说明及渲染消费示例。验收用相同的复核角点、遮罩和残差权重，对照已有匹配与缓存 SIFT 两种输入。比对点对坐标和权重、按线采样点、两阶段迭代、最终参数和物理地标坐标。宿主在调用结束前保留输入所有权。

常规回归从项目根目录运行 `python -m unittest discover -s tests -v`。修改性能路径时另做相同输入和资源条件下的两组完整复跑，分别报告求解、检测墙钟和总墙钟。有观测变化时，用同一组可见漆心比较两个结果。源码快照新增依赖时一并检查各实验的 prepare 清单和导入隔离。发布提交只携带源码、测试、说明和必要配置，比赛数据、求解缓存及本机运行产物留在数据目录。
