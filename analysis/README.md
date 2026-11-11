# 实验与诊断

从仓库根目录用模块名调用专题脚本，例如 `python -m analysis.circle.refit_circle_normal --help`。需要读取原图、归档缓存或已拟合结果的命令见[复现记录](../docs/REPRODUCTION.md)。

| 目录 | 内容 |
|---|---|
| [matching](matching/) | 缓存 SIFT 分布、遮挡核查、匹配图、跨帧覆盖和缓存回放 |
| [circle](circle/) | 中圈可见弧段、法向误差、独立留出和 08442 诊断 |
| [lines](lines/) | 近侧边线、两侧球门线和禁区边线的原图测量、约束与留出实验 |
| [lsd_audit](lsd_audit/) | LSD 裁剪、漆带剖面、置信度与遮挡复核 |
| [geometry](geometry/) | 场长场宽、共享机位、轴倾斜、焦距畸变及地标假设 |
| [stages](stages/) | 初值扰动、分阶段重检、能量审计及方案对照 |
| [performance](performance/) | 求解、SIFT、白线检测的计时、独立进程和数值一致性验证 |
| [visualization](visualization/) | 逐帧投影、SIFT/标线图层、HTML 图库、报告及浏览器检查 |

[二阶段 CLI](run_two_stage.py) 是磁盘输入的正式入口。冻结观测估宽和历史性能对照仍可通过 [run_shared_width.py](run_shared_width.py)、[run_runtime_optimization.py](run_runtime_optimization.py)、[run_parallel_batch_study.py](run_parallel_batch_study.py) 和 [run_partial_jacobian_study.py](run_partial_jacobian_study.py) 启动。基准求解器对照保留在 [solver_benchmark.py](solver_benchmark.py)。

模型和数据的历史分析见[白线与求解实验](../docs/SOLVER_BENCHMARK.md)和[变焦与白线可见性](../docs/PTZ_ZOOM_VISIBILITY.md)。
