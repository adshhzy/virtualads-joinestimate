# 实验与诊断

从仓库根目录用模块名调用专题脚本，例如 `python -m analysis.circle.refit_circle_normal --help`。需要读取原图、归档缓存或已拟合结果的命令见[复现记录](../docs/experiments/REPRODUCTION.md)。不依赖比赛数据的回归用例见[测试索引](../tests/README.md)。

| 目录 | 内容 |
|---|---|
| [matching](matching/) | 缓存 SIFT 分布、遮挡核查、匹配图、跨帧覆盖和缓存回放 |
| [circle](circle/) | 中圈可见弧段、法向误差、独立留出和 08442 诊断 |
| [lines](lines/) | 近侧边线、两侧球门线和禁区边线的原图测量、约束与留出实验 |
| [lsd_audit](lsd_audit/) | [SoccerLSD 图像演示](lsd_audit/detector_demo.py)、LSD 裁剪、漆带剖面、置信度与遮挡复核 |
| [geometry](geometry/) | 场长场宽、共享机位、轴倾斜、焦距畸变及地标假设 |
| [stages](stages/) | 初值扰动、分阶段重检、能量审计及方案对照 |
| [performance](performance/) | 求解、SIFT、白线检测的计时、独立进程和数值一致性验证 |
| [visualization](visualization/) | 逐帧投影、SIFT/标线图层、HTML 图库、报告及浏览器检查 |

## 归档实验入口

以下入口编排完整实验，并保留历史源码快照使用的相对路径。每个步骤内使用的诊断和评分脚本在上表的对应目录中。

| 入口 | 输入与用途 |
|---|---|
| [run_two_stage.py](run_two_stage.py) | 从磁盘相机和观测运行两阶段并生成复现记录 |
| [run_shared_width.py](run_shared_width.py) | 读取准备好的固定观测，比较固定与共享估计的场宽 |
| [solver_benchmark.py](solver_benchmark.py) | 对同一批残差比较求解器配置 |
| [run_runtime_optimization.py](run_runtime_optimization.py) | 冻结新旧源码，按统一协议计时 |
| [run_parallel_batch_study.py](run_parallel_batch_study.py) | 对照白线检测并行与按帧批量投影的效果 |
| [run_partial_jacobian_study.py](run_partial_jacobian_study.py) | 对照只计算受参数扰动影响的观测的 Jacobian |

模型和数据的历史分析见[白线与求解实验](../docs/experiments/SOLVER_BENCHMARK.md)和[变焦与白线可见性](../docs/experiments/PTZ_ZOOM_VISIBILITY.md)。
