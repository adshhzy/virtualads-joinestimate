# joinestimate 维护与集成

本文件适用于当前目录。先阅读 [集成契约](docs/INTEGRATION.md)，从 [run_two_stage.py](analysis/run_two_stage.py) 跟踪一次完整调用。历史实验的硬编码目录和 CPU 编号是复现配置，宿主应显式指定数据、缓存和输出目录。

| 改动位置 | 首先检查 |
|---|---|
| 接入、缓存、帧号关联 | `joint_refine_estimate.py`、`analysis/calibration_cache.py`、`analysis/run_two_stage.py` |
| PTZ、SIFT 双向残差、共享场地尺寸 | `utils.py`、`pitch_geometry.py`、`shared_pitch_width.py` |
| 数值差分、行依赖及权重 | `analysis/solver_benchmark.py`、`analysis/partial_numeric_jacobian.py` |
| 白线检测、遮挡、漆心采样 | `soccer_lsd.py`、`center_circle_sampling.py`、`lower_line_sampling.py`、`analysis/parallel_paint_detection.py` |
| 渲染检查 | `viz_compare_frames.py` 及同一轮的 solver cache |

改变残差布局时同步更新稀疏依赖、行权重和两方向的 SIFT 排序；按帧索引可以缓存，射线和相机矩阵只在当前参数状态内复用。球场长宽和畸变要在所有投影路径中使用相同约定。检测进程按帧号设种子，回收结果按输入帧序。采样坐标保留在原始图像，图像读取是 BGR，进入 SoccerLSD 前转换 RGB。

常规回归从项目根目录运行 `python -m unittest discover -s tests -v`。修改性能路径时另做相同输入和资源条件下的两组完整复跑，分别报告求解、检测墙钟和总墙钟。有观测变化时，用同一组可见漆心比较两个结果。源码快照新增依赖时一并检查各实验的 prepare 清单和导入隔离。发布提交只携带源码、测试、说明和必要配置，比赛数据、求解缓存及本机运行产物留在数据目录。
