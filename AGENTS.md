# joinestimate 开发与发布

业务运行包是内层的 [joinestimate/](joinestimate/)。从包入口导入公共函数和结果类型，包内一律使用相对导入，包括子进程入口和按需加载的模块。宿主可整体复制、改名或作为 Git 子模块引用。按职责定位代码，公开类型、字段、单位及可选依赖详见[接入契约](docs/INTEGRATION.md)。

| 任务 | 入口 |
|---|---|
| 调整公开接口、帧验证、结果字段 | [两阶段编排](joinestimate/calibration_api.py)、[帧和结果类型](joinestimate/frames.py)、[内存接口回归](tests/integration/test_memory_calibration.py) |
| 提取局部特征、构建匹配图 | [内存提点与匹配](joinestimate/matching/keyframes.py)、[光轴近邻](joinestimate/matching/match_frames.py)、[视角重叠](joinestimate/matching/match_spatial_frames.py)、[接口说明](docs/integration/LOCAL_FEATURES.md) |
| 定位场线、检测和采集原图白漆 | [SoccerLSD](joinestimate/soccer_lsd.py)、[可见段采样及并行检测](joinestimate/detection/)、[精度规则](docs/models/PAINT_PRECISION.md) |
| 修改坐标、场地模型、畸变曲线 | [geometry/](joinestimate/geometry/)、[曲线变量](docs/models/DISTORTION_VARIABLE.md)、[镜头正则化](docs/models/LENS_REGULARIZATION.md) |
| 调整残差、稀疏求导和共享参数 | [solver/](joinestimate/solver/)，从 `shared_pitch_width.fit`、`problem.OfflineProblem` 和 `observations` 跟踪 |
| 阶段间筛查与 T/L 白线交点复核 | [点权重](joinestimate/solver/stage1_consensus.py)、[像素判定](joinestimate/detection/auto_junctions.py)、[二阶段组装](joinestimate/solver/junction_observations.py) |
| 录像采样和关键帧扩充 | [video_sampling/](joinestimate/video_sampling/)、[接入与恢复签名](docs/integration/VIDEO_SAMPLING.md) |
| 逐帧图库、文件输入、快照和缓存 | [可视化](joinestimate/visualization/)、[文件入口](joinestimate/joint_refine_estimate.py)、[源码清单](joinestimate/sources.py)、[缓存](joinestimate/solver/calibration_cache.py) |
| 维护旧版宿主队列、共享内存和渲染工具 | [兼容实现](joinestimate/compat/)，旧 `utils` 名字按需解析。投反投影用 [geometry/projection.py](joinestimate/geometry/projection.py)。 |
| 性能、比赛专项分析、历史脚本或测试 | [实验索引](analysis/README.md)、[测试索引](tests/README.md)、[离线复现](docs/experiments/FILE_REPLAY.md) |

## 保持运行边界

- 运行包仅依赖本包和声明的第三方依赖。比赛脚本、性能分析和临时可视化归入 `analysis/` 的对应主题。仓库顶层的历史模块及文件 CLI 继续服务旧调用方。外部检测器、权重和渲染器由宿主提供。
- 内存输入始终按原帧 ID 对齐。宿主在调用完成前持有帧、BGR 原图、地标与遮罩。检测进程按帧号设种子，结果按输入序回收，图像在送入 SoccerLSD 前转换为 RGB。整场录像拓展使用统一的零基录像帧号、兼容的描述子及同一遮罩回放约定。
- 位置、场地长宽及左右罚球弧偏移使用米，PTZ 三元组使用弧度，机位 roll 使用度。对所有帧在同一坐标系内更新地标、场线与广告。镜头系数与变量标签一起保存；无标签历史模型使用 `focal_over_height`，`fovy_rad` 指完整垂直视场角。
- 白漆点 `2d_pts` 在检测完成和旧求解输入边界复制为 CPU float64。坐标在带畸变原图；临时检测或 OpenCV remap 使用的 float32 独立处理。复核数值导数时固定全部观测和乘数，比较局部与全量差分。
- 残差改动同时检查两方向局部点顺序、按行权重、稀疏依赖及参数扰动内的相机缓存。阶段间筛查只读取一阶段相机、本次检测、遮挡及复核 ID。T/L 法向语义同时体现在残差、雅可比与导出中。对底层可选镜头正则项，分别核对解析雅可比、逆映射覆盖、域内极值和独立代价，以独立观测验证先验强度。

## 验证和发布

1. 仓库根运行 `python -m unittest discover -s tests -v`。导入路径变动要覆盖独立包、改名嵌入、整仓子模块和 Windows spawn。API 变动需同步更新接入文档、导出格式及宿主示例。
2. 涉及数值行为时，用相同初始化、图像、遮罩、全局点和局部匹配对照两个阶段的帧序、样点、乘数、迭代与解。观测变化时比较同一组原图留出漆心、跨帧误差和共享参数。性能路径另用正常初值和机位扰动各跑一次，区分提点匹配、两次求解、白线检测和 API 总墙钟。
3. 用 `python online_integration/build_bundle.py` 重建源码部署 ZIP，核对成员与工作树。修改源码快照依赖时检查实验 prepare 清单；读取旧快照按其自身的哈希与路径。发布源码、测试、文档及部署 ZIP，比赛原图、权重、缓存和结果留在数据目录。[打包工具](online_integration/build_bundle.py)
