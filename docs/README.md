# 文档索引

## 业务接入

| 任务 | 文档 |
|---|---|
| 从内存运行两阶段联合标定，读取单帧相机和共享参数 | [输入、输出和嵌入方式](INTEGRATION.md) |
| 生成帧间匹配，选择 SIFT 或 SuperPoint 专用 LightGlue，设置场界与遮挡 | [帧间匹配](integration/LOCAL_FEATURES.md) |
| 将估计的新场地用于下一帧的地标、场线和广告投影 | [实时系统的场地几何与渲染](INTEGRATION.md#在内存中接入-virtualads) |
| 导出实际拟合观测、生成逐帧对照图库 | [可视化导出](INTEGRATION.md#导出一次联合估计的可视化数据) |
| 从整场录像补选主镜头，扩充已有预热批次 | [录像采样接口](integration/VIDEO_SAMPLING.md) |

## 几何和数值约定

- [畸变曲线自变量、系数顺序和兼容规则](models/DISTORTION_VARIABLE.md)
- [共享径向曲线的可逆性与可选正则项](models/LENS_REGULARIZATION.md)
- [白漆观测精度、旧求解缓存与数值求导](models/PAINT_PRECISION.md)

## 离线运行与实验

- [文件输入、结果和历史验收](experiments/FILE_REPLAY.md)
- [离线命令与历次改动的复现](experiments/REPRODUCTION.md)
- [球场白线检测、残差与性能实验](experiments/SOLVER_BENCHMARK.md)
- [用宿主的预热数据测量各阶段耗时](../analysis/performance/TIMING.md)
- [变焦、采样分布和白线可见性分析](experiments/PTZ_ZOOM_VISIBILITY.md)
- [早期代码片段出处](experiments/shared_snippets.md)

实验文档中的盘符链接指向比赛数据所在机器的归档。运行包源码、自动化测试和源码部署包均在本仓库。[实验脚本索引](../analysis/README.md) · [测试索引](../tests/README.md)
