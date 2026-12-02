# 回归测试

在仓库根目录执行以下命令，使用已安装运行依赖的 Python 环境。测试使用合成相机、图像和临时文件，可以在没有比赛录像的机器上运行。

```shell
python -m unittest discover -s tests -v
```

| 目录 | 检查范围 |
|---|---|
| [integration](integration/) | 内存标定与匹配、嵌入宿主子包、文件导出与图库、PnLCalib 接口、历史缓存回放 |
| [matching](matching/) | 人物和字幕遮罩、投影场界及外扩区域、SuperPoint 场内筛选 |
| [detection](detection/) | 白线检测、可见圆弧和直线采样、T/L 交点、裁剪、白漆观测精度与检测进程 |
| [geometry](geometry/) | 球场模板和地标更新、PTZ 投反投影、畸变曲线的自变量和输出契约 |
| [solver](solver/) | 相机缓存、阶段间观测过滤、共享长宽、直线与曲线残差、局部数值求导和正则化 |
| [video_sampling](video_sampling/) | 视频特征、主镜头选帧、固定共享参数时的 PTZ 估计和批次联合标定 |

只运行一组测试可用 `python -m unittest discover -s tests/detection -t tests -v`。检查公开内存入口可用 `python -m unittest discover -s tests -p test_memory_calibration.py -v`。GPU、真实视频和已保存匹配的耗时对照见[实验索引](../analysis/README.md)。
