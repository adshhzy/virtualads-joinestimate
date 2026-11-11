# joinestimate

足球转播 PTZ 相机的多关键帧联合标定。第一阶段使用全局关键点和帧间 SIFT 对应估计相机，随后在原图重新检测白漆，第二阶段联合优化逐帧相机、共享机位、畸变曲线和球场长宽。

## 系统接入

在业务解释器的模块搜索路径中加入本仓库根目录。接入代码使用两个内存函数。

```python
from calibration_api import calibrate_keyframes, match_keyframes

matches = match_keyframes(frames)
result = calibrate_keyframes(frames, tripod_init=tripod, matches=matches)
camera = result.cameras[39934]
```

匹配直接读取每帧的缓存 SIFT、人员框和图形遮罩。已有匹配可以直接传给标定器。输入张量、坐标约定、相机输出和 GPU 渲染示例见[接入说明](docs/INTEGRATION.md)。

## 代码位置

| 要找的功能 | 位置 |
|---|---|
| 业务输入、匹配和两阶段标定接口 | [calibration_api.py](calibration_api.py) |
| 光轴近邻、球场部分重叠、遮挡过滤、匹配去重和权重 | [joinestimate/matching](joinestimate/matching/) |
| 白线检测、可见白漆采样和多进程检测 | [SoccerLSD](soccer_lsd.py) · [joinestimate/detection](joinestimate/detection/) |
| PTZ 投反投影、球场模板、尺寸变化和渲染几何 | [相机几何](utils.py) · [joinestimate/geometry](joinestimate/geometry/) |
| 残差、约束、局部数值 Jacobian、两阶段拟合和缓存 | [joinestimate/solver](joinestimate/solver/) |
| 二阶段文件回放、单阶段文件入口和完整可视化 | [run_two_stage.py](analysis/run_two_stage.py) · [joint_refine_estimate.py](joint_refine_estimate.py) · [viz_compare_frames.py](viz_compare_frames.py) |
| 分析脚本、原图诊断和性能实验 | [实验目录索引](analysis/README.md) |

在仓库根目录运行以下命令可查看常用磁盘入口。运行数据、缓存及输出路径示例见[离线命令与历史实验](docs/REPRODUCTION.md)。

```sh
python analysis/run_two_stage.py --help
python match_frames.py --help
python match_spatial_frames.py --help
python viz_compare_frames.py --help
python -m unittest discover -s tests -v
```

环境依赖见 [requirements-calibration.txt](requirements-calibration.txt)，维护与验收约定见 [AGENTS.md](AGENTS.md)。
