# joinestimate

足球转播 PTZ 相机的多关键帧联合标定。第一阶段使用全局关键点和帧间 SIFT 对应估计相机，再按该结果在原图检测白漆。第二阶段降低大偏差点的权重，并剔除与可见同名白线明确冲突的高偏差地面交点，联合优化逐帧相机、共享机位、畸变曲线和球场长宽。[阈值、旧配置和逐点核查方法](docs/INTEGRATION.md#一阶段后的几何一致性检查)

## 系统接入

将仓库内层的整个 `joinestimate/` 目录复制到宿主包中，可按业务命名。例如放入 `virtualads/calibration/ptz_joint/` 后，从宿主正常导入两个内存函数。

```python
from virtualads.calibration.ptz_joint import calibrate_keyframes, match_keyframes

matches = match_keyframes(frames)
result = calibrate_keyframes(frames, tripod_init=tripod, matches=matches)
camera = result.cameras[39934]
```

匹配直接读取每帧的缓存 SIFT、人员框和图形遮罩。已有匹配可以直接传给标定器。以顶级包部署时使用 `from joinestimate import calibrate_keyframes`，整仓作为 Git 子模块时从子模块根导入同名接口。包内使用相对导入，启动服务或生成图库均可沿用宿主的工作目录。[接入方式、输入与输出](docs/INTEGRATION.md) · [VirtualAds 源码部署包](online_integration/joinestimate_online_integration.zip)

## 代码位置

| 要找的功能 | 位置 |
|---|---|
| 业务输入、匹配和两阶段标定接口 | [calibration_api.py](joinestimate/calibration_api.py) |
| 光轴近邻、球场部分重叠、遮挡过滤、匹配去重和权重 | [joinestimate/matching](joinestimate/matching/) |
| 白线检测、可见白漆采样和多进程检测 | [SoccerLSD](joinestimate/soccer_lsd.py) · [joinestimate/detection](joinestimate/detection/) |
| PTZ 投反投影、球场模板、尺寸变化和渲染几何 | [相机几何](joinestimate/utils.py) · [joinestimate/geometry](joinestimate/geometry/) |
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
