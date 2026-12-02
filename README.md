# joinestimate

足球转播 PTZ 机位的预热联合标定。输入是一组带初始相机、全局地标和遮挡信息的原图。第一阶段利用地标及跨帧局部匹配估计相机，再回到原图提取可见白漆，加入第二阶段优化。返回每帧的相机矩阵和全批共享的机位、roll、畸变曲线、场长、场宽及左右罚球弧心偏移。

## 直接接入

使用 Python 3.12 或以上版本。在仓库根运行 `python -m pip install .` 安装标定包。要嵌入业务源码，可将仓库内层的整个运行目录复制到宿主。例如放在 `virtualads/calibration/ptz_joint/`，即从 `virtualads.calibration.ptz_joint` 导入。也可以解压[源码部署包](online_integration/joinestimate_online_integration.zip)，其中附有 VirtualAds 的调用示例。

```python
from joinestimate import calibrate_keyframes

# 在宿主预热入口中，frames 是内存帧记录，matches 是逐帧对的原图像素对应。
result = calibrate_keyframes(frames, matches=matches, tripod_init=tripod, auto_junctions=True)
camera = result.cameras[frame_id]
```

`result.cameras[frame_id]` 提供原图上的 `K`、`w2c` 和 `dist_coeffs`，后续帧的地标可用 `result.pitch.anchors(nominal_pts3d, kpidx)` 按标定后的场长宽和弧心偏移更新。

需要在本进程匹配时，执行 `python -m pip install ".[matching]"`，并由宿主准备 LightGlue 及相应权重。从局部特征生成对应时，从包入口导入 `match_keyframes`，调用 `matches = match_keyframes(frames)`。从原图提取 SuperPoint 可用 `extract_masked_superpoint_features(frame, frontend, ...)` 生成各帧的 `loc_feats`，匹配时自动使用 SuperPoint 专用 LightGlue 权重。Windows 默认四进程检测白线，从脚本运行时请在 `if __name__ == "__main__":` 中启动预热。[内存输入、依赖与输出](docs/INTEGRATION.md) · [SuperPoint 提点及遮罩配置](docs/integration/LOCAL_FEATURES.md#仅按球场模板和显式遮挡提点)

## 目录

| 位置 | 用途 |
|---|---|
| [joinestimate/](joinestimate/) | 可独立嵌入的运行包。入口为 `calibration_api.py`，帧与结果类型见 `frames.py`。 |
| [online_integration/](online_integration/) | VirtualAds 宿主适配、打包脚本和源码部署包。 |
| [tests/](tests/README.md) | 按接口、匹配、几何、检测和求解等功能组织的回归测试。 |
| [analysis/](analysis/README.md) | 离线回放、比赛专项分析、诊断可视化和性能实验。 |
| [docs/](docs/README.md) | 接入契约、模型约定和实验复现。 |
| [AGENTS.md](AGENTS.md) | 代码归属、改动约束及发布检查。 |

在仓库根运行 `python -m unittest discover -s tests -v` 执行回归。完整测试环境的固定版本见 [requirements-calibration.txt](requirements-calibration.txt)。
