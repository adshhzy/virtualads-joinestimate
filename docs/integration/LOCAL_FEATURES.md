# 帧间匹配与 SuperPoint 接入

本页的 `frames` 使用接入契约中的原图、初始相机、原视频帧号、人物框和字幕遮罩。示例中的 `virtualads.calibration.ptz_joint` 是宿主嵌入路径，安装为顶级包时可将导入路径换为 `joinestimate`。[帧字段和返回结果](../INTEGRATION.md)

`match_keyframes(frames, *, device=None, matcher=None) -> list[SiftMatch]` 一次完成光轴近邻和球场部分重叠两种匹配，以及两分支的去重、加权和遮挡复查。

```python
from virtualads.calibration.ptz_joint import match_keyframes, calibrate_keyframes

matches = match_keyframes(frames, device="cuda:0")
result = calibrate_keyframes(frames, tripod_init=tripod, matches=matches)
```

单独匹配使用 `MatchFrameInput`。每帧提供 `index` 或 `frame_id`、`image_bgr`、初始 `K/w2c/dist_coeffs` 和 `loc_feats`（兼容 `loc_feat`）。两个分支复用同一批描述子。SuperPoint 的两个分支沿用提点时的球场筛选配置，并用当前帧相机及遮罩检查有效端点。旧 SIFT 的光轴分支继续使用其逐点掩码，空间分支恢复可见球场内的外围点。全局地标、三脚架初值和复核交点在随后调用标定时提供。

## 仅按球场模板和显式遮挡提点

`frontend` 是宿主已加载的 SuperPoint 前端，提供 `run(gray)`。帧内已有球员、球及转播图文遮罩时，可以直接将带畸变的球场模板投到原图。下面的配置在提点前保留约 32 px 的场外原灰度，按未外扩的几何场界及 `bbox`、`sift_mask` 剔除无效点。设 `pitch_margin_px=0` 即可紧贴模板填黑。视频或图片仍使用原始 BGR 传给标定与白线检测。

```python
from virtualads.calibration.ptz_joint import calibrate_keyframes, extract_masked_superpoint_features, match_keyframes

for frame in frames:
    frame["loc_feats"] = extract_masked_superpoint_features(
        frame, frontend,
        pitch_raster="projected", require_color_support=False,
        blacken_occlusions=False, pitch_margin_px=32,
        pitch_context_method="projected_template",
        pitch_length_m=105.0, pitch_width_m=68.0,
    )
matches = match_keyframes(frames, device="cuda")
result = calibrate_keyframes(frames, matches=matches, tripod_init=tripod, auto_junctions=True)
```

上例以 32 个原图像素为目标，在每帧的可见边界上估计向外保留同样纹理宽度所需的地面距离。四条边分别取样、换算米数，然后将扩大的模板沿带畸变的轮廓投影并填充。透视会让同一条边上的实际像素宽度随位置变化。后筛只对候选点的原图像素中心做反投影，使用传入的实际场长、场宽和遮挡。输入示例中的 105 和 68 应替换为本场比赛的模板尺寸。外扩量仅用于本次 SuperPoint 输入，不写入标定的场地长宽。

| `pitch_context_method` | `pitch_margin_px` 的含义 |
|---|---|
| `"pixel"`（默认） | 以可见场内像素为起点，精确保留指定欧氏距离以内的纹理。 |
| `"contour"` | 在投影后的二值场界上用 OpenCV 描边，近似保留同宽纹理。 |
| `"projected_template"` | 以指定像素数为目标，分别扩大四条地面边后投影。配合 `pitch_raster="projected"` 可直接对稀疏候选点做原场界后筛。 |

当原场边没有足够的可见证据或相机投反投影条件较差时，模板扩边自动回退到像素外扩。如果宿主缓存了提点结果，缓存键应包含构造纹理带的方法和宽度，切换参数时重新提点。

长、宽使用米。已知比赛场地尺寸时可在两处长度参数传入标定结果的 `pitch_length_m` 和 `pitch_width_m`。场地几何由该帧传入的 `K`、`w2c` 和 `dist_coeffs` 决定，投影后的弯曲边界用 OpenCV 填充，临界像素用像素中心反投影确认。镜头穿越场地平面视界或畸变正反算条件差时，函数逐块计算像素与地面的交点。运行包使用既有的 NumPy/OpenCV 依赖。

`require_color_support=False` 会跳过整图草色、白色和 31×31 邻域判断。场内的褪色草皮和阴影可以产生特征，人员和广告的排除依赖宿主提供的遮挡。设为 `True` 可保留原有颜色规则。`pitch_raster="grid"` 可独立选择原 8 px 网格。省略这两个选项沿用网格和颜色筛选。

直接从原图提取的缓存点可用同样的选项调用 `prepare_superpoint_features`。非默认配置写入返回字典中的 `pitch_filter`，其中包含几何构建方式、颜色开关和模板长宽。请将整个字典作为 `loc_feats` 传递。独立 `match_keyframes` 和 `calibrate_keyframes` 的内置匹配都会沿用该配置，按当前帧的相机和遮挡重查两个匹配分支。未标记策略的旧缓存沿用旧规则。[提点及后筛](../../joinestimate/matching/keyframes.py) · [场界构建](../../joinestimate/matching/match_spatial_frames.py)

## 返回的帧间对应

返回列表中每项包含整数 `frame_id_i`、`frame_id_j`、`num_matches`，以及 CPU NumPy float64 数组 `pts_cur (M,2)`、`pts_nb (M,2)`、`residual_weights (M,)`。两端对应原视频帧号，坐标在原始带畸变图像上，三个数组逐行对齐。近邻对应权重为 1，空间分支新加入的对应权重为 0.1。同一帧对内，空间匹配任一端距已有近邻端点 ≤ 2 px 时剔除。遮挡复查后至少保留 10 个点对的边才返回，整批没有合格边时抛出 `ValueError`。

`calibrate_keyframes(..., matches=matches)` 使用传入的点对，按当前 `frames` 的遮罩复查后求解，宿主此时可以省略描述子。相同帧、相同遮罩下，独立入口的返回值与自动匹配路径的 `result.matches` 逐行一致。需要单独查看候选时，光轴分支的 `camera_neighbor_pairs` 返回输入列表下标和夹角，空间分支的 `overlap_pairs` 同时返回球场重叠信息。[光轴近邻](../../joinestimate/matching/match_frames.py) · [球场部分重叠](../../joinestimate/matching/match_spatial_frames.py)

## 从已有全图特征或其他遮罩配置接入

部署版 SuperPoint 输出原生分辨率下的全量检测，`points` 为 3×N（x、y、置信度），`desc` 为 256×N。`prepare_superpoint_features` 使用各帧初始相机、原图、人员框和字幕遮罩筛出可见球场内的有效特征，并在合法点中按得分取最多 1024 点。全图得分最高的点可能集中在看台、广告牌和转播文字上。此例中的 `frontend` 是宿主已部署的 `StaticReplaySuperPointFrontend` 实例，`frames` 包含原图、遮罩、初始相机及标定需要的全局点。匹配时自动使用 `LightGlue(features="superpoint")`。标定结果中的 `sift_bidirectional_px` 及 `sift_matches` 表示本次所用局部特征的双向残差和对应数量。

```python
import cv2
from virtualads.calibration.ptz_joint import (
    calibrate_keyframes, match_keyframes, prepare_superpoint_features,
)

for frame in frames:
    gray = cv2.cvtColor(frame["image_bgr"], cv2.COLOR_BGR2GRAY)
    points, desc, _ = frontend.run(gray)
    frame["loc_feats"] = prepare_superpoint_features(frame, points, desc, max_keypoints=1024)
matches = match_keyframes(frames, device="cuda")
result = calibrate_keyframes(frames, matches=matches, tripod_init=tripod)
```

人物框直接放在每帧的 `bbox` 或 `bboxes`，字幕和台标直接放在同一帧的 `sift_mask`。接口内部把外扩 7 px 的人员框与非零图形像素合并，检查两端。调用者只传 `frames` 即可使用默认设备和模型；宿主已有模型时可传同设备的 `matcher` 复用权重。

需要在 SuperPoint 前把场外和遮挡像素置黑时，可以把上例的逐帧提点替换为以下调用。函数通过初始相机得到当前可见场地，沿用预热匹配的 105 × 68 m 模板和 8 像素投影网格。它在原分辨率的灰度副本上将场外、人物框和 `sift_mask` 非零像素置零，再调用宿主的 `frontend.run(gray)`。返回前再次按同一遮罩剔除点心，按原图检查草地或白漆支撑，再取置信度最高的合法点。球和转播文字可随宿主已有遮罩传入。后续白线检测和标定使用原始 `image_bgr`。

```python
from virtualads.calibration.ptz_joint import extract_masked_superpoint_features

for frame in frames:
    frame["loc_feats"] = extract_masked_superpoint_features(frame, frontend, max_keypoints=1024)
```

只将球场外置黑时，传入 `extract_masked_superpoint_features(frame, frontend, blacken_occlusions=False)`。此时网络能看到场内人物、球及字幕的原始灰度。输出端继续用相同的人员框、`sift_mask` 和原图草地/白漆条件剔除无效点，再限制点数。默认值 `True` 会在提点前同时填黑场内显式遮挡。

要让近侧白线附近的描述子读取场界外一圈原始纹理，可调用 `extract_masked_superpoint_features(frame, frontend, blacken_occlusions=False, pitch_margin_px=32)`。宽度以原图像素为单位，取非负整数，默认 0。到任一可见场内像素中心的欧氏距离不超过该宽度的像素保留原灰度。场界自身仍由该帧初始相机投影得到。返回特征的位置仍需通过原场界、遮挡和草地/白漆检查，外圈中的点不会占用输出配额。
