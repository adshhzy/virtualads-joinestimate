# 畸变曲线自变量与底层对照实验

生产 `calibrate_keyframes` 的签名、输入字段和 `CalibrationResult` 字段保持不变，默认仍以 `focal / height` 为畸变曲线自变量。`fovy_rad` 当前是底层求解对照选项，由研究调用方显式写入求解输入；它尚未接入业务预热及视频扫描的默认曲线消费路径。

## 两个模型的定义

每一行共享系数仍按高次到常数排列，例如三次曲线为 `k1 = a3*x**3 + a2*x**2 + a1*x + a0`。一行表示 k1，两行分别表示 k1、k2；逐帧 `dist_coeffs` 是在该帧镜头状态上求值后的 OpenCV 畸变系数，与多项式系数不同。

| `distortion_variable` | 自变量 x | 单位 |
|---|---|---|
| `focal_over_height` | `f / H = 0.5 / tan(fovy/2)` | 无量纲 |
| `fovy_rad` | `fovy = 2*atan(0.5*H/f)` | 完整垂直视场角，弧度 |

其中 H 是原图高度，f 是当前 PTZ 模型的方形像素焦距。`fovy_rad` 不是角度制，也不是半视场角。显示在画面上的 FOV 度数只用于阅读，不能直接代入以弧度拟合的曲线。

两种三次多项式代表不同的函数族。由于两种自变量之间是非线性变换，不能只更改标签或调换系数顺序，将一个三次多项式精确换成另一个三次多项式。需要新初值时，应在明确的焦段上评估原曲线，再用目标自变量重拟合，并记录转换范围、初始 k1 偏差和相应的像素投影差。观测焦段之外的外推也应单独检查。

求解器的节点参数化仍用于改善优化条件，但节点应位于所选自变量的范围内。它在同一种多项式函数族内改变优化坐标；切换 `focal_over_height` 与 `fovy_rad` 则改变函数族，二者不能混为同一种操作。

### 端点外推与可辨识性

令 `theta = fovy`、`z = f/H`，则

```text
z = 0.5 * cot(theta/2)
dz/dtheta = -0.25 * csc(theta/2)**2
```

在固定分辨率、固定理想像素位置，且仅有 k1 径向畸变时，令 R 为该点到主点的理想像素半径，带符号径向像素位移为 `delta_r = k1 * R**3 / (H*z)**2`。由当前径向模型直接推导：

```text
若 k1 = P(z) = a3*z**3 + a2*z**2 + a1*z + a0：
delta_r = (R**3/H**2) * (a3*z + a2 + a1/z + a0/z**2)

若 k1 = Q(theta)，Q 为三次多项式：
delta_r = (4*R**3/H**2) * Q(theta) * tan(theta/2)**2
```

因此在长焦极限 `theta → 0`，有限的 `Q(theta)` 使这个固定像素位置的径向位移趋于零；`P(z)` 的非零三次项则会给出不同的外推形状。这是不同的模型假设，不能据此认定以 FOV 为自变量在物理上天然正确；真实变焦镜头是否符合该端点假设，需要焦段覆盖与独立图像观测验证。存在 k2 时还需加入对应的五次半径项，不能只用上式判断总畸变。

当前节点优化已缓解直接优化单项式系数的尺度问题；更换自变量后仍应区分数值条件、观测覆盖与参数可辨识性。它不会新增地面高度信息，也不会自动解除机位 Y 与场宽的耦合。关于多项式拟合的数值条件和降幂系数约定，参见 [NumPy polyfit 文档](https://numpy.org/doc/stable/reference/generated/numpy.polyfit.html)。

拟合对照应同时检查独立白漆点、SIFT 留出误差、全局点、共享参数、共同焦段和外推域。`ftol`、`xtol` 和 `gtol` 是不同停止条件；成功返回或步数更少不能单独证明物理模型更准确或达到全局最优。[SciPy least_squares 文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html)

## 底层调用和传递

准备好的求解输入通过 `estimate_kwargs["distortion_variable"]` 指定轴；省略时按历史 `focal_over_height` 解释。未知标签会被拒绝。[变量定义](../../joinestimate/geometry/distortion_curve.py)

```python
from joinestimate.solver.shared_pitch_width import fit, write_fit

saved["estimate_kwargs"]["distortion_variable"] = "fovy_rad"
# 必须是已经在 fovy 弧度上拟合的系数；不能原样传入 f/H 曲线。
saved["estimate_kwargs"]["distort_params_init"] = curve_in_fovy_radians
fitted, report, rows = fit(saved, **saved["pitch_width_options"])
write_fit(output_dir, saved, fitted, report, rows)
```

`stage2_problem` 将一阶段的曲线系数和变量标签一起传递到二阶段。初始曲线只转换一次，不能在二阶段把已经采用目标自变量的系数再次当作旧曲线转换。残差、相机重建、节点位置、近侧权重参考和局部数值 Jacobian 必须使用同一个标签。

直接计算某帧的相机时，显式将标签传给底层接口：

```python
from joinestimate.utils import parse_params

K, w2c, dist_coeffs = parse_params(
    resolution, ptz_rad, tripod_params, coefficients,
    distortion_variable=report["distortion_variable"],
)
```

`utils.estimate` 的底层离线与在线调用均应显式传同一个 `distortion_variable`；在线模式可固定共享曲线，只更新单帧 PTZ。`utils.estimate_bound` 本次仅覆盖 `online=False` 的离线路径，其在线分支原有的位置参数布局问题未在本次扩大修复，不能作为已支持的新轴在线入口。上述能力不表示原业务系统的相机参数容器已理解新变量；原宿主 `set_distort_params` 的裸数组路径不能自动辨认轴。

## 保存、可视化与兼容边界

`fit` 报告和 `write_fit` 的 NPZ 会随系数保存 `distortion_variable`。旧文件没有标签时仍按 `focal_over_height` 读取。研究脚本自行写 NPZ/JSON 时必须同时保存标签，不能只保存 `distort_params` 数组；单看 `(1,4)` 或 `(2,4)` 的形状无法判断自变量。

研究包装调用如果返回了带 `fovy_rad` 报告的 `CalibrationResult`，应从对应的 `stage1`/`stage2` 报告读取标签。`distort_params` 本身仍是普通数组，不携带可在任意 NumPy 转换或外部序列化后恢复的轴信息。直接从该对象取得每帧 `K/w2c/dist_coeffs` 可渲染已标定的帧；将曲线用于新帧时必须同时携带轴。

可视化归档分别给 `initial_model`、`final_model` 保存标签，图库的图片、相机日志和系数表按各自标签显示。旧版无标签归档继续以 `f/H` 显示。旧 `viz_compare_frames.py --data_dir ... --refined ...` 分支也从同目录 NPZ/模型读取并传递标签；NPZ 中未单列 `init_distortion_variable` 时，优先保留模型 JSON 显式给出的初始轴，两处均未给出时才沿用最终曲线的 `distortion_variable`。模型 JSON 与 NPZ 的初始轴或最终轴声明冲突时拒绝绘制。可视化使用保存的实际逐帧相机，不根据错误默认值重新解释实验曲线。

`calibrate_video_keyframes` 当前明确拒绝任一阶段声明 `fovy_rad` 的参考标定，以免视频扫描器或降低曲线次数的路径把它按 `f/H` 求值。原 `calibrate_keyframes` 没有新增切换参数，生产默认未改变。实验结果要进入业务在线估计前，必须先完成相机参数容器、检查点保存/恢复和视频扫描的标签传递，不能把实验的裸系数替换到旧配置中。

边界回归见 [test_distortion_variable_boundaries.py](../../tests/geometry/test_distortion_variable_boundaries.py)：核对初始/最终模型采用不同轴时的归档和真实图库回放、旧归档兼容、标签冲突拒绝，以及视频入口在加载或扫描前拒绝不兼容模型。

## 本场 A/B/404 帧实测（2026-11-18）

两种变量均使用三次 k1、k2=0、共享 PTZ 和场长场宽、原 SIFT 权重策略、float64 白漆及节点参数化。主对照包括固定二阶段观测/权重的六次求解，以及从原图重新检测的六次完整两阶段估计。三组固定观测的非曲线输入和求解器依赖源码均核对一致；404 帧原模型的完整重跑逐值复现此前 float64 生产结果。

下表为完整两阶段结果的同一批原图白漆复核点，单位 px。复核点不直接作为人工真值加入拟合，但可能靠近自动检测的训练点，不能把全部点称为严格独立留出。

| 数据 | 复核点数 | f/H 三次 | fovy 三次 | API 耗时 f/H / fovy |
|---|---:|---:|---:|---:|
| A，52 帧 | 83 | 2.77255 | 2.73265 | 13.64 / 14.30 s |
| B，52 帧 | 46 | 3.27342 | 3.26333 | 14.96 / 14.03 s |
| 扩充组，404 帧 | 129 | 2.56346 | 2.55998 | 146.12 / 153.95 s |

在所有六个完整解的共同 FOV 区间 `[0.1427235, 0.2630080] rad`，仅改变曲线、固定同一理想图角时，A/B 两组最大径向位移分歧从 2.7002 降至 0.8412 px；A/404 则从 3.4185 增至 5.3289 px，B/404 从 5.8252 降至 5.1536 px。它表示曲线差异，不是广告的实际误差。A/B 更接近没有转化为一致的跨批改善：其独立解在 3466 个留出 SIFT 对上的跨批误差从 8.01489 增至 8.21051 px；404 同一留出集基本不变，1.97097 → 1.97004 px。

404 帧近侧白线 42 点均值为 1.42805 → 1.43687 px，中场线 4 点为 6.44254 → 6.52155 px，中圈 43 点为 3.13811 → 3.11614 px；右禁区前沿额外 8 点为 5.62578 → 5.57765 px。全部模型的训练观测并集之外仅剩 7 个严格空间留出点，其误差为 2.21586 → 2.23002 px。新增 300 帧没有额外独立人工白漆真值；固定原模型 8151 个白漆样本复评分的均值为 3.65067 → 3.64653 px，该集合仍属于训练观测。

因此当前证据支持保留两种底层选项，并维持生产 f/H 默认值；不把 fovy 直接作为稳定性或精度升级。完整对照每种只计时一次，秒级差异需结合运行波动理解。两种函数族的初始曲线只能近似匹配，实验文件记录了初始化差值，不宣称完全相同的曲线初值。

另外固定 404 帧的观测、PTZ/机位/场地初值及权重，仅用另一函数族的最终曲线重拟合本族初始曲线，再分别优化。相对各自原解，最终曲线的最大理想图角变化仅为 fovy 0.001035 px、f/H 0.000266 px，两者均 5 次函数评估。这支持本次两个模型之间的差异并非由所测试的曲线初值造成，但不是全局最优或任意初值稳定性的证明。

完整实验数据保存在工作区 `research/lens_variable_comparison/`，包含各组求解输入、输出、源码快照、逐点/逐线评分、曲线图和复现脚本；比赛数据不进入部署包。此次完整回归 167 项通过，并核对部署 ZIP 的 49 个 Python 成员与源文件逐字节一致。

后续针对局部焦段外推的可逆性与弱平滑对照，见 [LENS_REGULARIZATION.md](LENS_REGULARIZATION.md)。该对照固定工程域与先验尺度，不用 404 帧结果调参；它不改变本页的高层接口与默认模型。
