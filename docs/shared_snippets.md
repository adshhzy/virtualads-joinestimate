# 分享正文中的 Python 片段

以下代码块按[原对话](https://chatgpt.com/share/6af049e1-aeb0-83ec-901b-469785ce7561)中的顺序提取，缩进、注释和省略号均保留。标题说明该段在分享回复中引用现有代码，还是提出修改建议。

## 对入口脚本的分析

### 建议示例 · 稀疏最小二乘配置

```python
result = least_squares(
    residual_fn,
    x0,
    method="trf",
    jac="2-point",
    jac_sparsity=sparsity,
    tr_solver="lsmr",
    x_scale="jac",
    ...
)
```

### 现有实现摘录 · 按最少匹配数筛选帧对

```python
filtered = [r for r in all_results if r['num_matches'] >= args.min_matches]
```

### 现有实现摘录 · 初始化畸变多项式

```python
poly_k1 = np.asarray([k1_all.mean()] * (poly_deg + 1))
```

### 建议示例 · 用均值初始化常数项

```python
poly_k1 = np.zeros(poly_deg + 1, dtype=np.float64)
poly_k1[-1] = float(k1_all.mean())
```

### 建议示例 · 从刚体变换得到相机朝向和位置

```python
R = w2c[:3, :3]
t = w2c[:3, 3]

lookat = R[2, :]          # 等价于 c2w[:3, 2]
camera_center = -R.T @ t  # 等价于 c2w[:3, 3]
```

## 对四个文件的联合分析

### 现有实现摘录 · 反向匹配的畸变系数

```python
pts3d2, _ = unproject(
    pts2, K2, w2c2, dist_coeffs1, grounding=False
)
```

### 建议示例 · 使用源帧的畸变系数

```python
pts3d2, _ = unproject(
    pts2, K2, w2c2, dist_coeffs2, grounding=False
)
```

### 现有实现摘录 · 两个残差权重参数的名称

```python
local_points_total_weights
global_points_total_weights
```

### 现有实现摘录 · 在线和离线共用的求解配置

```python
least_squares(
    loss_func_online if online else loss_func_offline,
    params_init,
    args=loss_args,
    method="lm",
    ...
)
```

### 建议示例 · 在一次残差计算中按帧复用相机状态

```python
camera_states = [
    parse_params(resolution, cam, tripod_params, distort_params)
    for cam in camera_params_lst
]
```

### 建议示例 · 直接构造世界到相机的刚体变换

```python
Rw2c = Rc2w.T
tw2c = -Rw2c @ camera_center
```

### 现有实现摘录 · 先旋转整图再裁取局部区域

```python
rotated_image = cv2.warpAffine(
    image,
    rotation_matrix,
    (image.shape[1], image.shape[0]),
    borderMode=cv2.BORDER_REFLECT,
)
cropped_image = cv2.getRectSubPix(...)
```

### 建议示例 · 直接生成局部图像

```python
roi = cv2.warpAffine(
    image,
    image_to_roi_matrix,
    (roi_width, roi_height),
    borderMode=cv2.BORDER_REFLECT,
)
```

### 现有实现摘录 · 可视化时再次检测场线

```python
paired = line_detector(frame_rgb, K0, w2c0, dc0, bboxes)
```
