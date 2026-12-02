# HRNet-W18-Small 五点配准 ONNX

[下载 ONNX](../artifacts/registration/hrnet_w18_small_s1_five_anchor.onnx)

模型来自 [HRNet 五点配置](../registration/README.md#hrnet-五点配置) 的已训最佳权重。首层步幅为 1，锚点顺序为 `left_line` 中点、`hole1` 孔心、`hole2` 孔心、`L_line1` 中点、`R_line` 中点。

## ONNX 接口

ONNX opset 17，权重为 FP32，固定 batch 1。模板和目标分别等比归一化到 1024×256，按 NCHW 输入。点坐标使用归一化 ROI 内的 `(x, y)` 像素坐标。

| 张量 | 类型与形状 | 内容 |
|---|---|---|
| `template` | uint8 `[1,1,256,1024]` | 模板灰度 ROI，值域 0～255 |
| `target` | uint8 `[1,1,256,1024]` | 目标灰度 ROI，值域 0～255 |
| `template_anchors` | float32 `[1,5,2]` | 模板上的五个锚点 |
| `points` | float32 `[1,5,5,2]` | 每个锚点在目标 ROI 中的 5 个匹配候选 |
| `coarse_probability` | float32 `[1,5,5]` | 候选的粗匹配概率 |
| `cosine` | float32 `[1,5,5]` | 细匹配余弦相似度 |
| `concentration` | float32 `[1,5,5]` | 细匹配概率峰值 |

ONNX 执行双图特征提取和锚点匹配。调用端用候选点做相似变换拟合与槽纹修正，再把模板第四槽线的两个端点映射回原图。

## 从原图调用

Python 示例沿用仓库的配准后处理，在现有 Python 环境中安装 `onnxruntime`。将 `TEMPLATE` 和 `ANNOTATION` 指向标准模板图和对应 LabelMe JSON，`IMAGE` 指向目标原图。将示例中的四个坐标替换为 YOLO 输出的模块框。

```bash
PYTHONPATH=registration python experiments/run_hrnet_onnx.py \
  --model artifacts/registration/hrnet_w18_small_s1_five_anchor.onnx \
  --template-image "$TEMPLATE" --template-json "$ANNOTATION" \
  --image "$IMAGE" --box 440 1350 3100 2010
```

输出 JSON 的 `points` 为两个原图像素端点。置信状态为 `strong_candidate`、`weak_candidate` 或 `no_hypothesis`，最后一种的 `points` 为 `null`。

## 重导出

安装 `timm==1.0.22` 与 `onnx`。令 `WEIGHTS` 指向 HRNet 配准最佳权重。

```bash
PYTHONPATH=registration python experiments/export_hrnet_onnx.py \
  --weights "$WEIGHTS" --output work/hrnet_w18_small_s1_five_anchor.onnx
```

源权重 SHA-256 为 `9e4d5ac319faf3f4b8d279ba160a5f828ef88b1f23b447210c21f05ff44ebb7e`。发布 ONNX 的 SHA-256 为 `f00ebc49c6ac00b3781e98626097e17b0ca1e0bf15ce01583e2b00f06f2b2761`。

## CPU 一致性验证

ONNX Runtime 1.16.0 与 PyTorch 2.6.0 在相同裁图和相同后处理下，固定留出组均通过 27/27，跨日组均通过 43/43。留出组 ONNX 端点误差 P95 为 4.32 原图 px。70 个模块的 ONNX 与 PyTorch 输出端点，各坐标分量最大绝对差为 0.000437 原图 px。跨日组统计高置信通过数。

另验证了原图加检测框的 Python 示例，第 4 槽的两个端点可直接还原到原图坐标。
