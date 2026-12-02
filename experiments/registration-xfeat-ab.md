# 光模块第四槽配准的 XFeat 对照实验

XFeat* 使用官方预训练权重，CPU 平均配准耗时从 ResNet-18 的 125.1 ms 降到 74.9 ms，真实留出集和跨日样本的高置信候选覆盖一致。建议将保留槽纹修正的 XFeat* 纳入 CPU 配准验证，先用独立手绘的第四槽端点验收。

## 设置

- 对比当前训练好的 ResNet-18、官方稀疏 XFeat 和半稠密 XFeat*。两个 XFeat 方案共享同一组冻结权重，各视图最多保留 2,048 个特征。本实验使用官方仓库提交 `e92685f57f8318b18725c5c8c0bd28c7fe188d9a`，官方 `xfeat.pt` 的 SHA-256 为 `0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b`。[论文](https://openaccess.thecvf.com/content/CVPR2024/html/Potje_XFeat_Accelerated_Features_for_Lightweight_Image_Matching_CVPR_2024_paper.html) · [官方实现](https://github.com/verlab/accelerated_features)
- XFeat 使用双向最近邻匹配。XFeat* 在双尺度特征上增加亚像素偏移细化。两版都过滤掩膜外匹配，并用 2.5 ROI px 的 RANSAC 阈值拟合模板到目标的二维相似变换。变换出的三个模板锚点用于同一套槽纹方向修正。
- 高置信的 XFeat 候选至少需要 12 个几何内点、25% 内点率、550 ROI px 的横向内点跨度和不超过 2.5 ROI px 的内点 RMS。ResNet-18 沿用原来的锚点匹配置信门槛。
- 固定评估包含 27 个完整模块、9 个截断模块、256 个合成图对。250 个合成图对完整可见，三版的可见样本一致。跨日评估使用同一 YOLO26n V2，在 16 张图上获得相同的 53 个检测框，其中 10 个疑似截断，43 个进入配准。
- 在 RTX 3060 和 Xeon E5-2678 v3 上测量 35 个 ROI 的耗时，模板特征已缓存，CPU 使用 PyTorch 4 线程和 OpenCV 1 线程。单 ROI 计时包括目标特征、匹配、相似变换和槽纹方向修正。YOLO、读图和写图单独处理。

## 对照结果

| 指标 | ResNet-18 | XFeat | XFeat* |
| --- | ---: | ---: | ---: |
| 单 ROI CPU 平均耗时 | 125.1 ms | 83.0 ms | **74.9 ms** |
| 单 ROI GPU 平均耗时 | 29.8 ms | **15.8 ms** | 21.7 ms |
| 合成高置信候选 | **250/250** | 249/250 | **250/250** |
| 合成较差端点误差 P95（ROI px） | 1.59 | **1.16** | 1.92 |
| 合成较差端点最大误差（ROI px） | 2.48 | **2.19** | 2.48 |
| 真实留出高置信候选（CPU） | **27/27** | 22/27 | **27/27** |
| 真实留出高置信候选（GPU） | **27/27** | 21/27 | **27/27** |
| 第三排高置信候选（GPU） | **9/9** | 3/9 | **9/9** |
| CPU 对照复核线的较差端点 P95（原图 px，全部候选） | 9.17 | 7.58 | 8.53 |
| CPU 对照复核线的较差端点均值（原图 px，全部候选） | 1.96 | 4.72 | 4.99 |
| 跨日高置信候选（GPU） | **43/43** | 36/43 | **43/43** |
| 跨日 GPU 平均耗时（含 YOLO，单张原图） | 158.0 ms | **107.4 ms** | 125.1 ms |

稀疏版在全部 27 个完整模块上生成了候选。GPU 上第三排的 6 个低置信候选均因几何内点率低于 25% 而转人工复核，虽然各自有 82 到 136 个内点。XFeat* 的半稠密匹配在三版中兼顾了覆盖率和提速。

真实留出集的复核线以 ResNet-18 预标为起点，其中 17 条沿用预标。单看人工改过的 10 条，三版 CPU 端点偏差均值分别为 5.29、6.11、5.76 原图 px，P95 分别为 10.62、10.53、8.97 原图 px。跨日组缺少独立中心线，覆盖率只能说明通过各自门槛的候选数。差异仍需用独立手绘端点确认。

对 XFeat* 额外关闭槽纹方向修正后，CPU 平均耗时降为 66.1 ms，覆盖保持 27/27。27 条复核线的较差端点 P95 从 8.53 升到 9.10 原图 px，人工修正子集的 P95 从 8.97 升到 11.32 原图 px。当前比较保留槽纹修正。

[对照曲线](registration-xfeat-ab-curves.png) · [汇总指标与槽纹修正对照](registration-xfeat-ab-metrics.json)

## 复现

在仓库根目录运行。准备与现有评估相同的 `DATA` 和 `INPUTS`，设置 `XFEAT` 为官方仓库所在目录、`OUT` 为新输出目录，安装其运行所需的 `tqdm`。XFeat 结果使用官方 `weights/xfeat.pt`。

```bash
python registration/evaluate.py --data "$DATA" --inputs "$INPUTS" \
  --xfeat-repo "$XFEAT" --weights "$XFEAT/weights/xfeat.pt" \
  --method xfeat-star --top-k 2048 --output "$OUT/xfeat-star-test" \
  --split test --pairs 256 --groove-angle
```

稀疏版使用 `--method xfeat`。CPU 复测指定新的输出目录并使用 `--cpu --pairs 0`。跨日检查使用 `registration/check_unlabeled.py` 和相同的骨干、权重、特征数量参数。

## 更新模板后的 L/R 锚点复测

用同一张更新后的模板复测。表格每格为高置信数 / 样本数，以及端点误差 P95。真实以原图 px 表示，合成以 ROI px 表示，P95 统计所有生成的候选。

**真实留出测试**

| 模型 | 原三点 | 仅 L/R | 五点 |
| --- | ---: | ---: | ---: |
| XFeat | 22/27 · 7.30 | 27/27 · 11.70 | 26/27 · 10.58 |
| XFeat* | 27/27 · 7.94 | 24/27 · 12.48 | 16/27 · 38.94 |

**合成测试**

| 模型 | 原三点 | 仅 L/R | 五点 |
| --- | ---: | ---: | ---: |
| XFeat | 249/250 · 1.16 | 245/250 · 1.63 | 247/250 · 1.38 |
| XFeat* | 250/250 · 1.92 | 197/250 · 3.72 | 233/250 · 2.01 |

**跨日高置信覆盖**

| 模型 | 原三点 | 仅 L/R | 五点 |
| --- | ---: | ---: | ---: |
| XFeat | 36/43 | 42/43 | 42/43 |
| XFeat* | 43/43 | 34/43 | 33/43 |

[完整对照和复现命令](https://github.com/xiaoshuang112/Optical-Module-models/blob/245a85011f2473739470611deeaa83785830a14f/experiments/registration-anchor-lr-ab.md)

## 新版模板的锚点组合（2026-12-02）

验证组筛选组合，固定留出组复核。误差为原图端点 P95，分数为高置信通过数。

| 模型 | 验证组选出 | 留出原方案 | 留出所选 | 跨日所选 |
|---|---|---:|---:|---:|
| XFeat | 旧短线对 | 7.30 px · 22/27 | 11.70 px · 27/27 | 42/43 |
| XFeat* | 全 ROI 匹配 | 7.94 px · 27/27 | 7.94 px · 27/27 | 43/43 |

稀疏 XFeat 选用旧短线周围的特征，留出高置信通过增加，端点 P95 也升高。XFeat* 保留全 ROI 匹配。

[完整报告、复现命令、图表和指标 CSV](https://github.com/xiaoshuang112/Optical-Module-models/blob/93796f28957628f6a4953bdd831a3849d769ff76/experiments/registration-anchor-combinations-20261202.md)
