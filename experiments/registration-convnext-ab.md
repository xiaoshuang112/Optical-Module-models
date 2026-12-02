# 第四槽配准的 ConvNeXt V2 Atto 对照实验

**保留 ResNet-18 做自动配准，CPU 提速优先验证 XFeat*。** ConvNeXt V2 Atto 的验证锚点更准，单 ROI CPU 耗时小幅减少。第四槽端点误差尾部和高置信覆盖弱于 ResNet-18，且有一例偏差约 48 原图像素的高置信候选。

## 设置

- 使用官方 ConvNeXt V2 Atto ImageNet-1K 权重。配准网络截取前三阶段，残差块数为 2 / 2 / 6，通道数为 40 / 80 / 160，保留原模型的深度卷积、LayerNorm 和全局响应归一化。截取后的完整配准模型含 1,565,128 个参数。[官方模型与权重](https://github.com/facebookresearch/ConvNeXt-V2#results-and-pre-trained-models)
- 两版都使用 1024×256 灰度 ROI，特征步幅为 4 / 8 / 16，粗、细特征各 64、32 通道。沿用相同的匹配头、三锚点几何、槽纹方向修正和置信门槛。
- 候选执行与已有 ResNet-18 相同的训练配方。第一阶段 8 轮、每轮 1,152 对，第二阶段 10 轮、每轮 1,344 对，弱监督图对抽样概率 0.4。两阶段 batch 均为 12。两版均从各自的 ImageNet 权重初始化。
- 固定数据包含 219 个完整训练模块、62 个验证模块和 27 个真实留出模块。256 个已知变换的合成图对中有 250 对锚点完整可见。跨日验证共 16 张原图，三版使用相同的 YOLO26n V2。
- 设备为 RTX 3060 和 Xeon E5-2678 v3。配准计时缓存模板特征，统计目标特征计算、匹配、几何拟合和槽纹方向修正，CPU 使用 PyTorch 4 线程与 OpenCV 1 线程。XFeat* 数字来自同机、同数据和相同计时口径的前一轮实验。

## 结果

| 指标 | ResNet-18 | ConvNeXt V2 Atto | XFeat* |
| --- | ---: | ---: | ---: |
| 验证锚点平均误差（ROI px） | 11.09 | **3.27** | — |
| 验证锚点 4 ROI px 内命中率 | 77.6% | **83.2%** | — |
| 合成高置信候选 | 250/250 | 250/250 | 250/250 |
| 合成较差端点误差 P95（ROI px） | **1.59** | 2.01 | 1.92 |
| 真实留出高置信候选（GPU） | **27/27** | 25/27 | **27/27** |
| 第三排高置信候选（GPU） | **9/9** | 7/9 | **9/9** |
| 对照复核线的较差端点 P95（原图 px，GPU） | **9.17** | 11.62 | 9.76 |
| 跨日高置信候选（GPU） | **43/43** | 41/43 | **43/43** |
| 单 ROI CPU 平均耗时 | 126.8 ms | 117.7 ms | **74.9 ms** |
| 单 ROI GPU 平均耗时 | 29.0 ms | 33.7 ms | **21.7 ms** |

真实留出集中，ConvNeXt 的两条低置信候选都在第三排，最弱锚点余弦相似度低于 0.50。偏差最大的高置信候选也在第三排，端点最大偏差 47.99 原图 px，而预测中点到复核线的垂直距离只有 2.85 原图 px，主要偏差沿槽方向。该样本在 ResNet-18 下的端点偏差为 2.87 原图 px。

27 条真实参考线来自 ResNet-18 预标后的人工复核，17 条沿用初始标注。单看修正过的 10 条线，ResNet-18 和 ConvNeXt 的端点误差 P95 分别为 10.62 和 31.72 原图 px。表内真实线端点误差用于比较对复核线的偏差。跨日 16 张图上，三版均为相同的 43 个完整框生成候选，XFeat* 的置信判据按其匹配内点计算。

交错计时在相同的 36 个 ROI 上为每个模型、每个设备测量 72 次。ResNet-18 和 ConvNeXt 的 CPU 编码分别为 102.5 和 85.9 ms，总耗时为 127.2 和 111.9 ms。GPU 编码分别为 4.0 和 7.0 ms，总耗时为 27.8 和 32.8 ms。

[对照曲线](registration-convnext-ab-curves.png) · [结构化指标与分段计时](registration-convnext-ab-metrics.json) · [XFeat 实验报告](https://github.com/xiaoshuang112/Optical-Module-models/blob/156cc9b70b89afc929eb677068fcbf84555dd158/experiments/registration-xfeat-ab.md)

评估采用第二阶段第 10 轮权重。官方预训练权重采用 CC BY-NC 4.0。[官方许可](https://github.com/facebookresearch/ConvNeXt-V2/blob/main/LICENSE)

## 复现

从仓库根目录运行。配置 `DATA`、`INPUTS`、`OUT` 和 `PRETRAINED` 分别指向准备好的裁图数据、原图输入、新输出目录和官方 `convnextv2_atto_1k_224_ema.pt`。

```bash
python registration/train.py --data "$DATA" --out "$OUT/pilot" \
  --backbone convnextv2_atto --pretrained "$PRETRAINED" --epochs 8 --pairs 1152 --batch 12
python registration/train.py --data "$DATA" --out "$OUT/adapt" \
  --backbone convnextv2_atto --resume "$OUT/pilot/best.pt" --epochs 10 --pairs 1344 --batch 12 \
  --lr 0.00012 --weak-ratio 0.4 --seed 250673
python registration/evaluate.py --data "$DATA" --inputs "$INPUTS" \
  --weights "$OUT/adapt/best.pt" --backbone convnextv2_atto \
  --output "$OUT/test" --split test --pairs 256 --groove-angle
```

CPU 复测使用新的输出目录和 `--cpu --pairs 0`。跨日检查使用 `registration/check_unlabeled.py` 和同一套配准权重，传入 `--backbone convnextv2_atto`。

在带 CUDA 的机器上复现交错计时。设置 `RESNET18` 为基线的配准权重。

```bash
PYTHONPATH=registration python experiments/registration-convnext-roi-benchmark.py \
  --data "$DATA" --resnet18 "$RESNET18" --convnextv2_atto "$OUT/adapt/best.pt" \
  --output "$OUT/profile.json"
```

## 更新模板后的 L/R 锚点复测

用同一张更新后的模板复测。表格每格为高置信数 / 样本数，以及端点误差 P95。真实以原图 px 表示，合成以 ROI px 表示，P95 统计所有生成的候选。

**真实留出测试**

| 模型 | 原三点 | 仅 L/R | 五点 |
| --- | ---: | ---: | ---: |
| ConvNeXt Atto | 25/27 · 11.61 | 27/27 · 31.76 | 20/27 · 15.37 |

**合成测试**

| 模型 | 原三点 | 仅 L/R | 五点 |
| --- | ---: | ---: | ---: |
| ConvNeXt Atto | 250/250 · 2.01 | 250/250 · 10.93 | 196/250 · 3.39 |

**跨日高置信覆盖**

| 模型 | 原三点 | 仅 L/R | 五点 |
| --- | ---: | ---: | ---: |
| ConvNeXt Atto | 41/43 | 43/43 | 33/43 |

[完整对照和复现命令](https://github.com/xiaoshuang112/Optical-Module-models/blob/245a85011f2473739470611deeaa83785830a14f/experiments/registration-anchor-lr-ab.md)

## 新版模板的锚点组合（2026-12-02）

验证组筛选组合，固定留出组复核。误差为原图端点 P95，分数为高置信通过数。

| 模型 | 验证组选出 | 留出原方案 | 留出所选 | 跨日所选 |
|---|---|---:|---:|---:|
| ConvNeXt V2 Atto | 下孔中心 + 新长线对 | 11.61 px · 25/27 | 7.67 px · 27/27 | 43/43 |

验证组选出下孔中心与两条新长线的中点。手调过的 10 个留出模块上，端点 P95 从 31.71 降到 4.51 原图 px。

[完整报告、复现命令、图表和指标 CSV](https://github.com/xiaoshuang112/Optical-Module-models/blob/93796f28957628f6a4953bdd831a3849d769ff76/experiments/registration-anchor-combinations-20261202.md)
