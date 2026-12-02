# 第四槽配准的 HRNet-W18-Small 首层 stride 1 实验

**第四槽精度与 ResNet-18 接近，CPU 平均耗时约为 1.93 倍。** 当前自动配准继续使用 ResNet-18，CPU 提速优先验证 XFeat*。

## 设置

- 选用 `timm==1.0.22` 中的 `hrnet_w18_small`，对应 HRNet-W18-C-Small v1。仅将首个 3×3 卷积的步幅由 2 改为 1，第二个卷积保留 stride 2。Stage 4 的四个分支通道数为 16 / 32 / 64 / 128，实际步幅为 2 / 4 / 8 / 16。保留高分辨率分支参与融合，配准头读取 4 / 8 / 16 步幅的输出。整套模型含 1,529,312 个参数。[官方 HRNet](https://github.com/HRNet/HRNet-Image-Classification) · [timm 模型配置](https://github.com/huggingface/pytorch-image-models/blob/v1.0.22/timm/models/hrnet.py)
- 使用原作者训练的 ImageNet-1K 权重。源检查点 `hrnet_w18_small_v1-f460c6bc.pth` 的 SHA-256 为 `f460c6bc41ede37b23fb88129aaaf2fed6806e5a4e6ff5fb009920b539fd33f4`。训练机使用从该检查点原样提取的 426 个骨干张量，严格匹配特征网络的键和形状。[权重来源](https://huggingface.co/timm/hrnet_w18_small.ms_in1k)
- 两版都输入 1024×256 灰度 ROI，粗、细匹配特征各为 64、32 通道，沿用相似变换、槽纹方向修正和置信门槛。HRNet 的骨干和输入使用 channels-last 内存布局。
- 第 1 阶段训练 8 轮，每轮 576 对。第 2 阶段训练 10 轮，每轮 672 对，弱监督抽样概率为 0.4。batch 8 通过短跑验证，验证每轮固定 192 对。ResNet-18 基线使用 batch 12、每轮 1,152 / 1,344 对。HRNet 每轮图对数减半，优化器更新步数是基线的 75%。
- 训练、验证、测试分别包含 219、62、27 个完整模块。测试另含 9 个截断模块和 256 对已知相似变换的合成图，其中 250 对的锚点完整可见。跨日组 16 张原图使用同一个 YOLO26n V2。
- 在 RTX 3060 和 Xeon E5-2678 v3 上测量单 ROI 耗时，缓存模板特征。CPU 使用 PyTorch 4 线程和 OpenCV 1 线程。

## 结果

| 指标 | ResNet-18 | HRNet-W18-Small，首层 stride 1 | XFeat* 前次结果 |
| --- | ---: | ---: | ---: |
| 验证锚点 4 ROI px 内命中率 | 77.6% | **84.2%** | — |
| 验证锚点平均误差（ROI px） | **11.09** | 12.01 | — |
| 合成高置信候选 | 250/250 | 250/250 | 250/250 |
| 合成较差端点误差 P95（ROI px） | **1.59** | 1.79 | 1.92 |
| 真实留出高置信候选（GPU） | 27/27 | 27/27 | 27/27 |
| 第三排高置信候选（GPU） | 9/9 | 9/9 | 9/9 |
| 对照复核线的较差端点 P95（原图 px，GPU） | 9.17 | 9.13 | 9.76 |
| 跨日高置信候选（GPU） | 43/43 | 43/43 | 43/43 |
| 单 ROI CPU 平均耗时 | 125.3 ms | 242.0 ms | **74.9 ms** |
| 单 ROI GPU 平均耗时 | 28.8 ms | 40.3 ms | **21.7 ms** |

评估使用第 2 阶段第 9 轮的验证最佳权重。两版在相同的 250 对完全可见的合成测试上均通过高置信门槛。合成最差端点偏差分别为 2.48 和 2.93 ROI px。跨日 16 张原图产生相同的 53 个 YOLO 框，两版均为 43 个完整框产出高置信中心线，另外 10 个框转截断复核。XFeat* 为同机、同一 YOLO 和同一留出集的历史实验，置信判据采用其几何内点规则。

真实参考线是 ResNet-18 预标后人工复核的结果，其中 17 条未调整。只看人工调整的另外 10 条，ResNet-18 和 HRNet 的较差端点误差 P95 分别为 10.62 和 10.58 原图 px，均值分别为 5.29 和 5.63 原图 px。两版最差样本都在第三排，偏差分别为 11.02 和 10.92 原图 px。可对照复核线结果判断候选质量，独立验收仍需手绘参考线。

交错计时为每个模型、每个设备测量 72 次。ResNet-18 和 HRNet 的 CPU 目标编码平均耗时分别为 91.6 和 204.2 ms，总耗时分别为 116.7 和 229.0 ms。GPU 目标编码分别为 4.0 和 15.0 ms，总耗时分别为 28.5 和 39.6 ms。两版几何拟合与槽纹修正的耗时接近，增加的时间主要在目标 ROI 编码。

[训练与误差曲线](registration-hrnet-ab-curves.png) · [结构化指标与分段计时](registration-hrnet-ab-metrics.json) · [XFeat 实验报告](https://github.com/xiaoshuang112/Optical-Module-models/pull/6)

## 复现

从仓库根目录运行。安装 `timm==1.0.22`，设置 `DATA`、`INPUTS`、`OUT` 和 `PRETRAINED` 为准备好的裁图数据、原图输入、新输出目录和 ImageNet 权重。

```bash
python registration/train.py --data "$DATA" --out "$OUT/pilot" \
  --backbone hrnet_w18_small_s1 --pretrained "$PRETRAINED" --epochs 8 --pairs 576 --batch 8

python registration/train.py --data "$DATA" --out "$OUT/adapt" \
  --backbone hrnet_w18_small_s1 --resume "$OUT/pilot/best.pt" --epochs 10 --pairs 672 --batch 8 \
  --lr 0.00012 --weak-ratio 0.4 --seed 250673

python registration/evaluate.py --data "$DATA" --inputs "$INPUTS" \
  --backbone hrnet_w18_small_s1 --weights "$OUT/adapt/best.pt" \
  --output "$OUT/test" --split test --pairs 256 --groove-angle
```

CPU 复测指定新的输出目录并加 `--cpu --pairs 0`。跨日检查用 `registration/check_unlabeled.py` 和相同的骨干参数与配准权重。

复现交错计时需要 CUDA。设置 `RESNET18` 为基线的配准权重。

```bash
PYTHONPATH=registration python experiments/registration-hrnet-roi-benchmark.py \
  --data "$DATA" --resnet18 "$RESNET18" --hrnet_w18_small_s1 "$OUT/adapt/best.pt" \
  --output "$OUT/profile.json"
```

## 更新模板后的 L/R 锚点复测

用同一张更新后的模板复测。表格每格为高置信数 / 样本数，以及端点误差 P95。真实以原图 px 表示，合成以 ROI px 表示，P95 统计所有生成的候选。

**真实留出测试**

| 模型 | 原三点 | 仅 L/R | 五点 |
| --- | ---: | ---: | ---: |
| HRNet stride 1 | 27/27 · 9.26 | 27/27 · 11.63 | 27/27 · 4.80 |

**合成测试**

| 模型 | 原三点 | 仅 L/R | 五点 |
| --- | ---: | ---: | ---: |
| HRNet stride 1 | 250/250 · 1.79 | 250/250 · 3.12 | 249/250 · 1.56 |

**跨日高置信覆盖**

| 模型 | 原三点 | 仅 L/R | 五点 |
| --- | ---: | ---: | ---: |
| HRNet stride 1 | 43/43 | 43/43 | 43/43 |

[完整对照和复现命令](registration-anchor-lr-ab.md)


## 新版模板的锚点组合

验证组选中七点方案，真实留出端点 P95 为 4.36 原图 px。原三点加新左长线 `L_line1` 和旧右短线 `R_line` 的两个中点，留出端点 P95 为 4.32 px。两者的高置信通过均为真实留出 27/27、跨日 43/43。五点方案的匹配候选更少，可优先试用。

[完整组合对照](registration-anchor-combinations-20261202.md)
