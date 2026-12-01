# 光模块第四槽配准的 ResNeXt-50 对照实验

## 实验设置

- 实验基于 `e7206e3`。候选骨干使用 TorchVision 的 `resnext50_32x4d`，截取至 `layer3`，输入为 1024×256 灰度 ROI。匹配器输出 64 通道粗特征和 32 通道细特征。
- 两版配准均使用相同的模板、固定裁图、粗细匹配、三锚点二维相似变换、候选门槛及槽纹方向修正。两版均关闭基于人工复核拟合的偏移补偿，以便衡量骨干更换后的变化。
- 训练、验证、测试分别有 219、62、27 个完整且成功裁出的模块，按采集分组划分。测试另含 9 个截断模块。合成测试每版都用种子 `4137205` 生成 256 对，完整可见样本从相同的变换和遮挡规则筛选。
- 两版由对应的 ImageNet-1K 预训练权重初始化。第一阶段训练 8 轮，每轮 1,152 对，学习率 0.00025，种子 15673。第二阶段训练 10 轮，每轮 1,344 对，学习率 0.00012，种子 250673，弱监督图对抽样概率 0.4。两阶段 batch 均为 12，验证每轮固定 192 对。
- 在 RTX 3060 上完成训练和 GPU 评估。CPU 计时使用同机 Xeon E5-2678 v3，PyTorch 4 线程与 OpenCV 1 线程。35 个 ROI 的计时覆盖目标特征、匹配、相似变换与槽纹方向修正，模板特征已缓存，YOLO 和读写图像另计。

## 结果

**保留 ResNet-18 用于当前标注流程。** ResNeXt-50 在已知变换的验证图对上找锚点更准，但完成几何拟合和槽纹方向修正后，第四槽端点误差没有一致改善。相同置信门槛下，两批真实图各有一个完整模块从高置信降为低置信。单 ROI 平均延迟分别增加到 GPU 的 1.55 倍、CPU 的 3.72 倍。

| 指标 | ResNet-18 | ResNeXt-50 32×4d |
| --- | ---: | ---: |
| 配准模型参数量 | 288.4 万 | 883.4 万 |
| 最终验证锚点平均误差（ROI px） | 11.09 | **4.73** |
| 最终验证锚点 4 ROI px 内命中率 | 77.6% | **85.1%** |
| 合成测试高置信覆盖 | 250/250 | 250/250 |
| 合成测试中点误差 P95（ROI px） | 1.25 | 1.27 |
| 合成测试较差端点误差 P95（ROI px） | 1.59 | 1.60 |
| 合成测试最差端点误差（ROI px） | **2.48** | 3.63 |
| 真实留出集高置信覆盖 | **27/27** | 26/27 |
| 真实第三排高置信覆盖 | **9/9** | 8/9 |
| 对照复核线的端点误差，均值 / P95（原图 px） | 1.96 / 9.17 | 2.84 / 9.32 |
| 单 ROI 平均耗时，GPU | **28.7 ms** | 44.4 ms |
| 单 ROI 平均耗时，CPU | **121.6 ms** | 452.4 ms |
| 跨日高置信覆盖（按进入配准的框计） | **43/43** | 42/43 |

真实留出集的 27 条参考线均由 ResNet-18 预标后人工复核，其中 17 条沿用预标位置。只看人工修正的 10 条时，两版中点平均偏差同为 5.29–5.30 原图 px，ResNeXt-50 的较差端点均值从 5.29 升到 5.46，P95 从 10.62 降到 10.26。此次没有独立手绘的第四槽线，真实线段偏差可能偏向预标模型。

真实留出集新增的低置信候选出现在第三排。ResNeXt-50 在该样本的三锚点拟合 RMS 是 0.42 ROI px，最低匹配余弦相似度为 0.473，低于 0.50 的既有门槛。

跨日 16 张图，两版收到同一批 53 个 YOLO 框，均把 10 个疑似截断框送复核，各为另外 43 个框产出中心线。两版相对于绿色结构参照的高度差 P95 分别为 6.31 和 6.83 ROI px。这批图缺少手工框和中心线，因此只比较配准候选覆盖和结构参照差异。

## 产物

[训练与误差曲线](registration-resnext50-ab-curves.png) · [结构化指标](registration-resnext50-ab-metrics.json)

ResNeXt-50 训练历时 16 分 24 秒，评估使用第二阶段第 10 轮选出的权重。报告的实验结论对应一次对照训练和固定数据划分。

## 复现

从仓库根目录运行。按[配准说明](../registration/README.md)生成裁图清单及弱监督图对。设置 `DATA`、`INPUTS`、`PRETRAINED` 和 `OUT`，分别指向准备好的裁图数据、原图输入目录、TorchVision 预训练文件 `resnext50_32x4d-7cdf4587.pth` 和一个新实验目录。

```bash
python registration/train.py --data "$DATA" --out "$OUT/pilot" \
  --backbone resnext50_32x4d --pretrained "$PRETRAINED" --epochs 8 --pairs 1152 --batch 12

python registration/train.py --data "$DATA" --out "$OUT/adapt" \
  --backbone resnext50_32x4d --resume "$OUT/pilot/best.pt" \
  --epochs 10 --pairs 1344 --batch 12 --lr 0.00012 --weak-ratio 0.4 --seed 250673

python registration/evaluate.py --data "$DATA" --inputs "$INPUTS" \
  --weights "$OUT/adapt/best.pt" --backbone resnext50_32x4d \
  --output "$OUT/gpu-test" --split test --pairs 256 --groove-angle
```

CPU 复测使用新的输出目录并传入 `--cpu --pairs 0`。跨日验证运行 `registration/check_unlabeled.py`，两版使用相同的 YOLO26n V2 权重和同一组 16 张原图。ResNet-18 用 `--backbone resnet18` 并传入对应权重。
