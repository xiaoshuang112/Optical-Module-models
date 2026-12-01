# 光模块第四槽配准的窄版 ResNet-32 对照实验

**结论：ResNet-32 将单 ROI 的 CPU 平均延迟约减半，当前第四槽自动验收继续使用 ResNet-18。** 补训消除了合成测试中超过 8 ROI px 的端点偏差，真实留出图的端点位置和高置信覆盖仍弱于 ResNet-18。

## 设置

- ResNet-32 采用三个阶段，每阶段 5 个残差块，通道数为 16 / 32 / 64。入口用步幅 2 的 3×3 卷积和步幅 2 的最大池化，阶段间使用 1×1 投影捷径。整套配准模型有 492,816 个参数。
- 两版输入均为 1024×256 灰度 ROI，使用步幅 16 的粗匹配和步幅 4 的细匹配。粗、细特征各为 64、32 通道。两版使用同一三锚点相似变换、置信门槛与槽纹方向修正，均关闭复核偏移补偿。
- ResNet-32 随机初始化。ResNet-18 沿用 ImageNet 初始化后训练得到的现有权重。这次比较可用于判断替换效果，骨干结构和预训练的影响需另外分开测量。
- 训练、验证、测试含 219、62、27 个完整且成功裁出的模块，测试另有 9 个截断模块。固定合成测试生成 256 对，其中 250 对的三个锚点完整可见。跨日使用同一个 YOLO26n V2 和同一批 16 张原图。
- 使用 RTX 3060 和 Xeon E5-2678 v3。单 ROI 延迟在模板特征已缓存的条件下测得，计入目标特征、匹配、几何拟合和槽纹方向修正。CPU 使用 PyTorch 4 线程和 OpenCV 1 线程。

## 结果

| 指标 | ResNet-18 | ResNet-32，18 轮 | ResNet-32，30 轮 |
| --- | ---: | ---: | ---: |
| 配准模型参数量 | 288.4 万 | 49.3 万 | 49.3 万 |
| 验证锚点 4 ROI px 内命中率 | **77.6%** | 51.9% | 64.0% |
| 验证锚点平均误差（ROI px） | 11.09 | 13.76 | **8.29** |
| 合成高置信候选 | **250/250** | 248/250 | 247/250 |
| 合成较差端点误差 P95（ROI px，全部候选） | **1.59** | 2.35 | 2.20 |
| 合成最大端点误差（ROI px，全部候选） | **2.48** | 97.33 | 6.63 |
| 真实留出图高置信候选 | **27/27** | **27/27** | 26/27 |
| 对照复核线的较差端点误差 P95（原图 px） | **9.17** | 15.43 | 21.61 |
| 跨日高置信候选（按进入配准的框计） | **43/43** | 42/43 | 42/43 |
| 单 ROI CPU 平均耗时（35 个 ROI） | 127.1 ms | 63.7 ms | **62.8 ms** |
| 单 ROI GPU 平均耗时（35 个 ROI） | **28.6 ms** | 36.8 ms | 36.7 ms |

18 轮时，250 对合成样本均有候选。第 44 对的端点偏差是 97.33 ROI px，对应低置信候选。第 45 对偏差为 10.05 ROI px，置信门槛仍通过。补训权重将两例偏差均压到 8 ROI px 内，合成测试的三条低置信结果保留用于复核。

真实留出集包含 27 条人工复核线，原始预标来自 ResNet-18，17 条沿用原线。单看另外 10 条人工修正样本，三版的较差端点 P95 为 10.62、19.34、25.98 原图 px。参考线来自模型预标后的人工复核，结果表示对复核线的偏差。跨日图只核对固定的 53 个检测框，其中 10 个疑似截断，另外 43 个在每版均生成中心线。

## 交错计时

每个设备先预热，在相同的 36 个 ROI 上交错运行 ResNet-18 和补训版 ResNet-32，各测 72 次。以下为平均耗时。

| 阶段 | CPU ResNet-18 | CPU ResNet-32 | GPU ResNet-18 | GPU ResNet-32 |
| --- | ---: | ---: | ---: | ---: |
| 目标 ROI 编码 | 98.2 ms | 28.1 ms | 4.0 ms | 6.3 ms |
| 粗细匹配 | 2.1 ms | 2.1 ms | 2.1 ms | 2.0 ms |
| 几何拟合与槽纹修正 | 22.6 ms | 27.4 ms | 22.2 ms | 27.0 ms |
| 总计 | 122.9 ms | 57.5 ms | 28.2 ms | 35.3 ms |

CPU 提速主要来自目标特征编码。RTX 3060 上的编码、几何拟合和槽纹修正总耗时增加，复测结果与固定测试一致。

[训练与误差曲线](registration-resnet32-ab-curves.png) · [结构化指标与阶段计时数据](registration-resnet32-ab-metrics.json)

补训从第 18 轮验证最佳权重开始，使用相同配准损失，继续训练 12 轮。

## 复现

从仓库根目录运行。设置 `DATA`、`INPUTS` 和 `OUT` 分别指向准备好的裁图数据、原图输入目录和新实验目录。数据准备见[配准说明](../registration/README.md)。

```bash
python registration/train.py --data "$DATA" --out "$OUT/pilot" \
  --backbone resnet32 --epochs 8 --pairs 1152 --batch 12

python registration/train.py --data "$DATA" --out "$OUT/adapt" \
  --backbone resnet32 --resume "$OUT/pilot/best.pt" \
  --epochs 10 --pairs 1344 --batch 12 --lr 0.00012 --weak-ratio 0.4 --seed 250673

python registration/evaluate.py --data "$DATA" --inputs "$INPUTS" \
  --weights "$OUT/adapt/best.pt" --backbone resnet32 \
  --output "$OUT/gpu-test" --split test --pairs 256 --groove-angle
```

CPU 测试指定新的输出目录并加 `--cpu --pairs 0`。跨日检查使用 `registration/check_unlabeled.py --backbone resnet32` 和对应权重。

补训命令如下。改用相应的权重路径和新输出目录复测。

```bash
python registration/train.py --data "$DATA" --out "$OUT/extended" \
  --backbone resnet32 --resume "$OUT/adapt/best.pt" --epochs 12 --pairs 1344 --batch 12 \
  --lr 0.00025 --weak-ratio 0.4 --seed 350673
```

在有 CUDA 的机器上复测交错计时。设置 `RESNET18` 指向基线配准权重。

```bash
PYTHONPATH=registration python experiments/registration-resnet32-roi-benchmark.py \
  --data "$DATA" --resnet18 "$RESNET18" --resnet32 "$OUT/extended/best.pt" \
  --output "$OUT/profile.json"
```
