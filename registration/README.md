# 双图配准和第四槽中心线

配准网络使用共享 ResNet-18 特征，以模板的左线和两个孔中心为查询，在目标 ROI 中匹配。几何求解仅估计二维相似变换。可加入槽纹方向约束，减少左线中点沿接缝上下偏移带来的角度误差。

## 数据布局

```text
work/registration_inputs/
├── template/
│   ├── optical_module_template_v1.jpg
│   └── optical_module_template_v1.json
├── 2026-11-17/                       # 原图与已复核的 LabelMe 框
└── 2026-11-17-registration-review/
    └── registration_review.csv      # 纹理基线的逐模块清单
```

模板 JSON 包含 `gmk`、`left_line`、`hole1`、`hole2` 和 `c_line`。采集文件使用原始时间戳文件名。从原图裁成 1024×256 ROI，模板来源图排除在目标集合外。以下命令均从仓库根目录运行。

先运行纹理基线预标以产生逐模块清单，然后用已训 YOLO26n 权重生成裁图。已有清单时直接运行第二条命令。

```bash
python registration/optical_module_registration_prelabel.py \
  --template-image work/registration_inputs/template/optical_module_template_v1.jpg \
  --template-json work/registration_inputs/template/optical_module_template_v1.json \
  --data-dir work/registration_inputs/2026-11-17 \
  --output-dir work/registration_inputs/2026-11-17-registration-review

python registration/prepare.py --inputs work/registration_inputs \
  --weights work/det_runs/gmk_yolo26n_1280_reviewed_v2/weights/best.pt \
  --output work/registration_data
```

## 训练与测试

首轮用标准模板和同一真实 ROI 生成有精确相对变换的增强图对。第二轮从首轮权重继续，用训练分组内高置信纹理结果加入跨模块弱监督。ResNet-18 初始化通过 `--pretrained` 指向本地权重。省略即从随机初始化训练。

```bash
python registration/train.py --data work/registration_data --out work/reg_runs/pilot \
  --pretrained work/weights/resnet18-f37072fd.pth --epochs 8 --pairs 1152 --batch 12

python registration/bootstrap.py --data work/registration_data --inputs work/registration_inputs

python registration/train.py --data work/registration_data --out work/reg_runs/adapt \
  --resume work/reg_runs/pilot/best.pt --epochs 10 --pairs 1344 --batch 12 \
  --lr 0.00012 --weak-ratio 0.4 --seed 250673

python registration/evaluate.py --data work/registration_data --inputs work/registration_inputs \
  --weights work/reg_runs/adapt/best.pt --output work/reg_runs/axis-test \
  --split test --pairs 256 --groove-angle

python registration/evaluate.py --data work/registration_data --inputs work/registration_inputs \
  --weights work/reg_runs/adapt/best.pt --output work/reg_runs/axis-all \
  --split all --pairs 0 --groove-angle --export-labels
```

测试输出已知变换的中心线误差、真实样本的候选状态、叠加图和逐模块 CSV。可加 `--cpu` 测量 CPU 配准。使用 `--export-labels` 导出单独的 LabelMe 预标目录，候选线标签为 `c_line_pred`。

安装 `timm==1.0.22` 后，可用 `--backbone hrnet_w18_small_s1` 选择首层步幅为 1 的 HRNet-W18-Small。训练初始化传入 ImageNet 权重，评估和跨日检查传入对应的配准权重。参见[骨干对照实验](../experiments/registration-hrnet-ab.md)。

## HRNet 五点配置

留出测试优先使用首层 `stride=1` 的 HRNet-W18-Small 和五点混搭。查询点为 `left_line` 中点、`hole1` 与 `hole2` 的孔心、`L_line1` 中点和 `R_line` 中点。留出测试端点 P95 为 4.32 原图 px，高置信通过 27/27。

安装 `timm==1.0.22`，将 `DATA` 指向冻结裁图目录，`TEMPLATE` 和 `ANNOTATION` 指向模板图与更新后的 LabelMe JSON，`REFERENCE` 指向留出参考线。将 `WEIGHTS` 指向此实验的 HRNet 配准权重 `runs/adapt/best.pt`，SHA-256 为 `9e4d5ac319faf3f4b8d279ba160a5f828ef88b1f23b447210c21f05ff44ebb7e`。

```bash
PYTHONPATH=registration python experiments/anchor_lr_experiment.py \
  --backbone hrnet_w18_small_s1 --anchor-labels L_line1 R_line \
  --data "$DATA" --template-image "$TEMPLATE" --annotation "$ANNOTATION" \
  --reference "$REFERENCE" --weights "$WEIGHTS" --output "$OUT" --pairs 0
```

查看输出 CSV 中 `case=five` 的结果。使用 CPU 时追加 `--cpu`。跨日复测参数和 16 种锚点组合见[完整实验报告](../experiments/registration-anchor-combinations-20261202.md)。

[下载五点 ONNX、查看接口和原图调用示例](../experiments/registration-hrnet-onnx.md)。

## 复核和独立验收

人工复核可以保留候选、修正端点或补画完整模块的中心线。复核采集保留原分组及逐模块前后端点，以便统计修正并训练轻量的纵向补偿。

```bash
python registration/collect_review.py --review work/model_review \
  --original-csv work/reg_runs/axis-all/real.csv \
  --crop-manifest work/registration_data/manifest.json --output work/reviewed_lines

python registration/fit_review_offset.py --dataset work/reviewed_lines/line_dataset.json \
  --output work/review_offset
```

独立验收目录的 `module_manifest.csv` 提供 `image,module_top_to_bottom,source_set,group_id,gmk_shape`。在隐藏模型输出的条件下手画 `c_line`，再用 `score_manual.py` 对预测 CSV 计算原图像素误差。拖动预标得到的复核线用于复核对照与补偿实验。

```bash
python registration/score_manual.py --gt-dir work/registration_gt \
  --predictions work/reg_runs/axis-all/real.csv --output work/reg_runs/independent-score
```

`optical_module_registration_baseline.py` 比较三锚点、两点和单锚点扰动。另有 `check_unlabeled.py` 运行跨批次的检测和配准，`audit_rails.py` 用两条绿色结构带交叉检查剖面分歧。
