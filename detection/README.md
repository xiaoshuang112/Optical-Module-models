# YOLO26n 光模块检测

`prepare.py` 将 LabelMe 中的水平矩形 `gmk` 转成 YOLO 检测标注，并输出 `data.yaml` 与 `audit.json`。孔洞、锚点和第四槽线是辅助标注。初始划分采用 2026-11-17 的 81 个图像标注对，按采集轮次留出验证和测试。新采集批次应在训练前单独核查划分。

以下命令从仓库根目录运行。请先把输入目录和权重路径指向本机文件。

```bash
python detection/prepare.py --source work/initial_labelme work/det_initial

python detection/train.py --data work/det_initial/data.yaml \
  --weights work/weights/yolo26n.pt --runs work/det_runs \
  --name gmk_yolo26n_960 --imgsz 960 --batch 8 --epochs 70

python detection/train.py --data work/det_initial/data.yaml \
  --weights work/det_runs/gmk_yolo26n_960/weights/best.pt --runs work/det_runs \
  --name gmk_yolo26n_1280_refine --imgsz 1280 --batch 8
```

复核版数据从完整的已审核 JPG/JSON 快照生成。上一版 `audit.json` 固定验证和测试的图像与标注，新增图像进入训练集。复核版的训练从 1280 权重开始。

```bash
python detection/prepare.py --source work/reviewed_labelme \
  --reviewed-from work/det_initial/audit.json work/det_reviewed

python detection/train.py --data work/det_reviewed/data.yaml \
  --weights work/det_runs/gmk_yolo26n_1280_refine/weights/best.pt \
  --runs work/det_runs --name gmk_yolo26n_1280_reviewed_v2 \
  --imgsz 1280 --batch 8 --epochs 50 --patience 12 --lr 0.00025

python detection/evaluate.py --dataset work/det_reviewed \
  --run work/det_runs/gmk_yolo26n_1280_reviewed_v2 --split val --imgsz 1280 --conf 0.25

python detection/evaluate.py --dataset work/det_reviewed \
  --run work/det_runs/gmk_yolo26n_1280_reviewed_v2 --split test --imgsz 1280 --conf 0.25
```

评估输出 mAP、精确率、召回率、贴边模块召回和逐图漏检、误检。验证组有多档置信度，测试使用指定置信度。默认固定正方形输入，亦可加 `--rect` 对照。离线运行时可以用 `--amp-check-dir` 指向 Ultralytics 的 AMP 检查权重所在目录，或用 `--no-amp` 禁用 AMP。

## 已完成实验

- [YOLO26n 1280 复核版 V6 训练结果和 ONNX](../experiments/yolo26n-1280-reviewed-v6.md)
- [YOLO26n 1280 复核版 V4 训练结果和 ONNX](../experiments/yolo26n-1280-reviewed-v4.md)
- [YOLO26n 1280 复核版 V3 训练结果和 ONNX](../experiments/yolo26n-1280-reviewed-v3.md)
