# Optical Module Models

光模块检测和第四槽配准的训练与评估代码。YOLO26n 从整图检测光模块，双图配准对标准模板和目标模块裁图进行匹配，并把第四槽的两个端点映射回原图。

| 目录 | 内容 |
|---|---|
| [detection](detection/README.md) | LabelMe 转换、YOLO26n 训练、验证和测试 |
| [registration](registration/README.md) | 三锚点与两点几何基线、纹理预标、双图训练、配准测试和人工复核数据处理 |
| [tests](tests/) | 几何求解、标注读取和实验输出的单元测试 |
| [V6 训练报告和 ONNX](experiments/yolo26n-1280-reviewed-v6.md) | YOLO26n 1280 复核版 V6 的训练结果和导出模型 |
| [V4 训练报告和 ONNX](experiments/yolo26n-1280-reviewed-v4.md) | YOLO26n 1280 复核版 V4 的训练结果和导出模型 |

## 环境

使用 Linux 或 WSL，建议 Python 3.11。训练机的实验栈为 PyTorch 2.6、TorchVision 0.21、Ultralytics 8.4.216。先安装与驱动匹配的 PyTorch 和 TorchVision wheel，再安装项目依赖。下例对应实验机的 CUDA 12.4 wheel。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0 torchvision==0.21.0
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

CPU 环境可将 PyTorch 安装地址换成 `https://download.pytorch.org/whl/cpu`。检测脚本和配准裁图脚本提供 `--device cpu`，配准评估提供 `--cpu`。实际训练使用 CUDA。

原图、LabelMe 标注、模板图、模型权重、裁图和运行输出使用本地数据目录。示例使用仓库下的 `work/`。归档实验时保存提交号、数据清单、命令及权重校验值。验证和测试组按采集分组固定。
