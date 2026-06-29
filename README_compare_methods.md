# README: Compare Methods for Tree Crown Instance Segmentation

本文件记录中文期刊对比实验的完整流程。实验主题为：基于 UAV RGB 影像的高密度桉树林单木树冠实例分割。

## 1. 对比实验目的

本对比实验用于回答：本文方法相对于常见语义分割、实例分割和通用分割基线是否有优势。

统一比较的方法包括：

1. U-Net
2. DeepLabV3+
3. Mask R-CNN
4. YOLO-seg
5. SAM2 box
6. ZS-TreeSeg
7. Ours

所有方法都使用同一测试集、同一 GT polygon、同一 IoU=0.5 匹配规则评测。预测结果统一整理为 COCO prediction json 或单图实例 mask。

## 2. 当前目录结构

项目根目录：

```text
/home/yongjian/treedeeplearning/jiajiang/experiment/experiments_crown
```

对比实验新增目录：

```text
configs/
datasets/
models/
predictions/
results/
scripts/
```

主要用途：

```text
configs/       对比实验配置文件
datasets/      转换后的 U-Net、Mask R-CNN、YOLO-seg 数据
models/        对比方法训练得到的模型
predictions/   各方法在 benchmark 测试集上的预测结果
results/       表格、日志、图表和案例图
scripts/       对比实验脚本
```

说明：原始实验 0-6 的目录和结果不需要移动，也不应覆盖。

## 3. 数据来源路径

配置文件：

```text
configs/compare_methods.yaml
```

当前关键路径：

```text
训练图像:
01_data/yolo_detection_v2_single_class/images/train

验证图像:
01_data/yolo_detection_v2_single_class/images/val

测试图像:
01_data/benchmark_v1/images

测试 GT polygon:
01_data/benchmark_v1/gt_polygons

YOLO 检测框:
04_predictions/E10_B_conf020_iou070_yolo/bboxes

SAM2 box 基线来源:
04_predictions/E10_B_conf020_iou070

本文 Ours 来源:
04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12
```

数据转换后的路径：

```text
datasets/compare_unet
datasets/compare_mask_rcnn
datasets/compare_yolo_seg
```

说明：DeepLabV3+ 使用 `datasets/compare_unet` 中同一套二值语义 mask 训练；ZS-TreeSeg 是外部方法接口，若缺少代码或权重，则先记录缺失状态并输出空 prediction json，占位不代表真实有效结果。

## 4. 每个对比方法说明

### U-Net

U-Net 是语义分割基线。它输出树冠二值 mask，不天然区分单棵树实例，因此推理后使用连通域把语义 mask 转为实例 mask。

特点：

- 优点：结构简单，训练和推理成本低。
- 局限：高密度树冠粘连时容易把多个树冠连成一块，实例数量明显不足。

### DeepLabV3+

DeepLabV3+ 是语义分割强基线。它和 U-Net 一样先输出整片树冠区域的二值语义 mask，再通过连通域或分水岭把语义 mask 转换成单木实例 mask。

特点：

- 优点：编码器更强，语义分割能力通常强于轻量 U-Net。
- 局限：它本身不是实例分割模型，在高密度粘连冠层中仍需要后处理拆分实例。

### Mask R-CNN

Mask R-CNN 是经典实例分割基线。本实验使用 torchvision 的 `maskrcnn_resnet50_fpn`，类别只有 1 类：tree crown。

特点：

- 优点：能直接输出实例 mask。
- 局限：在小样本、高密度冠层上有过拟合风险。

### YOLO-seg

YOLO-seg 是端到端检测分割基线。本实验使用 Ultralytics YOLO segmentation，优先使用 `yolo11n-seg.pt`。

特点：

- 优点：召回较高，速度快。
- 局限：容易多检，Precision 低于本文方法。

### SAM2 box

SAM2 box 是“YOLO 原始检测框 + SAM2 box prompt”的基线。

本基线要求：

- 每个 YOLO 框生成一个 SAM2 mask。
- 不扩框。
- 不使用粘连分离。
- 不使用 E11/E12/E13 后处理。

当前直接复用了已有结果：

```text
04_predictions/E10_B_conf020_iou070
```

### ZS-TreeSeg

ZS-TreeSeg 是树冠方向的专用方法基线。由于它依赖外部官方代码、配置文件和权重，本工程先提供接口脚本和统一结果转换脚本。

要求：

- 如果已有 ZS-TreeSeg 输出，可用转换脚本整理为统一 `predictions.json`。
- 如果缺少代码、权重或环境，脚本会写入 `results/logs/zstreeseg_status.txt`，并生成空预测 JSON，避免影响其他方法评测。
- 空预测 JSON 只表示接口占位，不代表 ZS-TreeSeg 的真实精度。

### Ours

Ours 是本文当前最佳 Full 方法，即：

```text
YOLO 检测框 + SAM2 框内分割 + 小树召回增强 + 综合误检过滤
```

来源：

```text
04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12
```

## 5. 每个脚本作用

```text
scripts/check_compare_project_paths.py
```

扫描项目路径，查找图像、GT、YOLO 框、SAM2 结果、Ours 结果和 train/val/test 划分。

```text
scripts/prepare_compare_datasets.py
```

把现有 polygon 标注转换为 U-Net、Mask R-CNN、YOLO-seg 所需的数据格式。

```text
scripts/train_compare_unet.py
scripts/infer_compare_unet.py
```

训练 U-Net，并对 benchmark 测试集推理，输出 COCO prediction json 和实例 mask。

```text
scripts/train_compare_deeplabv3plus.py
scripts/infer_compare_deeplabv3plus.py
```

训练 DeepLabV3+ 语义分割强基线，并将二值语义 mask 实例化后输出统一 COCO prediction json。

```text
scripts/train_compare_mask_rcnn.py
scripts/infer_compare_mask_rcnn.py
```

训练 torchvision Mask R-CNN，并对 benchmark 测试集推理。

```text
scripts/train_compare_yolo_seg.py
scripts/infer_compare_yolo_seg.py
```

训练 Ultralytics YOLO-seg，并对 benchmark 测试集推理。

```text
scripts/infer_compare_sam2_box.py
```

整理 SAM2 box 基线。优先复用已有 SAM2 box 结果，不重复推理。

```text
scripts/infer_compare_zstreeseg.py
scripts/convert_zstreeseg_outputs.py
```

运行或登记 ZS-TreeSeg 外部结果，并把常见输出格式转换为统一 prediction json。

```text
scripts/collect_compare_ours_predictions.py
```

整理本文最佳 Full 方法结果到 `predictions/compare_ours`，并转换为 COCO prediction json。

```text
scripts/evaluate_compare_methods.py
```

统一评测 U-Net、DeepLabV3+、Mask R-CNN、YOLO-seg、SAM2 box、ZS-TreeSeg、Ours。

```text
scripts/plot_compare_results.py
```

根据 `compare_summary.csv` 绘制对比实验指标图。

```text
scripts/make_compare_case_figures.py
```

生成论文用典型案例图，包括 Original、GT 和各方法预测结果。

## 6. 完整运行顺序

建议在 `crown-cuda` 环境中运行：

```bash
conda activate crown-cuda
cd /home/yongjian/treedeeplearning/jiajiang/experiment/experiments_crown
```

### 6.1 扫描路径

```bash
python scripts/check_compare_project_paths.py --root /home/yongjian/treedeeplearning/jiajiang/experiment/experiments_crown
```

输出：

```text
results/logs/path_check_report.txt
```

### 6.2 准备对比数据

```bash
python scripts/prepare_compare_datasets.py --config configs/compare_methods.yaml
```

输出：

```text
datasets/compare_unet
datasets/compare_mask_rcnn
datasets/compare_yolo_seg
results/tables/dataset_compare_stats.csv
```

### 6.3 U-Net

```bash
python scripts/train_compare_unet.py --config configs/compare_methods.yaml --epochs 100 --batch_size 4
python scripts/infer_compare_unet.py --config configs/compare_methods.yaml --checkpoint models/unet/best_unet.pth
```

### 6.4 DeepLabV3+

```bash
python scripts/train_compare_deeplabv3plus.py --config configs/compare_methods.yaml --epochs 100 --batch_size 4 --encoder resnet34
python scripts/infer_compare_deeplabv3plus.py --config configs/compare_methods.yaml --checkpoint models/deeplabv3plus/best_deeplabv3plus.pth --threshold 0.5
```

显存不足时可改为：

```bash
python scripts/train_compare_deeplabv3plus.py --config configs/compare_methods.yaml --epochs 100 --batch_size 2 --encoder mobilenet_v2
```

### 6.5 Mask R-CNN

```bash
python scripts/train_compare_mask_rcnn.py --config configs/compare_methods.yaml --epochs 80 --batch_size 2
python scripts/infer_compare_mask_rcnn.py --config configs/compare_methods.yaml --checkpoint models/mask_rcnn/best_mask_rcnn.pth --score_thr 0.3
```

显存不足时可改为：

```bash
python scripts/train_compare_mask_rcnn.py --config configs/compare_methods.yaml --epochs 80 --batch_size 1
```

### 6.6 YOLO-seg

```bash
python scripts/train_compare_yolo_seg.py --config configs/compare_methods.yaml --model yolo11n-seg.pt --epochs 100 --imgsz 512
python scripts/infer_compare_yolo_seg.py --config configs/compare_methods.yaml --weights models/yolo_seg/best.pt --conf 0.25
```

如果 `yolo11n-seg.pt` 无法下载或不可用，脚本会尝试回退到 `yolov8n-seg.pt`。

### 6.7 SAM2 box

通常直接复用已有结果：

```bash
python scripts/infer_compare_sam2_box.py --config configs/compare_methods.yaml --sam2_cfg path/to/sam2_config.yaml --sam2_ckpt path/to/sam2_checkpoint.pt
```

如果要强制重新跑 SAM2：

```bash
python scripts/infer_compare_sam2_box.py \
  --config configs/compare_methods.yaml \
  --sam2_cfg path/to/sam2_config.yaml \
  --sam2_ckpt path/to/sam2_checkpoint.pt \
  --force-infer
```

### 6.8 ZS-TreeSeg

```bash
python scripts/infer_compare_zstreeseg.py --config configs/compare_methods.yaml --zstreeseg_code_dir path/to/ZS-TreeSeg --checkpoint path/to/checkpoint.pth --config_file path/to/config.yaml
python scripts/convert_zstreeseg_outputs.py --config configs/compare_methods.yaml --input predictions/compare_zstreeseg --output predictions/compare_zstreeseg/predictions.json
```

如果缺少 ZS-TreeSeg 官方代码、配置或权重，脚本会写：

```text
results/logs/zstreeseg_status.txt
```

并生成空的：

```text
predictions/compare_zstreeseg/predictions.json
```

### 6.9 Ours

```bash
python scripts/collect_compare_ours_predictions.py --config configs/compare_methods.yaml
```

### 6.10 统一评测

```bash
python scripts/evaluate_compare_methods.py --config configs/compare_methods.yaml
```

### 6.11 绘制指标图

```bash
python scripts/plot_compare_results.py --summary results/tables/compare_summary.csv
```

### 6.12 生成典型案例图

```bash
python scripts/make_compare_case_figures.py --config configs/compare_methods.yaml --metrics results/tables/compare_per_image.csv
```

## 7. 输出文件说明

### 7.1 预测结果

```text
predictions/compare_unet/predictions.json
predictions/compare_deeplabv3plus/predictions.json
predictions/compare_mask_rcnn/predictions.json
predictions/compare_yolo_seg/predictions.json
predictions/compare_sam2_box/predictions.json
predictions/compare_zstreeseg/predictions.json
predictions/compare_ours/predictions.json
```

每个方法目录通常包含：

```text
instance_masks/
binary_masks/
polygons/
overlays/
predictions.json
```

### 7.2 训练模型

```text
models/unet/best_unet.pth
models/deeplabv3plus/best_deeplabv3plus.pth
models/mask_rcnn/best_mask_rcnn.pth
models/yolo_seg/best.pt
```

### 7.3 评测表格

```text
results/tables/compare_per_image.csv
results/tables/compare_summary.csv
results/tables/compare_summary.xlsx
results/tables/compare_error_counts.csv
```

### 7.4 日志

```text
results/logs/path_check_report.txt
results/logs/unet_train_log.txt
results/logs/deeplabv3plus_train_log.txt
results/logs/mask_rcnn_train_log.txt
results/logs/zstreeseg_status.txt
results/logs/zstreeseg_convert_log.txt
results/logs/ours_source.txt
results/logs/evaluate_compare_log.txt
```

### 7.5 图表

```text
results/figures/compare_metrics_bar.png
results/figures/compare_metrics_bar.pdf
results/figures/compare_f1_iou_dice.png
results/figures/compare_f1_iou_dice.pdf
results/figures/compare_precision_recall.png
results/figures/compare_precision_recall.pdf
results/figures/compare_method_rank.png
results/figures/compare_method_rank.pdf
```

### 7.6 论文案例图

```text
results/previews/compare_cases/
```

已生成 6 类案例：

```text
normal_sample
dense_adhesion_sample
many_small_trees_sample
boundary_truncation_sample
ours_clearly_better_sample
ours_failure_sample
```

每类均输出 `.png` 和 `.pdf`。

## 8. 当前评测结果

评测规则：

- GT：`01_data/benchmark_v1/gt_polygons`
- 测试图像：155 张
- GT 实例数：9991
- IoU 阈值：0.5
- 匹配方式：预测实例与 GT 实例按 IoU 最大一对一匹配

当前结果：

| Method | Precision | Recall | F1 | IoU | Dice |
|---|---:|---:|---:|---:|---:|
| U-Net | 0.4754 | 0.1006 | 0.1660 | 0.7649 | 0.8617 |
| DeepLabV3+ | 0.5036 | 0.1246 | 0.1998 | 0.7642 | 0.8613 |
| Mask R-CNN | 0.8274 | 0.9180 | 0.8703 | 0.8173 | 0.8974 |
| YOLO-seg | 0.8339 | 0.9208 | 0.8752 | 0.7929 | 0.8822 |
| SAM2 box | 0.8271 | 0.8368 | 0.8319 | 0.8001 | 0.8869 |
| ZS-TreeSeg | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Ours | 0.9052 | 0.8560 | 0.8799 | 0.7984 | 0.8858 |

简要结论：

- Ours 的 Precision 最高，说明误检最少。
- Ours 的 F1 最高，说明综合表现最好。
- YOLO-seg 的 Recall 最高，说明找回更多实例，但误检更多。
- DeepLabV3+ 比 U-Net 略好，但二者作为语义分割方法，在高密度树冠中实例拆分能力仍较弱。
- ZS-TreeSeg 当前缺少官方代码、配置和权重，因此表中为接口占位空结果，不代表该方法真实性能。

## 9. 常见报错解决办法

### 9.1 `ModuleNotFoundError: No module named 'openpyxl'`

原因：写 `compare_summary.xlsx` 需要 `openpyxl`。

解决：

```bash
/home/yongjian/anaconda3/envs/crown-cuda/bin/python -m pip install openpyxl
```

### 9.2 CUDA 显存不足

DeepLabV3+ 可降低 batch size 或换轻量 encoder：

```bash
python scripts/train_compare_deeplabv3plus.py --config configs/compare_methods.yaml --epochs 100 --batch_size 2 --encoder mobilenet_v2
```

Mask R-CNN 可降低 batch size：

```bash
python scripts/train_compare_mask_rcnn.py --config configs/compare_methods.yaml --epochs 80 --batch_size 1
```

YOLO-seg 可手动指定较小 batch：

```bash
python scripts/train_compare_yolo_seg.py --config configs/compare_methods.yaml --model yolo11n-seg.pt --epochs 100 --imgsz 512 --batch 8
```

### 9.3 找不到 YOLO-seg 模型权重

优先使用：

```text
yolo11n-seg.pt
```

如果不可用，可改为：

```text
yolov8n-seg.pt
```

命令：

```bash
python scripts/train_compare_yolo_seg.py --config configs/compare_methods.yaml --model yolov8n-seg.pt --epochs 100 --imgsz 512
```

### 9.4 DeepLabV3+ 缺少 `segmentation_models_pytorch`

解决：

```bash
/home/yongjian/anaconda3/envs/crown-cuda/bin/python -m pip install segmentation-models-pytorch
```

### 9.5 SAM2 box 缺少 `sam2_cfg` 或 `sam2_ckpt`

如果已有 `sam2_box_source`，脚本会直接复用，不需要真实 SAM2 路径。

如果加了 `--force-infer`，则必须提供真实 SAM2 配置和权重：

```bash
python scripts/infer_compare_sam2_box.py \
  --config configs/compare_methods.yaml \
  --sam2_cfg path/to/sam2_config.yaml \
  --sam2_ckpt path/to/sam2_checkpoint.pt \
  --force-infer
```

### 9.6 ZS-TreeSeg 缺少代码、配置或权重

这不会影响其他方法评测。脚本会写：

```text
results/logs/zstreeseg_status.txt
predictions/compare_zstreeseg/predictions.json
```

注意：这种情况下的 `predictions.json` 是空结果占位，不代表 ZS-TreeSeg 的真实精度。

### 9.7 输出已存在，不允许覆盖

多数脚本默认不覆盖已有正式输出。如果确认要重跑，可加：

```bash
--overwrite
```

注意：重跑前请确认是否需要保留旧结果。重要结果不要直接删除；如需清理，建议移动到回收站目录。

## 10. 论文表格和图片位置

论文对比表：

```text
results/tables/compare_summary.csv
results/tables/compare_summary.xlsx
```

逐图分析表：

```text
results/tables/compare_per_image.csv
```

错误计数表：

```text
results/tables/compare_error_counts.csv
```

论文指标图：

```text
results/figures/compare_metrics_bar.png
results/figures/compare_metrics_bar.pdf
results/figures/compare_f1_iou_dice.png
results/figures/compare_precision_recall.png
results/figures/compare_method_rank.png
```

论文案例图：

```text
results/previews/compare_cases/
```

## 11. 不修改已有实验 0-6 结果的说明

本对比实验只在以下新增目录中写入结果：

```text
configs/
datasets/
models/
predictions/
results/
scripts/
```

它不会移动、删除或覆盖已有实验 0-6 的原始结果。已有结果仅作为只读来源使用，例如：

```text
04_predictions/E10_B_conf020_iou070
04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12
```

如果后续确实需要删除或替换文件，请先移动到回收站目录，并在处理重要文件夹前进行人工确认。
