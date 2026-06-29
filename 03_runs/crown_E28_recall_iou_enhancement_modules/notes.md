# E28 Recall/IoU Enhancement Modules

## 状态

prepared

## 目录扫描结论

- YOLO 检测模块：`10_scripts/detection/run_yolo_detection.py`，已有 `10_scripts/detection/yolo_nwd_loss.py`，数据配置在 `01_data/yolo_detection_v2_single_class/dataset.yaml`。
- SAM2 提示模块：`10_scripts/inference/run_sam2_with_boxes.py`，已有 `box_only`、中心点、负点和小树自适应提示策略。
- 后处理/过滤模块：`10_scripts/postprocess/filter_sam2_masks.py`、`10_scripts/postprocess/keep_low_conf_small_boxes.py`、E27 安全边界替换脚本在 `10_scripts/e27/`。
- 训练与数据加载：YOLO 训练在 `10_scripts/detection/run_yolo_detection.py`；对比实验训练脚本在 `scripts/`；benchmark 数据在 `01_data/benchmark_v1/`。

详细扫描文件：

- `project_scan_files.txt`
- `project_scan_configs.txt`
- `env.txt`

## 本次新增模块

1. YOLO 小目标增强：`10_scripts/enhancements/yolo_small_object.py`
   - CBAM 注意力模块；
   - WIoU 和 Shape-IoU；
   - P2 检测头 YAML 模板生成；
   - 兼容式权重加载函数。

2. YOLO 损失训练入口：
   - `10_scripts/detection/yolo_e28_loss_patch.py`
   - `10_scripts/detection/train_yolo_e28_small_object.py`

3. SAM2 混合提示：
   - `10_scripts/enhancements/sam2_hybrid_prompts.py`
   - `10_scripts/inference/run_sam2_hybrid_prompts.py`

4. 学习型误检过滤器：
   - `10_scripts/enhancements/learned_fp_filter.py`

5. 自适应 Soft-NMS：
   - `10_scripts/enhancements/adaptive_nms.py`

6. SAM2 LoRA 微调：
   - `10_scripts/training/train_sam2_lora_crown.py`

7. 单元测试：
   - `10_scripts/tests/test_adaptive_nms.py`
   - `10_scripts/tests/test_learned_fp_filter.py`

## 当前验证

- `py_compile` 通过。
- `test_adaptive_nms.py` 在 `dl-cuda13` 环境通过。
- `test_learned_fp_filter.py` 在 `dl-cuda13` 环境通过。
- 默认系统 Python 没有 PyTorch，学习型过滤器测试会自动跳过。

## 注意

- 本次只新增 E28 独立模块，没有覆盖 E13/E27 已有正式结果。
- P2 检测头模板需要根据本地 YOLO26/YOLO11 的实际 YAML 层编号人工复核后再长训。
- SAM2 LoRA 脚本保存 adapter，不改原始 SAM2 checkpoint。
