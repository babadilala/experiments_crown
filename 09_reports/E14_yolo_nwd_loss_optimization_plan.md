# E14_yolo_nwd_loss_optimization 计划

## 目的

在当前最终方法 `E13_D = E10 + E12 + E11` 的基础上，进一步优化上游 YOLO 检测框质量。重点测试 NWD 对密集小树框定位是否有帮助。

## 方法

将 YOLO bbox regression loss 从原始 CIoU 替换为混合损失：

`Loss_box = 0.5 * Loss_CIoU + 0.5 * Loss_NWD`

其中：

`NWD = exp(-sqrt(W2^2(A, B)) / C)`

## 预期观察指标

1. YOLO 检测层面：
   - mAP50
   - mAP50-95
   - class-agnostic Precision / Recall / F1
   - box_too_small / box_shifted / box_too_large

2. 最终 YOLO+SAM2 链路：
   - F1 / Recall / Precision
   - E3_missed_small_tree
   - E5_false_positive
   - 是否超过 E13_D

## 风险

NWD 可能提升小框定位，但也可能改变训练稳定性。建议先做 smoke test，再进行完整 100 epoch 训练。

## 当前验证状态

- 已新增 `10_scripts/detection/yolo_nwd_loss.py`，实现 NWD loss 与 Ultralytics `BboxLoss` 本地 monkey patch，不修改 site-packages。
- 已更新 `10_scripts/detection/run_yolo_detection.py`，支持 `--bbox-loss ciou_nwd`、`--nwd-constant`、`--ciou-weight`、`--nwd-weight`。
- NWD 函数单元测试通过。
- Ultralytics patch 测试通过，`BboxLoss` 已替换为 `BboxLossWithNWD`。
- CPU smoke test 已进入 YOLO 训练器、数据扫描、模型构建和训练循环，说明补丁能被训练流程加载。
- 用户侧 GPU 运行确认 CUDA 可用，E14 能在 RTX 3080 上进入第 1 个 epoch。
- 第一次 GPU 运行在保存 checkpoint 时失败，原因是 `BboxLossWithNWD` 原先定义在 patch 函数内部，PyTorch 不能 pickle 局部类。
- 已修复：`BboxLossWithNWD` 已移动到模块顶层，`pickle.dumps(BboxLossWithNWD(16))` 验证通过。
- 已修复：CIoU/NWD/weight 张量统一 reshape 为 `[N, 1]`，避免广播导致 `box_loss` 异常偏大。
- 当前状态：完整 E14_A 训练已完成，`best.pt` 已保存，benchmark_v1 预测框已生成。

## E14_A 检测层结果

与 E04 YOLO baseline 的 Ultralytics test 指标对比：

| 方法 | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| E04 baseline CIoU | 0.742556 | 0.704341 | 0.755526 | 0.476898 |
| E14 CIoU+NWD | 0.680898 | 0.755572 | 0.756497 | 0.478964 |

变化：

- mAP50：+0.000971
- mAP50-95：+0.002066
- Recall：+0.051231
- Precision：-0.061658

与 E10_B `conf=0.20, iou=0.70` 的 class-agnostic 框质量对比：

| 方法 | Precision | Recall | F1 | TP | FP | FN | pred_count |
|---|---:|---:|---:|---:|---:|---:|---:|
| E10_B baseline conf=0.20 | 0.828848 | 0.838555 | 0.833673 | 8378 | 1730 | 1613 | 10108 |
| E14 CIoU+NWD conf=0.20 | 0.763334 | 0.878090 | 0.816701 | 8773 | 2720 | 1218 | 11493 |

解释：

- NWD-YOLO 确实多找回了目标，TP 增加 395，FN 减少 395；
- 但同时多产生 990 个 FP；
- 因此检测框层面的 F1 从 0.833673 降到 0.816701；
- 这说明 NWD 更适合作为召回增强候选，而不是直接替代当前最终 YOLO 设置。

## 判定规则

E14 只有在两层指标同时有收益时，才建议进入论文最终方法：

1. YOLO 检测层面至少提升 mAP50-95、Recall，或降低框偏移/框过小问题；
2. 接入 E13 最终流程后，最终实例分割 F1、Recall 或小树漏分 E3 至少有一项明确改善，且 E5_false_positive 不能明显恶化。

如果 NWD 只提高 YOLO 检测 mAP，但进入 SAM2 后最终 F1 不升，则建议作为补充实验报告，不进入主方法。

当前 E14_A 只完成了检测层验证。是否进入论文最终方法，需要继续完成 E14_B：

`NWD-YOLO 预测框 -> SAM2 -> E12 小树召回/阈值策略 -> E11 误检过滤 -> 最终实例分割评估`

## 正式运行命令

```bash
sh 03_runs/crown_E14_yolo_nwd_loss_optimization/command_full.txt
```

为避免覆盖第一次失败留下的中间记录，推荐改用：

```bash
sh 03_runs/crown_E14_yolo_nwd_loss_optimization/command_retry_picklefix.txt
```

该命令会输出到独立目录：

- `03_runs/crown_E14_yolo_nwd_loss_optimization/train_ciou_nwd_picklefix/`
- `04_predictions/E14_A_yolo_ciou_nwd_train_yolo_picklefix/`

不要删除原始数据；失败的旧 run 可以保留作为排错记录。

训练完成后已生成：

- `04_predictions/E14_A_yolo_ciou_nwd_train_yolo/runtime_summary.csv`
- `03_runs/crown_E14_yolo_nwd_loss_optimization/train_ciou_nwd/weights/best.pt`
- `05_metrics/E14_yolo_nwd_loss_optimization/E14_summary.csv`
- `05_metrics/E14_yolo_nwd_loss_optimization/E14_detection_metric_comparison.csv`
- `05_metrics/E14_yolo_nwd_loss_optimization/E14_yolo_box_quality_comparison.csv`
