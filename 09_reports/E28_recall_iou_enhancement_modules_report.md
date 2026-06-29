# E28 Recall/IoU 低成本增强实验报告

日期：2026-06-25

## 1. 实验目的

在不立即训练 YOLO P2、WIoU/Shape-IoU 或 SAM2 LoRA 的前提下，先验证两个低成本方向：

1. 自适应 Soft-NMS 是否能提升 YOLO 框 Recall，并控制 FP；
2. SAM2 混合提示是否能提升小树和低置信目标的 mask 质量。

本实验严格使用 region-blocked 42 张测试集，与 E27 当前最佳结果保持同一测试口径。

## 2. 实验组

| 实验 | 说明 |
|---|---|
| E10_B_region_test | E10_B YOLO conf=0.20 + SAM2 box-only，42图基线 |
| E28_A_adaptive_soft_nms_yolo_boxes | 在 E10_B YOLO 框上应用自适应 Soft-NMS |
| E28_B_adaptive_soft_nms_sam2_hybrid | Soft-NMS 框 + 小树/低置信点提示 + 二轮质心精修 |
| E28_C_hybrid_plus_E11_filter | E28_B 后接 E11 综合误检过滤 |
| E28_D_box_center_iterative | 更保守提示：所有框保留 box，只加中心点和二轮质心精修 |
| E28_E_box_center_iterative_plus_E11 | E28_D 后接 E11 综合误检过滤 |

## 3. YOLO 框质量结果

| 方法 | Precision | Recall | F1 | pred | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| E10_B YOLO boxes | 0.823201 | 0.829870 | 0.826522 | 2862 | 506 | 483 |
| E28_A adaptive Soft-NMS | 0.823201 | 0.829870 | 0.826522 | 2862 | 506 | 483 |

Soft-NMS 日志显示：kept=10108，removed=0。也就是说，在当前参数下 Soft-NMS 没有改变最终框集合，因此框级 Precision、Recall 和 F1 完全不变。

## 4. 实例分割结果

| 方法 | IoU | Dice | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| E27_D 当前最佳 | 0.800359 | 0.887203 | 0.887953 | 0.854174 | 0.870736 |
| E10_B_region_test | 0.800655 | 0.887424 | 0.850562 | 0.825995 | 0.838099 |
| E28_B 点提示混合 | 0.760524 | 0.860634 | 0.725326 | 0.489257 | 0.584350 |
| E28_C 点提示混合 + E11 | 0.765564 | 0.864198 | 0.888962 | 0.473758 | 0.618107 |
| E28_D box+中心点+二轮质心 | 0.787435 | 0.879059 | 0.848749 | 0.824234 | 0.836312 |
| E28_E E28_D + E11 | 0.787471 | 0.879082 | 0.904836 | 0.823882 | 0.862463 |

## 5. 主要结论

1. 自适应 Soft-NMS 在当前 E10_B 框集合上没有实际改变输出，因此不能提升 Recall。
2. “小树/低置信框只用点提示”过于激进，SAM2 缺少 box 约束后会产生过小或偏移 mask，Recall 大幅下降。
3. “box + 中心点 + 二轮质心精修”相对安全，但 IoU、Dice 和 F1 均低于原始 E10_B 和当前最佳 E27_D。
4. E11 过滤能提高 Precision，但无法弥补提示策略造成的 Recall 损失。
5. 因为低成本两步没有收益，本轮不建议继续启动更重的 YOLO P2/Shape-IoU/WIoU 长训或 SAM2 LoRA。

## 6. 下一步建议

当前最稳主方法仍保留 E27_D。后续如果继续提高 Recall，更建议从 YOLO 训练数据与检测模型本身入手，而不是继续调整 SAM2 点提示：

1. 检查小树 GT 分布，针对小树做训练采样增强；
2. 训练专门的小树召回 YOLO，但必须用独立 region-blocked test 验证；
3. 如果要继续 SAM2 提示，避免点-only，最多采用 box-only 或 box+弱中心点作为候选，不直接替换主结果。

## 7. 输出文件

- `05_metrics/E28_recall_iou_enhancement_modules/E28_yolo_box_quality_summary.csv`
- `05_metrics/E28_recall_iou_enhancement_modules/E28_low_cost_summary.csv`
- `04_predictions/E28_recall_iou_enhancement_modules/E28_A_adaptive_soft_nms_yolo/`
- `04_predictions/E28_recall_iou_enhancement_modules/E28_B_adaptive_soft_nms_sam2_hybrid/`
- `04_predictions/E28_recall_iou_enhancement_modules/E28_C_hybrid_plus_E11_filter/`
- `04_predictions/E28_recall_iou_enhancement_modules/E28_D_box_center_iterative/`
- `04_predictions/E28_recall_iou_enhancement_modules/E28_E_box_center_iterative_plus_E11/`
