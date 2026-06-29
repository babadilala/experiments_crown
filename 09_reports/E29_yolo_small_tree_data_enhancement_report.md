# E29：YOLO小树样本重采样与增强训练实验

## 实验目的

E28 已经说明继续硬调 SAM2 点提示收益不稳定，尤其小树点提示会严重压低 Recall。因此 E29 回到 YOLO 训练数据侧：对小树样本进行重采样和增强，训练一个更擅长发现小树冠的检测器，再接入现有论文主线：

`UAV RGB -> YOLO预测框 -> SAM2框内分割 -> E11误检过滤 -> E23边界精修 -> 实例mask`

## 数据与训练

- 原始检测数据：`01_data/yolo_detection_v2_single_class`
- 新数据：`01_data/yolo_detection_v3_small_tree_aug`
- 小树候选定义：bbox area <= `2860.0` pixels
- 训练集图像：`90 -> 343`
- 验证集：`23`，不变
- 测试集：`42`，不变
- 训练框数量：`5643 -> 21897`
- 初始权重：`E16_B_yolo26m_single_class_512_pretrained_best.pt`
- 新权重归档：`08_weights/checkpoints/E29_yolo_small_tree_data_enhancement/E29_B_yolo26m_small_tree_aug_best.pt`

YOLO测试结果：

| model | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| E29_B YOLO26m small-tree aug | 0.874 | 0.878 | 0.933 | 0.600 |

## 检测框质量

| setting | box Precision | box Recall | box F1 | matched box IoU | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| conf=0.20 | 0.818848 | 0.905953 | 0.860201 | 0.824499 | 569 | 267 |
| conf=0.25 | 0.838474 | 0.890454 | 0.863683 | 0.825141 | 487 | 311 |

解释：`conf=0.20` 更适合找回小树，Recall 更高；`conf=0.25` 更稳，误检更少，但会漏掉一部分小树。

## 完整实例分割结果

| method | Precision | Recall | F1 | IoU | Dice | Boundary-F1 |
|---|---:|---:|---:|---:|---:|---:|
| E27_D 当前最佳 | 0.887953 | 0.854174 | 0.870736 | 0.800359 | 0.887203 | 0.766263 |
| E29_C conf0.20 + SAM2 | 0.815705 | 0.896442 | 0.854170 | 0.793160 | 0.882637 |  |
| E29_D conf0.20 + SAM2 + E11 | 0.849664 | 0.891863 | 0.870253 | 0.793782 | 0.883053 | 0.758272 |
| E29_E conf0.20 + SAM2 + E11 + E23 | 0.850000 | 0.892216 | 0.870596 | 0.795134 | 0.883870 | 0.755980 |
| E29_G conf0.25 + SAM2 | 0.834835 | 0.881296 | 0.857437 | 0.793866 | 0.883129 |  |
| E29_H conf0.25 + SAM2 + E11 | 0.862141 | 0.876717 | 0.869368 | 0.794520 | 0.883567 |  |
| E29_I conf0.25 + SAM2 + E11 + E23 | 0.862487 | 0.877069 | 0.869717 | 0.795886 | 0.884394 | 0.756176 |

## 主要发现

1. 小树增强训练有效提高了检测召回。
   E29 conf=0.20 的 box Recall 达到 `0.905953`，完整分割 Recall 达到 `0.892216`，明显高于 E27_D 的 `0.854174`。

2. 高召回检测器会带来更多假阳性。
   E29_E 的 TP=2533、FP=447、FN=306；E27_D 的 TP=2425、FP=306、FN=414。E29 找回了更多真实树冠，但也多带来 141 个 FP。

3. 现有 E11 规则过滤不足以完全消化 E29 的新增 FP。
   E11 可以把 conf=0.20 的 F1 从 `0.854170` 提到 `0.870253`，但仍略低于 E27_D。

4. E23 边界精修对 E29 只有小幅提升。
   E29_D -> E29_E：F1 从 `0.870253` 到 `0.870596`，IoU 从 `0.793782` 到 `0.795134`。

## 结论

E29 证明“回到 YOLO 训练数据侧、增强小树样本”是正确方向：它显著提升了 Recall，说明小树漏检确实可以从检测器训练数据层面缓解。

但当前最佳可靠主方法仍应保留 `E27_D`。原因是 E29_E 的 F1=`0.870596`，仍略低于 E27_D 的 F1=`0.870736`；同时 E29_E 的 IoU、Dice、Boundary-F1 也低于 E27_D。

## 下一步建议

不要继续在 SAM2 点提示上硬调。下一步更值得做的是：

1. 针对 E29 高召回框训练学习型 FP 过滤器；
2. 对 E29 检测器做置信度校准或 per-density threshold；
3. 在小树增强训练基础上加入更可信的困难负样本，而不是只增强正样本；
4. 若继续训练 YOLO，可再测试 WIoU/Shape-IoU，但必须以完整 YOLO+SAM2 指标为最终判断。

## 输出文件

- 数据集：`01_data/yolo_detection_v3_small_tree_aug/`
- 训练权重：`08_weights/checkpoints/E29_yolo_small_tree_data_enhancement/E29_B_yolo26m_small_tree_aug_best.pt`
- 预测结果：`04_predictions/E29_yolo_small_tree_data_enhancement/`
- 指标汇总：`05_metrics/E29_yolo_small_tree_data_enhancement/E29_final_pipeline_summary.csv`
- 检测框质量：`05_metrics/E29_yolo_small_tree_data_enhancement/E29_yolo_box_quality_summary.csv`
- 论文表备用：`05_metrics/final_tables/table_E29_yolo_small_tree_data_enhancement.csv`
