# E16_yolo26m_single_class_training 计划

## 目的

在更可信的数据基础上重新训练 YOLO26m，验证精度提升是否来自模型能力和干净划分，而不是随机切片泄漏。

## 数据

使用新构建的数据集：

`01_data/yolo_detection_v2_single_class`

规则：

- 单类别：`0: eucalyptus`
- `truncated`、`uncertain` 不作为 YOLO 类别；
- 使用 source/row-band region-blocked split；
- train 与 test 之间没有直接相邻网格对；
- val 作为 train-test 之间的空间缓冲。

数据规模：

| split | images | boxes |
|---|---:|---:|
| train | 90 | 5643 |
| val | 23 | 1509 |
| test | 42 | 2839 |

## 实验组

| 实验 | 模型 | 说明 |
|---|---|---|
| E16_A | `yolo26m.yaml` | 从结构训练，无预训练权重 |
| E16_B | `08_weights/pretrained/yolo/yolo26m.pt` | 需要补充水平框预训练权重 |

注意：`yolo26m-obb.pt` 只能用于 OBB 实验，不能直接用于水平框检测标签训练。

## 权重状态

已补充到 `08_weights/pretrained/`：

| 权重 | 路径 | 用途 |
|---|---|---|
| YOLO26n detect | `08_weights/pretrained/yolo/yolo26n.pt` | 轻量水平框检测 |
| YOLO26m detect | `08_weights/pretrained/yolo/yolo26m.pt` | E16_B 推荐使用 |
| YOLO26m OBB | `08_weights/pretrained/yolo_obb/yolo26m-obb.pt` | 后续 OBB 专用 |

权重清单：`08_weights/pretrained/weights_manifest.csv`

## 运行命令

从零训练：

```bash
sh 03_runs/crown_E16_yolo26m_single_class_training/command_E16_A_from_scratch.txt
```

预训练微调：

```bash
sh 03_runs/crown_E16_yolo26m_single_class_training/command_E16_B_pretrained.txt
```

E16_B 需要的 `08_weights/pretrained/yolo/yolo26m.pt` 已可用。

## 判定标准

先看 YOLO 检测层面：

- Precision
- Recall
- mAP50
- mAP50-95
- class-agnostic box Precision/Recall/F1
- 小框 Recall
- 高密度图像 Recall

再接入主线：

`YOLO26m boxes -> SAM2 -> E11/E12/E13 后处理`

最终判断是否超过当前 `E13_D`。

## 当前结果

- v2 单类别数据集已构建。
- 训练命令已准备。
- 普通水平框 `yolo26m.pt` 已补齐。
- `E16_B_yolo26m_single_class_512_pretrained` 已完成 100 epoch 训练。

## E16_B 训练结果

训练输出：

- run 目录：`03_runs/crown_E16_yolo26m_single_class_training/E16_B_yolo26m_single_class_512_pretrained/`
- 预测目录：`04_predictions/E16_yolo26m_single_class_training/E16_B_yolo26m_single_class_512_pretrained/`
- run 内 best 权重：`03_runs/crown_E16_yolo26m_single_class_training/E16_B_yolo26m_single_class_512_pretrained/weights/best.pt`
- 权重归档：`08_weights/checkpoints/E16_yolo26m_single_class_training/E16_B_yolo26m_single_class_512_pretrained_best.pt`

YOLO val 指标：

| Precision | Recall | mAP50 | mAP50-95 |
|---:|---:|---:|---:|
| 0.878573 | 0.863332 | 0.933876 | 0.600476 |

benchmark 框提示质量，按 class-agnostic 口径：

| Precision | Recall | F1 | TP | FP | FN |
|---:|---:|---:|---:|---:|---:|
| 0.823785 | 0.912421 | 0.865840 | 9116 | 1950 | 875 |

与 `E10_B_conf020_iou070` 对比：

| 方法 | Precision | Recall | F1 |
|---|---:|---:|---:|
| E10_B | 0.828848 | 0.838555 | 0.833673 |
| E16_B | 0.823785 | 0.912421 | 0.865840 |

变化：

- F1：+0.032167
- Recall：+0.073866
- Precision：-0.005064

## 结论

`E16_B` 是目前更值得进入主线验证的新 YOLO 检测器。它的 Precision 只轻微下降，但 Recall 和框级 F1 明显提升，说明单类别标签和区域阻断划分后的 YOLO26m 能找回更多树冠候选框。

需要注意：class-aware 分数不是本实验主分数，因为 v2 数据集已经把 `truncated` 从 YOLO 类别中移除。后续论文主线应使用 class-agnostic 框质量作为 SAM2 prompt 输入质量参考。

下一步应运行：

`E16_B YOLO boxes -> SAM2 -> E13 小树召回与误检过滤后处理`

最终判断标准仍然是实例分割 F1、Recall、Precision，以及 E3 小树漏分和 E5 误检是否优于当前 `E13_D`。
