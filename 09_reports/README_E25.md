# E25：基于 IoU 感知的多候选树冠掩膜选择模块

## 1. 实验目的

对每个 E10+E12 YOLO 框生成多种轻微扰动 SAM2 候选，并由仅使用 train 标签训练的 IoU 回归器选择边界质量最高的候选。

## 2. 数据与 split

使用 `yolo_detection_v2_single_class` 的 region-blocked split：train=90、val=23、test=42。训练仅使用 train，模型选择仅使用 val，test 只用于最终评价。

## 3. 候选类型

raw_box、0.97微缩、1.03/1.05微扩、中心正点、弱负点、raw+E23轻量精修。当前SAM2路径保留 predicted IoU；稳定的全分辨率logits接口不可用，因此跳过mask阈值候选。

## 4. 特征

检测框、mask形貌、SAM2分数、RGB/ExG/VARI、边界梯度、局部框密度和候选类型one-hot；GT字段不进入特征。

## 5. Selector

训练 RandomForestRegressor 与 HistGradientBoostingRegressor；val选择模型为 `hgb`。
Val MAE=0.135969，selected IoU=0.699805；Test MAE=0.116295，selected IoU=0.723673。

## 6. 最终对比

| method | Precision | Recall | F1 | IoU | Dice | Boundary_F1 | TP | FP | FN | E1_truncation | E5_false_positive |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E13_D_baseline | 0.887587 | 0.853822 | 0.870377 | 0.799984 | 0.886985 | 0.765688 | 2424 | 307 | 415 | 993 | 218 |
| E23_baseline_optional | 0.887587 | 0.853822 | 0.870377 | 0.801283 | 0.887769 | 0.763059 | 2424 | 307 | 415 | 981 | 218 |
| E25_A_candidate_selection_only | 0.805048 | 0.853822 | 0.828718 | 0.801011 | 0.887574 | 0.763637 | 2424 | 587 | 415 | 910 | 489 |
| E25_B_candidate_selection_plus_E11 | 0.886488 | 0.852765 | 0.869300 | 0.801123 | 0.887654 | 0.763640 | 2421 | 310 | 418 | 910 | 217 |
| E25_C_candidate_selection_plus_E11_plus_E23 | 0.886122 | 0.852413 | 0.868941 | 0.801997 | 0.888197 | 0.761796 | 2420 | 311 | 419 | 903 | 217 |
| E25_D_oracle_upper_bound_analysis_only | 0.806762 | 0.857344 | 0.831284 | 0.812089 | 0.894506 | 0.788612 | 2434 | 583 | 405 | 855 | 494 |

## 7. 候选选择分析

Test raw候选平均IoU=0.723942，selector=0.723673，oracle=0.735551。
selector平均增益=-0.000269，oracle平均增益=+0.011609，selector regret=0.011878。

## 8. 小树与高密度子集

| subset | count | mean_raw_iou | mean_selected_iou | mean_oracle_iou | mean_gain | improved_ratio |
|---|---|---|---|---|---|---|
| small_tree | 1967 | 0.696922 | 0.696293 | 0.708929 | -0.000629 | 0.420437 |
| large_tree | 1186 | 0.768754 | 0.769084 | 0.779705 | 0.000330 | 0.514334 |
| high_density | 3026 | 0.736046 | 0.735773 | 0.747741 | -0.000273 | 0.462657 |
| low_density | 127 | 0.435552 | 0.435374 | 0.445118 | -0.000178 | 0.291339 |

## 9. 候选选择频次

| candidate_type | selected_count | selected_ratio |
|---|---|---|
| raw_box_plus_E23_light_refine | 894 | 0.283539 |
| micro_expand_box_1.03 | 597 | 0.189343 |
| micro_shrink_box_0.97 | 561 | 0.177926 |
| raw_box | 396 | 0.125595 |
| box_plus_center_point | 293 | 0.092927 |
| box_plus_weak_negative_points | 243 | 0.077069 |
| micro_expand_box_1.05 | 169 | 0.053600 |

## 10. Oracle 上限

E25_D 使用 test GT 选候选，仅用于理论上限分析，绝不作为正式方法。

## 11. 可视化

good/bad、小树、高密度、raw-selected-oracle及E13/E25最终对比位于 `06_visualizations/E25_iou_aware_candidate_selection/`。

## 12. 结论

论文价值判断：未满足预设条件，暂不纳入主方法。
相对region-blocked E13_D，最佳正式版本 `E25_C_candidate_selection_plus_E11_plus_E23`：IoU +0.002013，Dice +0.001212，F1 -0.001436，Recall -0.001409。

## 13. 失败分析与下一步

若oracle增益明显而selector增益有限，瓶颈是selector；若oracle也低，瓶颈是候选生成。后续应据此选择增强回归器或增加真正互补的边界候选。

项目绝对路径：`/home/yongjian/treedeeplearning/jiajiang/experiment/experiments_crown`