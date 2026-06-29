# E18：SAM2 框点联合提示精修实验

## 实验目的

验证在同一 YOLO 预测框输入下，向 SAM2 增加正点/负点提示是否能提升桉树林单木树冠实例分割结果。

## 实验组

| 实验 | Prompt 策略 | 说明 |
|---|---|---|
| E18_A_yolo_box_only_sam2 | box_only | box only |
| E18_B_yolo_box_center_point_sam2 | center_positive | box + center positive point |
| E18_C_yolo_box_center_corner_neg_sam2 | center_positive_corner_negative | box + center positive + corner negatives |
| E18_D_yolo_box_density_neg_sam2 | density_negative | box + density-aware negative points |
| E18_E_yolo_box_small_tree_adaptive_sam2 | small_tree_adaptive | small-tree adaptive box+point prompt |

## 结果

| 方法 | Precision | Recall | F1 | IoU | Dice |
|---|---:|---:|---:|---:|---:|
| box only | 0.854553 | 0.835052 | 0.844690 | 0.799780 | 0.886656 |
| box + center positive point | 0.856130 | 0.833850 | 0.844843 | 0.790781 | 0.880991 |
| box + center positive + corner negatives | 0.853601 | 0.833951 | 0.843661 | 0.793955 | 0.883038 |
| box + density-aware negative points | 0.843395 | 0.833350 | 0.838343 | 0.782538 | 0.875731 |
| small-tree adaptive box+point prompt | 0.852914 | 0.833450 | 0.843070 | 0.789828 | 0.880335 |

## 结论

- 当前 E18 最优为 `E18_B_yolo_box_center_point_sam2`，F1=0.844843。
- 相对 box-only baseline 的 F1 变化为 +0.000153。
- 中心正点提示仅带来极小提升，整体可视为与 box-only 基本持平；不建议直接替代当前 E13 最终方法。
- 固定角点负点、密度负点和小树自适应提示均未提升 F1，说明负点约束过强时可能压缩树冠 mask，引入截断副作用。

## 输出

- 汇总表：`05_metrics/E18_sam2_box_point_prompt_refinement/E18_prompt_refinement_summary.csv`
- 错误对比：`05_metrics/E18_sam2_box_point_prompt_refinement/E18_error_compare.csv`
- 可视化：`06_visualizations/E18_sam2_box_point_prompt_refinement`
- 错误分析：`07_error_analysis/E18_sam2_box_point_prompt_refinement`
