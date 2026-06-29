# E19/E20/E22/E23：桉树冠特征先验优化实验

## 实验目的

在当前最终方法 `E13_D_best_E10_plus_E11_plus_E12` 的基础上，验证桉树冠形貌、RGB植被响应、小树真假判别和边界形态学精修是否能继续提升结果。

## 汇总结果

| 实验 | 模块 | F1 | Recall | Precision | removed | E5 FP |
|---|---|---:|---:|---:|---:|---:|
| E13_D_best_E10_plus_E11_plus_E12 | baseline_final_method | 0.879263 | 0.855370 | 0.904530 | 0 | 652 |
| E19_eucalyptus_crown_morphology_filter | morphology_filter | 0.879263 | 0.855370 | 0.904530 | 0 | 652 |
| E20_rgb_vegetation_index_filter | rgb_vegetation_filter | 0.879263 | 0.855370 | 0.904530 | 0 | 652 |
| E22_small_tree_true_false_classifier | small_tree_feature_classifier | 0.879263 | 0.855370 | 0.904530 | 0 | 652 |
| E23_crown_boundary_refinement | boundary_refine | 0.879366 | 0.855470 | 0.904636 | 0 | 652 |

## 结论

- 当前表内最优为 `E23_crown_boundary_refinement`，F1=0.879366。
- 相对 E13_D 的 F1 变化为 +0.000103。
- 如果新增模块没有超过 E13_D，说明当前最终方法的轻量过滤已经接近最优，后续应转向更强的检测器误检建模或小样本监督质量评分。

## 输出

- 汇总表：`05_metrics/E19_E20_E22_E23_crown_feature_optimization/crown_feature_optimization_summary.csv`
- 论文表：`05_metrics/final_tables/table_E19_E20_E22_E23_crown_feature_optimization.csv`
- 可视化：`06_visualizations/E19_E20_E22_E23_crown_feature_optimization/`