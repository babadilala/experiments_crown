# E24_quality_score_filter

- 状态：finished
- 主线：E13_D最终预测 -> 实例特征 -> RandomForest质量评分 -> 低质量mask过滤。
- 注意：benchmark train/val为空，因此采用按图像5折cross-fitting，作为诊断实验，不直接作为无泄漏论文最终结果。

- 最优：`E13_D_best_E10_plus_E11_plus_E12`，F1=0.879263。
