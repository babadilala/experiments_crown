"""
Experiment: E24_quality_score_filter
Purpose: 少量监督/自动标签的桉树冠质量评分过滤
Dataset: benchmark_v1
Compared with: E13_D_best_E10_plus_E11_plus_E12
Main variable: random_forest_quality_score_threshold
Note: benchmark train/val split is empty, so this run uses image-level cross-fitting as a diagnostic experiment.
"""

input_prediction_dir = "04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12"
model = "random_forest"
thresholds = [0.30, 0.40, 0.50, 0.60, 0.70]
