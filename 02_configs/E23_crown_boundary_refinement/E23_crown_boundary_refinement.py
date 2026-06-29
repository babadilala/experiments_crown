"""
Experiment: E23_crown_boundary_refinement
Purpose: 对E13_D最终mask进行闭运算填孔和开运算去毛刺，验证边界精修是否改善指标与可视化。
Dataset: benchmark_v1
Compared with: E13_D_best_E10_plus_E11_plus_E12
Main variable: boundary_refine
"""

experiment_id = "E23_crown_boundary_refinement"
input_prediction_dir = "04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12"
mode = "boundary_refine"
dataset_version = "benchmark_v1"
