"""
Experiment: E22_small_tree_true_false_classifier
Purpose: 针对E12带来的小树候选，利用小目标形貌、植被响应和局部密度区分真小树与假小树。
Dataset: benchmark_v1
Compared with: E13_D_best_E10_plus_E11_plus_E12
Main variable: small_tree_feature_classifier
"""

experiment_id = "E22_small_tree_true_false_classifier"
input_prediction_dir = "04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12"
mode = "small_tree_classifier"
dataset_version = "benchmark_v1"
