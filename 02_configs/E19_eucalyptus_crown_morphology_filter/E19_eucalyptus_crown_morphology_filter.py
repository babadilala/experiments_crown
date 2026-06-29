"""
Experiment: E19_eucalyptus_crown_morphology_filter
Purpose: 在E13_D最终预测后加入桉树树冠圆度、实心度、长宽比等形貌先验，进一步降低误检。
Dataset: benchmark_v1
Compared with: E13_D_best_E10_plus_E11_plus_E12
Main variable: morphology_filter
"""

experiment_id = "E19_eucalyptus_crown_morphology_filter"
input_prediction_dir = "04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12"
mode = "morphology"
dataset_version = "benchmark_v1"
