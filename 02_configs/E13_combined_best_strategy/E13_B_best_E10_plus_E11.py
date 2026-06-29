"""
Experiment: E13_B_best_E10_plus_E11
Purpose: Combine best E10 YOLO threshold with best E11 false-positive filtering.
Dataset: benchmark_v1
Compared with: E13_A_best_E10_only
Main variable: add E11_E_combined_fp_filter
"""

experiment_id = "E13_B_best_E10_plus_E11"
source_experiment = "E11_E_combined_fp_filter"
modules = ["E10_conf020_iou070", "E11_combined_fp_filter"]

