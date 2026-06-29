"""
Experiment: E13_C_best_E10_plus_E12
Purpose: Combine best E10 family with E12 small-tree recall enhancement.
Dataset: benchmark_v1
Compared with: E13_A_best_E10_only
Main variable: add E12_B_small_box_keep_strategy
"""

experiment_id = "E13_C_best_E10_plus_E12"
source_experiment = "E12_B_small_box_keep_strategy"
modules = ["E10_low_conf_family", "E12_small_box_keep_strategy"]

