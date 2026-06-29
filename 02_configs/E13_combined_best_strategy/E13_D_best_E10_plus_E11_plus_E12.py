"""
Experiment: E13_D_best_E10_plus_E11_plus_E12
Purpose: Combine E12 small-tree recall enhancement with E11 false-positive filtering.
Dataset: benchmark_v1
Compared with: E13_A/B/C
Main variable: E12_B followed by E11_E combined false-positive filtering
"""

experiment_id = "E13_D_best_E10_plus_E11_plus_E12"
source_experiment = "E12_B_small_box_keep_strategy"
modules = ["E10_low_conf_family", "E12_small_box_keep_strategy", "E11_combined_fp_filter"]

