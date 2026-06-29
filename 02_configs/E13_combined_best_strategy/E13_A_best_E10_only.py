"""
Experiment: E13_A_best_E10_only
Purpose: Use the best YOLO confidence/NMS setting from E10 as the combination baseline.
Dataset: benchmark_v1
Compared with: E05_B_yolo_raw_box_sam2 and E13 combinations
Main variable: E10_B_conf020_iou070 only
"""

experiment_id = "E13_A_best_E10_only"
source_experiment = "E10_B_conf020_iou070"
modules = ["E10_conf020_iou070"]

