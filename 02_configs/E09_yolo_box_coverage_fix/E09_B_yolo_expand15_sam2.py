"""
Experiment: E09_B_yolo_expand15_sam2
Purpose: Test whether 15% YOLO box expansion improves YOLO+SAM2 coverage errors.
Dataset: benchmark_v1
Compared with: E05_B_yolo_raw_box_sam2 baseline
Main variable: yolo_box_expand_ratio=0.15
"""

experiment_id = "E09_B_yolo_expand15_sam2"
reused_from = "E05_C_yolo_expand15_box_sam2"
box_strategy = "yolo_expand15_box"
model_name = "sam2"
