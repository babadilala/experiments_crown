"""
Experiment: E09_D_yolo_adaptive_expand_sam2
Purpose: Test adaptive YOLO box expansion for YOLO+SAM2 coverage errors.
Dataset: benchmark_v1
Compared with: E05_B_yolo_raw_box_sam2 baseline
Main variable: adaptive expansion based on YOLO box area
"""

experiment_id = "E09_D_yolo_adaptive_expand_sam2"
reused_from = "E06_E_yolo_adaptive_expand_sam2"
box_strategy = "yolo_adaptive_expand"
model_name = "sam2"
