"""
Experiment: E09_E_yolo_square_expand_sam2
Purpose: Test square YOLO box expansion for YOLO+SAM2 coverage errors.
Dataset: benchmark_v1
Compared with: E05_B_yolo_raw_box_sam2 baseline
Main variable: square_expand with 15% margin around max(width, height)
"""

experiment_id = "E09_E_yolo_square_expand_sam2"
bbox_dir = "04_predictions/E04_yolo_detection_baseline/bboxes"
box_strategy = "yolo_square_expand"
model_name = "sam2"
square_expand_ratio = 0.15
