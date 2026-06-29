"""
Experiment: E06_B_yolo_expand10_box_sam2
Purpose: Test YOLO predicted boxes expanded by 10% for SAM2 segmentation.
Dataset: benchmark_v1
Compared with: YOLO raw/expand15/expand20/adaptive
Main variable: box_expand_ratio=0.10
"""

experiment_id = "E06_B_yolo_expand10_box_sam2"
bbox_dir = "04_predictions/E04_yolo_detection_baseline/bboxes"
box_strategy = "yolo_expand10_box"
model_name = "sam2"
