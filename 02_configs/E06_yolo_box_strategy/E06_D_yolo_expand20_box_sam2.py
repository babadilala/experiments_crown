"""
Experiment: E06_D_yolo_expand20_box_sam2
Purpose: Test YOLO predicted boxes expanded by 20% for SAM2 segmentation.
Dataset: benchmark_v1
Compared with: YOLO raw/expand10/expand15/adaptive
Main variable: box_expand_ratio=0.20
"""

experiment_id = "E06_D_yolo_expand20_box_sam2"
bbox_dir = "04_predictions/E04_yolo_detection_baseline/bboxes"
box_strategy = "yolo_expand20_box"
model_name = "sam2"
