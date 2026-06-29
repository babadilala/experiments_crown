"""
Experiment: E06_C_yolo_expand15_box_sam2
Purpose: 15% fixed expansion baseline for the YOLO box strategy experiment.
Dataset: benchmark_v1
Compared with: YOLO raw/expand10/expand20/adaptive
Main variable: box_expand_ratio=0.15
"""

experiment_id = "E06_C_yolo_expand15_box_sam2"
reused_from = "E05_C_yolo_expand15_box_sam2"
bbox_dir = "04_predictions/E04_yolo_detection_baseline/bboxes"
box_strategy = "yolo_expand15_box"
model_name = "sam2"
