"""
Experiment: E06_E_yolo_adaptive_expand_sam2
Purpose: Test adaptive expansion for YOLO predicted boxes before SAM2 segmentation.
Dataset: benchmark_v1
Compared with: YOLO raw/fixed expansion strategies
Main variable: adaptive box expansion based on bbox area
"""

experiment_id = "E06_E_yolo_adaptive_expand_sam2"
bbox_dir = "04_predictions/E04_yolo_detection_baseline/bboxes"
box_strategy = "yolo_adaptive_expand"
model_name = "sam2"
