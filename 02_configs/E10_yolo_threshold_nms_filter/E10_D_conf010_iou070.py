"""
Experiment: E10_D_conf010_iou070
Purpose: Very low YOLO confidence threshold to estimate small-crown recall upper bound.
Dataset: benchmark_v1
Compared with: E10_A baseline
Main variable: YOLO conf=0.10, nms_iou=0.70
"""

experiment_id = "E10_D_conf010_iou070"
yolo_conf = 0.10
yolo_iou = 0.70
box_strategy = "yolo_raw_box"
model_name = "sam2"
