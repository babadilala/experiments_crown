"""
Experiment: E10_C_conf015_iou070
Purpose: Further lower YOLO confidence threshold to test recall/false-positive tradeoff.
Dataset: benchmark_v1
Compared with: E10_A baseline
Main variable: YOLO conf=0.15, nms_iou=0.70
"""

experiment_id = "E10_C_conf015_iou070"
yolo_conf = 0.15
yolo_iou = 0.70
box_strategy = "yolo_raw_box"
model_name = "sam2"
