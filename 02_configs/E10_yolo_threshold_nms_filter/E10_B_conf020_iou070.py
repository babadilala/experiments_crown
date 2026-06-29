"""
Experiment: E10_B_conf020_iou070
Purpose: Lower YOLO confidence threshold to improve crown recall.
Dataset: benchmark_v1
Compared with: E10_A baseline
Main variable: YOLO conf=0.20, nms_iou=0.70
"""

experiment_id = "E10_B_conf020_iou070"
yolo_conf = 0.20
yolo_iou = 0.70
box_strategy = "yolo_raw_box"
model_name = "sam2"
