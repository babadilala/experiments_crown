"""
Experiment: E10_E_conf020_iou085
Purpose: Lower conf and relax NMS IoU to preserve dense neighboring crowns.
Dataset: benchmark_v1
Compared with: E10_A baseline
Main variable: YOLO conf=0.20, nms_iou=0.85
"""

experiment_id = "E10_E_conf020_iou085"
yolo_conf = 0.20
yolo_iou = 0.85
box_strategy = "yolo_raw_box"
model_name = "sam2"
