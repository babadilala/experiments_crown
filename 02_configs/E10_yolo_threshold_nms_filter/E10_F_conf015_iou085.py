"""
Experiment: E10_F_conf015_iou085
Purpose: Lower conf and relax NMS IoU to test recall gain in dense crowns.
Dataset: benchmark_v1
Compared with: E10_A baseline
Main variable: YOLO conf=0.15, nms_iou=0.85
"""

experiment_id = "E10_F_conf015_iou085"
yolo_conf = 0.15
yolo_iou = 0.85
box_strategy = "yolo_raw_box"
model_name = "sam2"
