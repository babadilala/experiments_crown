"""
Experiment: E10_A_conf025_iou070
Purpose: Baseline YOLO threshold/NMS setting for YOLO+SAM2.
Dataset: benchmark_v1
Compared with: E10_B-F
Main variable: YOLO conf=0.25, nms_iou=0.70
"""

experiment_id = "E10_A_conf025_iou070"
reused_from = "E05_B_yolo_raw_box_sam2"
yolo_conf = 0.25
yolo_iou = 0.70
box_strategy = "yolo_raw_box"
model_name = "sam2"
