"""
Experiment: E06_A_yolo_raw_box_sam2
Purpose: Baseline YOLO predicted raw boxes for the YOLO box strategy experiment.
Dataset: benchmark_v1
Compared with: YOLO expand10/expand15/expand20/adaptive
Main variable: raw YOLO box, no expansion
"""

experiment_id = "E06_A_yolo_raw_box_sam2"
reused_from = "E05_B_yolo_raw_box_sam2"
bbox_dir = "04_predictions/E04_yolo_detection_baseline/bboxes"
box_strategy = "yolo_raw_box"
model_name = "sam2"
