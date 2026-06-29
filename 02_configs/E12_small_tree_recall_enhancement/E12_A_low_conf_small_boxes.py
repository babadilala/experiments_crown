"""
Experiment: E12_A_low_conf_small_boxes
Purpose: Keep low-confidence YOLO boxes only when bbox area indicates a small-tree candidate.
Dataset: benchmark_v1
Compared with: E10_B_conf020_iou070
Main variable: normal_conf=0.25, small_conf=0.15, small_box_percentile=50
"""

experiment_id = "E12_A_low_conf_small_boxes"
input_yolo_pred = "04_predictions/E10_C_conf015_iou070_yolo"
normal_conf = 0.25
small_conf = 0.15
small_box_percentile = 50

