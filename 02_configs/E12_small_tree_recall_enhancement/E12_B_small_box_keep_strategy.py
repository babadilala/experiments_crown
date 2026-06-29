"""
Experiment: E12_B_small_box_keep_strategy
Purpose: Keep the E10 recommended threshold for normal boxes while adding lower-confidence small boxes.
Dataset: benchmark_v1
Compared with: E10_B_conf020_iou070
Main variable: normal_conf=0.20, small_conf=0.15, small_box_percentile=50
"""

experiment_id = "E12_B_small_box_keep_strategy"
input_yolo_pred = "04_predictions/E10_C_conf015_iou070_yolo"
normal_conf = 0.20
small_conf = 0.15
small_box_percentile = 50

