"""
Experiment: E11_A_mask_area_filter
Purpose: Filter YOLO+SAM2 false positives using only SAM2 mask area.
Dataset: benchmark_v1
Compared with: E10_B_conf020_iou070
Main variable: min/max mask area postprocess filter
"""

experiment_id = "E11_A_mask_area_filter"
base_input_experiment = "E10_B_conf020_iou070"
input_pred = "04_predictions/E10_B_conf020_iou070"
yolo_bbox_dir = "04_predictions/E10_B_conf020_iou070_yolo/bboxes"
output_pred = "04_predictions/E11_false_positive_filter/E11_A_mask_area_filter"
min_mask_area = 80
max_mask_area = 25000

