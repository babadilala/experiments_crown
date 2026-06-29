"""
Experiment: E11_B_box_mask_ratio_filter
Purpose: Filter YOLO+SAM2 false positives using mask area / YOLO bbox area.
Dataset: benchmark_v1
Compared with: E10_B_conf020_iou070
Main variable: mask-box area ratio postprocess filter
"""

experiment_id = "E11_B_box_mask_ratio_filter"
base_input_experiment = "E10_B_conf020_iou070"
input_pred = "04_predictions/E10_B_conf020_iou070"
yolo_bbox_dir = "04_predictions/E10_B_conf020_iou070_yolo/bboxes"
output_pred = "04_predictions/E11_false_positive_filter/E11_B_box_mask_ratio_filter"
min_mask_box_ratio = 0.12
max_mask_box_ratio = 0.98

