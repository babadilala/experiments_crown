"""
Experiment: E11_E_combined_fp_filter
Purpose: Filter YOLO+SAM2 false positives using combined conservative postprocess rules.
Dataset: benchmark_v1
Compared with: E10_B_conf020_iou070
Main variable: combined area, box-ratio, shape, and low-confidence abnormality filter
"""

experiment_id = "E11_E_combined_fp_filter"
base_input_experiment = "E10_B_conf020_iou070"
input_pred = "04_predictions/E10_B_conf020_iou070"
yolo_bbox_dir = "04_predictions/E10_B_conf020_iou070_yolo/bboxes"
output_pred = "04_predictions/E11_false_positive_filter/E11_E_combined_fp_filter"
min_mask_area = 80
max_mask_area = 25000
min_mask_box_ratio = 0.12
max_mask_box_ratio = 0.98
min_solidity = 0.35
max_aspect_ratio = 4.0
min_yolo_conf = 0.25
conf_area_joint = True

