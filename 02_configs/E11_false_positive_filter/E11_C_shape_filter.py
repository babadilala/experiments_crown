"""
Experiment: E11_C_shape_filter
Purpose: Filter YOLO+SAM2 false positives using mask shape compactness.
Dataset: benchmark_v1
Compared with: E10_B_conf020_iou070
Main variable: solidity and aspect-ratio postprocess filter
"""

experiment_id = "E11_C_shape_filter"
base_input_experiment = "E10_B_conf020_iou070"
input_pred = "04_predictions/E10_B_conf020_iou070"
yolo_bbox_dir = "04_predictions/E10_B_conf020_iou070_yolo/bboxes"
output_pred = "04_predictions/E11_false_positive_filter/E11_C_shape_filter"
min_solidity = 0.35
max_aspect_ratio = 4.0

