"""
Experiment: E11_D_conf_area_joint_filter
Purpose: Filter low-confidence YOLO+SAM2 masks only when mask area is abnormal.
Dataset: benchmark_v1
Compared with: E10_B_conf020_iou070
Main variable: low YOLO confidence plus abnormal mask area/box ratio
"""

experiment_id = "E11_D_conf_area_joint_filter"
base_input_experiment = "E10_B_conf020_iou070"
input_pred = "04_predictions/E10_B_conf020_iou070"
yolo_bbox_dir = "04_predictions/E10_B_conf020_iou070_yolo/bboxes"
output_pred = "04_predictions/E11_false_positive_filter/E11_D_conf_area_joint_filter"
min_yolo_conf = 0.25
min_mask_area = 80
max_mask_area = 25000
min_mask_box_ratio = 0.12
max_mask_box_ratio = 0.98
conf_area_joint = True

