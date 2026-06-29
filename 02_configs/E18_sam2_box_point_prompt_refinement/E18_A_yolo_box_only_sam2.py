# Experiment: E18_A_yolo_box_only_sam2
# Purpose: Baseline for SAM2 prompt refinement, using YOLO boxes only.
# Dataset: benchmark_v1
# Compared with: E18_B/E18_C/E18_D/E18_E point-prompt variants
# Main variable: prompt_strategy=box_only

experiment_id = "E18_A_yolo_box_only_sam2"
stage = "E18"
dataset_version = "benchmark_v1"
model_name = "sam2"
box_source = "04_predictions/E10_B_conf020_iou070_yolo/bboxes"
reused_from = "E10_B_conf020_iou070"
prompt_strategy = "box_only"
prediction_dir = "04_predictions/E10_B_conf020_iou070"
metrics_source = "05_metrics/E10_yolo_threshold_nms_filter/E10_B_conf020_iou070_summary.csv"
run_dir = "03_runs/crown_E18_sam2_box_point_prompt_refinement"
