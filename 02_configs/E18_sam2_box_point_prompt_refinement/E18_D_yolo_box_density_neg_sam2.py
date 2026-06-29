# Experiment: E18_D_yolo_box_density_neg_sam2
# Purpose: Add negative points toward nearby crown boxes in dense local regions.
# Dataset: benchmark_v1
# Compared with: E18_C fixed corner negatives
# Main variable: prompt_strategy=density_negative

experiment_id = "E18_D_yolo_box_density_neg_sam2"
stage = "E18"
dataset_version = "benchmark_v1"
model_name = "sam2"
box_source = "04_predictions/E10_B_conf020_iou070_yolo/bboxes"
sam2_config = "configs/sam2/sam2_hiera_t.yaml"
sam2_checkpoint = "/home/yongjian/treedeeplearning/jiajiang/scripts_jiajiang1/sam2_hiera_tiny.pt"
prompt_strategy = "density_negative"
density_radius = 96.0
density_max_negatives = 4
negative_offset_ratio = 0.10
prediction_dir = "04_predictions/E18_sam2_box_point_prompt_refinement/E18_D_yolo_box_density_neg_sam2"
run_dir = "03_runs/crown_E18_sam2_box_point_prompt_refinement"
