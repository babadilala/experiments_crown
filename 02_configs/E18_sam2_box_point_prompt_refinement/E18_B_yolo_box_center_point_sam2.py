# Experiment: E18_B_yolo_box_center_point_sam2
# Purpose: Test whether adding one positive center point improves SAM2 box prompting.
# Dataset: benchmark_v1
# Compared with: E18_A_yolo_box_only_sam2
# Main variable: prompt_strategy=center_positive

experiment_id = "E18_B_yolo_box_center_point_sam2"
stage = "E18"
dataset_version = "benchmark_v1"
model_name = "sam2"
box_source = "04_predictions/E10_B_conf020_iou070_yolo/bboxes"
sam2_config = "configs/sam2/sam2_hiera_t.yaml"
sam2_checkpoint = "/home/yongjian/treedeeplearning/jiajiang/scripts_jiajiang1/sam2_hiera_tiny.pt"
prompt_strategy = "center_positive"
prediction_dir = "04_predictions/E18_sam2_box_point_prompt_refinement/E18_B_yolo_box_center_point_sam2"
run_dir = "03_runs/crown_E18_sam2_box_point_prompt_refinement"
