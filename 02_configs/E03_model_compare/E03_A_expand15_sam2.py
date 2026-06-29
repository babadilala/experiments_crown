# Experiment: E03_A_expand15_sam2
# Purpose: compare SAM2 with other box-guided crown segmentation models.
# Dataset: benchmark_v1
# Compared with: E03_B_expand15_cellpose_sam, E03_C_expand15_light_model
# Main variable: model = SAM2; actual bbox strategy selected from E02 = raw_box

experiment_id = "E03_A_expand15_sam2"
dataset_version = "benchmark_v1"
model_name = "sam2"
box_strategy = "raw_box"
mode = "box"
box_expand_ratio = 0.0
sam2_config = "configs/sam2/sam2_hiera_t.yaml"
sam2_checkpoint = "/home/yongjian/treedeeplearning/jiajiang/scripts_jiajiang1/sam2_hiera_tiny.pt"
prediction_dir = "04_predictions/E03_A_expand15_sam2"
run_dir = "03_runs/crown_E03_A_expand15_sam2"
