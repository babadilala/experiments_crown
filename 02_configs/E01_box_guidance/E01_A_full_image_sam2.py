# Experiment: E01_A_full_image_sam2
# Purpose: test full-image direct SAM2 segmentation without bbox prompts.
# Dataset: benchmark_v1
# Compared with: E01_B_raw_box_sam2, E01_C_expand15_box_sam2
# Main variable: prompt strategy = full image, no bbox

experiment_id = "E01_A_full_image_sam2"
dataset_version = "benchmark_v1"
model_name = "sam2"
box_strategy = "none"
mode = "full_image"
box_expand_ratio = 0.0
sam2_config = "configs/sam2/sam2_hiera_t.yaml"
sam2_checkpoint = "/home/yongjian/treedeeplearning/jiajiang/scripts_jiajiang1/sam2_hiera_tiny.pt"
image_dir = "01_data/benchmark_v1/images"
bbox_dir = "01_data/benchmark_v1/bboxes"
test_list = "01_data/benchmark_v1/test_image_list.txt"
prediction_dir = "04_predictions/E01_A_full_image_sam2"
run_dir = "03_runs/crown_E01_A_full_image_sam2"
