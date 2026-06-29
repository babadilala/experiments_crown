# Experiment: E01_C_expand15_box_sam2
# Purpose: test SAM2 segmentation with bbox prompts expanded by 15%.
# Dataset: benchmark_v1
# Compared with: E01_A_full_image_sam2, E01_B_raw_box_sam2
# Main variable: bbox expansion ratio = 15%

experiment_id = "E01_C_expand15_box_sam2"
dataset_version = "benchmark_v1"
model_name = "sam2"
box_strategy = "expand15_box"
mode = "box"
box_expand_ratio = 0.15
sam2_config = "configs/sam2/sam2_hiera_t.yaml"
sam2_checkpoint = "/home/yongjian/treedeeplearning/jiajiang/scripts_jiajiang1/sam2_hiera_tiny.pt"
image_dir = "01_data/benchmark_v1/images"
bbox_dir = "01_data/benchmark_v1/bboxes"
test_list = "01_data/benchmark_v1/test_image_list.txt"
prediction_dir = "04_predictions/E01_C_expand15_box_sam2"
run_dir = "03_runs/crown_E01_C_expand15_box_sam2"
