# Experiment: E02_D_expand20_box_sam2
# Purpose: evaluate whether expanding bbox prompts by 20% improves tree crown completeness or introduces interference.
# Dataset: benchmark_v1
# Compared with: E02_A_raw_box_sam2, E02_B_expand10_box_sam2, E02_C_expand15_box_sam2, E02_E_adaptive_expand_sam2
# Main variable: bbox expansion ratio = 20%

experiment_id = "E02_D_expand20_box_sam2"
dataset_version = "benchmark_v1"
model_name = "sam2"
box_strategy = "expand20"
mode = "box"
box_expand_ratio = 0.20
adaptive_expand = False
sam2_config = "configs/sam2/sam2_hiera_t.yaml"
sam2_checkpoint = "/home/yongjian/treedeeplearning/jiajiang/scripts_jiajiang1/sam2_hiera_tiny.pt"
image_dir = "01_data/benchmark_v1/images"
bbox_dir = "01_data/benchmark_v1/bboxes"
test_list = "01_data/benchmark_v1/test_image_list.txt"
prediction_dir = "04_predictions/E02_D_expand20_box_sam2"
run_dir = "03_runs/crown_E02_D_expand20_box_sam2"
