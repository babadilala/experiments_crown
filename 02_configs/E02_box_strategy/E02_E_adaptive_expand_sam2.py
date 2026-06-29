# Experiment: E02_E_adaptive_expand_sam2
# Purpose: evaluate adaptive bbox expansion, expanding small boxes more and large boxes less.
# Dataset: benchmark_v1
# Compared with: E02_A_raw_box_sam2, E02_B_expand10_box_sam2, E02_C_expand15_box_sam2, E02_D_expand20_box_sam2
# Main variable: bbox strategy = adaptive_expand

experiment_id = "E02_E_adaptive_expand_sam2"
dataset_version = "benchmark_v1"
model_name = "sam2"
box_strategy = "adaptive_expand"
mode = "box"
box_expand_ratio = 0.0
adaptive_expand = True
adaptive_small_area = 2500.0
adaptive_medium_area = 5000.0
adaptive_large_area = 10000.0
sam2_config = "configs/sam2/sam2_hiera_t.yaml"
sam2_checkpoint = "/home/yongjian/treedeeplearning/jiajiang/scripts_jiajiang1/sam2_hiera_tiny.pt"
image_dir = "01_data/benchmark_v1/images"
bbox_dir = "01_data/benchmark_v1/bboxes"
test_list = "01_data/benchmark_v1/test_image_list.txt"
prediction_dir = "04_predictions/E02_E_adaptive_expand_sam2"
run_dir = "03_runs/crown_E02_E_adaptive_expand_sam2"
