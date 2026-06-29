# Experiment: E18_E_yolo_box_small_tree_adaptive_sam2
# Purpose: Use tighter boxes for small-tree candidates and box+points for larger crowns.
# Dataset: benchmark_v1
# Compared with: E18_A/E18_C
# Main variable: prompt_strategy=small_tree_adaptive

experiment_id = "E18_E_yolo_box_small_tree_adaptive_sam2"
stage = "E18"
dataset_version = "benchmark_v1"
model_name = "sam2"
box_source = "04_predictions/E10_B_conf020_iou070_yolo/bboxes"
sam2_config = "configs/sam2/sam2_hiera_t.yaml"
sam2_checkpoint = "/home/yongjian/treedeeplearning/jiajiang/scripts_jiajiang1/sam2_hiera_tiny.pt"
prompt_strategy = "small_tree_adaptive"
small_tree_box_area = 2860.0
small_tree_shrink_ratio = 0.05
negative_offset_ratio = 0.10
prediction_dir = "04_predictions/E18_sam2_box_point_prompt_refinement/E18_E_yolo_box_small_tree_adaptive_sam2"
run_dir = "03_runs/crown_E18_sam2_box_point_prompt_refinement"
