"""E25 IoU-aware candidate mask selection configuration."""

experiment_id = "E25_iou_aware_candidate_selection"
dataset = "benchmark_v1"
split_dir = "01_data/yolo_detection_v2_single_class"
image_dir = "01_data/benchmark_v1/images"
gt_mask_dir = "01_data/benchmark_v1/gt_masks"
bbox_dir = "04_predictions/E12_small_tree_recall_enhancement/E12_B_small_box_keep_strategy_yolo/bboxes"
sam2_config = "configs/sam2/sam2_hiera_t.yaml"
sam2_checkpoint = "/home/yongjian/treedeeplearning/jiajiang/scripts_jiajiang1/sam2_hiera_tiny.pt"
candidate_types = [
    "raw_box", "micro_shrink_box_0.97", "micro_expand_box_1.03", "micro_expand_box_1.05",
    "box_plus_center_point", "box_plus_weak_negative_points", "raw_box_plus_E23_light_refine",
]
selector_models = ["RandomForestRegressor", "HistGradientBoostingRegressor"]
random_state = 2026

