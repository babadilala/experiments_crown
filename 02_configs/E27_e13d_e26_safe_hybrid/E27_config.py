"""E27: E13_D stable instances + E26/GPU safe boundary candidate replacement."""

EXPERIMENT = "E27_e13d_e26_safe_hybrid"
PURPOSE = "保留E13_D实例集合，仅用E26或GPU排序器安全替换高置信候选边界"
DATASET = "benchmark_v1_region_blocked"
BASELINE = "E13_D_best_E10_plus_E11_plus_E12"
MAIN_VARIABLE = "candidate_ranker_and_safe_gate"

TRAIN_SPLIT = "01_data/yolo_detection_v2_single_class/train.txt"
VAL_SPLIT = "01_data/yolo_detection_v2_single_class/val.txt"
TEST_SPLIT = "01_data/yolo_detection_v2_single_class/test.txt"
E13_DIR = "04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12"
E25_CACHE = "04_predictions/E25_iou_aware_candidate_selection/candidate_cache"
E26_SCORED_TABLE = "05_metrics/E26_safe_groupwise_candidate_ranking/selector/candidate_table_e26_scored.csv"

