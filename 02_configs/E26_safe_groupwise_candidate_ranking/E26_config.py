"""E26 safe groupwise candidate ranking configuration."""

experiment_id = "E26_safe_groupwise_candidate_ranking"
candidate_table = "05_metrics/E25_iou_aware_candidate_selection/candidate_table.csv"
candidate_cache = "04_predictions/E25_iou_aware_candidate_selection/candidate_cache"
split = "region_blocked_train90_val23_test42"
models = ["delta_random_forest", "delta_hgb", "pairwise_hgb", "group_expert_hgb"]
safe_gate_selected_on = "val_mean_selected_iou"
fallback = "raw_box"
random_state = 2026

