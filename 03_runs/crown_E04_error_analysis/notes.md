# E04_error_analysis / E08

Purpose: classify the main error sources of the best previous crown instance segmentation experiment.

Automatic selection:

- Source summary: `05_metrics/E06_yolo_box_strategy/E06_yolo_box_strategy_summary.csv`
- Selected experiment: `E05_B_yolo_raw_box_sam2`
- Reason: highest F1 among YOLO-predicted-box + SAM2 methods.

Status: finished.

Main result:

- E1_truncation: 3609 primary errors, 59.6332%
- E2_adhesion: 142 primary errors, 2.3463%
- E3_missed_small_tree: 447 primary errors, 7.3860%; appears as secondary label in 1478 cases
- E4_boundary_error: 1024 primary errors, 16.9200%
- E5_false_positive: 830 primary errors, 13.7145%

Conclusion: in the actual YOLO-predicted-box + SAM2 pipeline, the dominant error source is still crown truncation/coverage insufficiency, but boundary abnormality, false positives, and small-tree misses are now substantial. This is the correct analysis target for the proposed method.
