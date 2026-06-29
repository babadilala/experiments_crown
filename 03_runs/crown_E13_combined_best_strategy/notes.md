# E13_combined_best_strategy

Purpose: combine the effective modules from E10, E11, and E12 to identify the final thesis method.

Groups:
- `E13_A_best_E10_only`: reuse `E10_B_conf020_iou070`.
- `E13_B_best_E10_plus_E11`: reuse `E11_E_combined_fp_filter`.
- `E13_C_best_E10_plus_E12`: reuse `E12_B_small_box_keep_strategy`.
- `E13_D_best_E10_plus_E11_plus_E12`: run E11-style combined false-positive filtering on E12_B predictions.

Status: finished.

Selected final method: `E13_D_best_E10_plus_E11_plus_E12`.

Main result:
- Raw baseline `E05_B_yolo_raw_box_sam2`: F1=0.841347, Recall=0.801221, Precision=0.885705.
- `E13_A_best_E10_only`: F1=0.844690, Recall=0.835052, Precision=0.854553.
- `E13_B_best_E10_plus_E11`: F1=0.874895, Recall=0.833650, Precision=0.920433.
- `E13_C_best_E10_plus_E12`: F1=0.839044, Recall=0.857772, Precision=0.821117.
- `E13_D_best_E10_plus_E11_plus_E12`: F1=0.879263, Recall=0.855370, Precision=0.904530.

Conclusion: E13_D exceeds the raw YOLO box + SAM2 baseline and is the best current thesis method. E11 provides the largest F1/Precision gain; E12 provides the Recall/small-tree gain; the final combination balances both.

