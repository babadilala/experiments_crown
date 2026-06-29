# E11_false_positive_filter

Purpose: reduce false positives in the YOLO predicted box + SAM2 main pipeline with lightweight postprocessing, without retraining YOLO or replacing the E10 best setting.

Base input experiment: `E10_B_conf020_iou070`.

Groups:
- `E11_A_mask_area_filter`: mask area only.
- `E11_B_box_mask_ratio_filter`: mask area divided by YOLO bbox area.
- `E11_C_shape_filter`: solidity and aspect ratio.
- `E11_D_conf_area_joint_filter`: low YOLO confidence plus abnormal area/ratio.
- `E11_E_combined_fp_filter`: conservative combined rules.

Status: finished.

Main result:
- Base `E10_B_conf020_iou070`: F1=0.844690, Recall=0.835052, Precision=0.854553, E5_false_positive=1182.
- Best E11 group: `E11_E_combined_fp_filter`, F1=0.874895, Recall=0.833650, Precision=0.920433, E5_false_positive=491.

Conclusion: lightweight post-SAM2 filtering is useful for this YOLO+SAM2 pipeline. It sharply reduces false positives and improves F1, with a small Recall drop versus E10_B.

Risk: the combined filter removes many very small/low-fill masks, so it may remove a small number of true small crowns. Later tuning should add small-tree protection or verify removed cases manually.

