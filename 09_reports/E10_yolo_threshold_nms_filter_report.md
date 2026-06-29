# E10 YOLO Threshold and NMS Filter Report

Date: 2026-05-31

## Purpose

Optimize the YOLO detection output used by the main YOLO + SAM2 pipeline. This experiment changes only YOLO inference confidence and NMS IoU, then reruns SAM2 using the resulting YOLO boxes as prompts.

## Main Results

| experiment_id | strategy | SAM2 F1 | SAM2 Recall | SAM2 Precision | truncation_errors |
|---|---|---:|---:|---:|---:|
| E10_A_conf025_iou070 | conf=0.25, iou=0.70 | 0.841347 | 0.801221 | 0.885705 | 678 |
| E10_B_conf020_iou070 | conf=0.20, iou=0.70 | 0.844690 | 0.835052 | 0.854553 | 559 |
| E10_C_conf015_iou070 | conf=0.15, iou=0.70 | 0.830661 | 0.863377 | 0.800334 | 439 |
| E10_D_conf010_iou070 | conf=0.10, iou=0.70 | 0.798316 | 0.892003 | 0.722438 | 322 |
| E10_E_conf020_iou085 | conf=0.20, iou=0.85 | 0.844690 | 0.835052 | 0.854553 | 559 |
| E10_F_conf015_iou085 | conf=0.15, iou=0.85 | 0.830661 | 0.863377 | 0.800334 | 439 |

## Detection-Level Trend

Lowering confidence improves YOLO box recall:

- conf 0.25: class-agnostic YOLO box Recall 0.803823
- conf 0.20: class-agnostic YOLO box Recall 0.838555
- conf 0.15: class-agnostic YOLO box Recall 0.869783
- conf 0.10: class-agnostic YOLO box Recall 0.904214

But false positives rise quickly, so final SAM2 F1 peaks at conf 0.20.

NMS IoU 0.70 and 0.85 produced identical outputs for the tested confidence values.

## Error Analysis

Compared with baseline, conf 0.20 reduces:

- E1_truncation primary ratio: 59.6332% to 56.9793%
- E3_missed_small_tree primary ratio: 7.3860% to 5.3418%

But it increases:

- E5_false_positive primary ratio: 13.7145% to 18.7917%

This is still the best balance by final SAM2 F1.

## Conclusion

Select `E10_B_conf020_iou070` as the new recommended YOLO inference setting for the main YOLO + SAM2 pipeline. `E10_E_conf020_iou085` is equivalent in this run, so keep iou=0.70 for continuity unless future data shows an NMS benefit.

## Outputs

- SAM2 summary: `05_metrics/E10_yolo_threshold_nms_filter/E10_sam2_summary.csv`
- YOLO box quality summary: `05_metrics/E10_yolo_threshold_nms_filter/E10_yolo_box_quality_agnostic_summary.csv`
- Error comparison: `05_metrics/E10_yolo_threshold_nms_filter/E10_error_compare.csv`
- Paper table: `05_metrics/final_tables/table_4_5_yolo_threshold_nms.csv`
- Predictions: `04_predictions/E10_*`
- Visualizations: `06_visualizations/E10_yolo_threshold_nms_filter/`
