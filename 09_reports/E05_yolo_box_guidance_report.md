# E05 YOLO Box Guidance Report

Date: 2026-05-25

## Purpose

Verify the patched-plan question: does YOLO predicted box guidance improve SAM2 segmentation compared with full-image SAM2?

## Compared Methods

- `E01_A_full_image_sam2`: full-image SAM2, no bbox prompt.
- `E05_B_yolo_raw_box_sam2`: YOLO raw predicted boxes + SAM2.
- `E05_C_yolo_expand15_box_sam2`: YOLO predicted boxes expanded by 15% + SAM2.

## Summary

| experiment_id | box_strategy | IoU | Dice | Precision | Recall | F1 | truncation_errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| E01_A_full_image_sam2 | none | 0.769125 | 0.866132 | 0.726224 | 0.390551 | 0.507941 | 1585 |
| E05_B_yolo_raw_box_sam2 | yolo_raw_box | 0.801084 | 0.887530 | 0.885705 | 0.801221 | 0.841347 | 678 |
| E05_C_yolo_expand15_box_sam2 | yolo_expand15_box | 0.792900 | 0.882095 | 0.880747 | 0.797618 | 0.837124 | 682 |

## Conclusion

YOLO box guidance is clearly valid: YOLO raw box + SAM2 improves F1 from 0.5079 to 0.8413 and reduces truncation-related missed GT from 1585 to 678. However, 15% expansion does not improve the YOLO-box result in this run; it slightly lowers F1 and slightly increases truncation errors. The next YOLO-box strategy experiment should test raw, expand10, expand15, expand20, and adaptive, but raw is currently the leading candidate.

## Outputs

- Summary: `05_metrics/E05_yolo_box_guidance/E05_yolo_box_guidance_summary.csv`
- Per-image metrics: `05_metrics/E05_yolo_box_guidance/*_per_image_metrics.csv`
- Per-instance metrics: `05_metrics/E05_yolo_box_guidance/*_per_instance_metrics.csv`
- Visualizations: `06_visualizations/E05_yolo_box_guidance`
