# E06 YOLO Box Strategy Report

Date: 2026-05-25

## Purpose

Compare YOLO predicted box strategies for downstream SAM2 segmentation and test whether expansion compensates for YOLO box errors.

## Summary

| strategy | IoU | Dice | Precision | Recall | F1 | truncation_errors |
|---|---:|---:|---:|---:|---:|---:|
| yolo_raw_box | 0.801084 | 0.887530 | 0.885705 | 0.801221 | 0.841347 | 678 |
| yolo_expand10_box | 0.799350 | 0.886307 | 0.882893 | 0.799119 | 0.838920 | 679 |
| yolo_expand15_box | 0.792900 | 0.882095 | 0.880747 | 0.797618 | 0.837124 | 682 |
| yolo_expand20_box | 0.784594 | 0.876656 | 0.877653 | 0.794815 | 0.834182 | 695 |
| yolo_adaptive_expand | 0.780638 | 0.874011 | 0.876008 | 0.794115 | 0.833053 | 699 |

## Conclusion

YOLO raw box is the best strategy in this run. Expansion does not compensate for YOLO misses or offsets; instead, larger expansion gradually lowers IoU, Recall, and F1, and increases truncation-related missed GT. For the next YOLO+SAM2 experiments, use `yolo_raw_box` as the default box strategy.

## Outputs

- Summary: `05_metrics/E06_yolo_box_strategy/E06_yolo_box_strategy_summary.csv`
- Per-image/instance metrics: `05_metrics/E06_yolo_box_strategy/`
- Visualizations: `06_visualizations/E06_yolo_box_strategy/`
