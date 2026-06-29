# E09 YOLO Box Coverage Fix Report

Date: 2026-05-31

## Purpose

Test whether expanding YOLO predicted boxes can reduce truncation/coverage errors in the main YOLO + SAM2 pipeline.

## Baseline

Baseline is `E05_B_yolo_raw_box_sam2`.

| strategy | F1 | Recall | Precision | truncation_errors |
|---|---:|---:|---:|---:|
| baseline_raw | 0.841347 | 0.801221 | 0.885705 | 678 |
| expand10 | 0.838920 | 0.799119 | 0.882893 | 679 |
| expand15 | 0.837124 | 0.797618 | 0.880747 | 682 |
| expand20 | 0.834182 | 0.794815 | 0.877653 | 695 |
| adaptive | 0.833053 | 0.794115 | 0.876008 | 699 |
| square_expand | 0.802776 | 0.764088 | 0.845591 | 901 |

## Error Analysis

Expansion reduces the primary ratio of `E1_truncation`, but total segmentation quality declines because boundary errors and adhesion-like multi-GT overlap increase.

Key example:

- `baseline_raw`: E1 primary ratio 59.6332%, E4 boundary 16.9200%, F1 0.841347.
- `expand15`: E1 primary ratio 46.2979%, E4 boundary 29.9404%, F1 0.837124.
- `square_expand`: E1 primary ratio 40.3719%, E4 boundary 37.5604%, E2 adhesion 5.9745%, F1 0.802776.

## Conclusion

`E09_yolo_box_coverage_fix` does not improve the main method. Raw YOLO boxes remain the best prompt strategy for YOLO + SAM2. Box expansion can reduce apparent truncation labels, but it introduces more boundary error and neighboring-crown interference, causing lower F1 and lower Recall.

## Next Action

Do not use box expansion as the main improvement module. The next improvement should target YOLO detection itself: confidence/NMS tuning, small-crown recall, and false-positive filtering. SAM2-side work should focus on boundary refinement after raw-box prompting rather than enlarging prompts.

## Outputs

- Summary: `05_metrics/E09_yolo_box_coverage_fix/E09_yolo_box_coverage_fix_summary.csv`
- Error comparison: `05_metrics/E09_yolo_box_coverage_fix/E09_error_compare.csv`
- Square-expand prediction: `04_predictions/E09_E_yolo_square_expand_sam2/`
- Error analysis: `07_error_analysis/E09_yolo_box_coverage_fix/`
- Visualizations: `06_visualizations/E09_yolo_box_coverage_fix/`
