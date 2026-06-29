# E04 Error Analysis Report

Date: 2026-05-30

## Selected Method

The corrected analysis targets the actual proposed pipeline: YOLO-predicted boxes + SAM2.

The selected method is `E05_B_yolo_raw_box_sam2`, chosen from `05_metrics/E06_yolo_box_strategy/E06_yolo_box_strategy_summary.csv` because it has the highest F1 among YOLO-box SAM2 strategies.

## Error Summary

| error_type | primary_count | primary_ratio | multi_label_count |
|---|---:|---:|---:|
| E1_truncation | 3609 | 59.6332% | 3609 |
| E2_adhesion | 142 | 2.3463% | 151 |
| E3_missed_small_tree | 447 | 7.3860% | 1478 |
| E4_boundary_error | 1024 | 16.9200% | 1024 |
| E5_false_positive | 830 | 13.7145% | 830 |

Small-tree threshold was the GT instance median area: `1978.0` pixels.

## Conclusion

The actual YOLO-box + SAM2 pipeline is mainly limited by `E1_truncation`, meaning crowns are still under-covered or partially recovered. Unlike the manual-box upper-bound setting, `E4_boundary_error`, `E5_false_positive`, and `E3_missed_small_tree` are also substantial. This indicates that improvement should target both YOLO box quality and SAM2 mask refinement.

## Recommended Priority

1. Improve YOLO recall and coverage, especially for truncated and small crowns.
2. Add boundary refinement for SAM2 masks generated from YOLO boxes.
3. Add false-positive filtering after YOLO+SAM2.
4. Keep adhesion separation as a secondary module.

## Outputs

- Error labels: `07_error_analysis/E04_error_analysis/error_labels.csv`
- Error summary: `07_error_analysis/E04_error_analysis/error_summary.csv`
- Charts: `07_error_analysis/E04_error_analysis/charts/`
- Case visualizations: `07_error_analysis/E04_error_analysis/E*_*/`
- Paper figure candidates: `06_visualizations/E04_error_analysis/`
- Paper table: `05_metrics/final_tables/table_4_4_error_analysis.csv`
