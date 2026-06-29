# E13_combined_best_strategy

## Purpose

E13 combines the effective modules from E10, E11, and E12 to decide the final thesis method for the YOLO predicted box + SAM2 pipeline.

## Results

| method | modules | F1 | Recall | Precision | E3 small tree | E5 false positive |
|---|---|---:|---:|---:|---:|---:|
| Raw baseline | YOLO raw box + SAM2 | 0.841347 | 0.801221 | 0.885705 | 447 | 830 |
| E13_A | E10 only | 0.844690 | 0.835052 | 0.854553 | 336 | 1182 |
| E13_B | E10 + E11 | 0.874895 | 0.833650 | 0.920433 | 339 | 491 |
| E13_C | E10 + E12 | 0.839044 | 0.857772 | 0.821117 | 255 | 1601 |
| E13_D | E10 + E12 + E11 | 0.879263 | 0.855370 | 0.904530 | 258 | 652 |

## Answers

1. Yes. The final combination `E13_D_best_E10_plus_E11_plus_E12` exceeds raw baseline: F1 improves by +0.037916, Recall by +0.054149, and Precision by +0.018825.
2. The largest F1/Precision gain comes from E11 false-positive filtering. E12 mainly contributes Recall and small-tree recovery.
3. Small-tree missed errors drop most clearly: E3 primary decreases from 447 in raw baseline to 258 in E13_D. False positives also decrease from 830 to 652 after E11 filtering is added to E12.
4. E10/E12 increase false positives when used alone. E13_C has high Recall but too many false positives, so it is not suitable as the final method by itself.
5. Yes. `E13_D_best_E10_plus_E11_plus_E12` can be used as the current paper main method because it improves F1, Recall, and Precision over raw YOLO box + SAM2 while reducing small-tree misses and controlling false positives.
6. Since E13_D exceeds raw baseline, no fallback is needed. Remaining improvements should focus on retraining YOLO with stronger small-tree augmentation and boundary-aware SAM2 refinement.

## Recommendation

Use `E13_D_best_E10_plus_E11_plus_E12` as the final combined method and present E13_A/B/C/D as the module ablation table.

