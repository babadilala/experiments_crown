# E12_small_tree_recall_enhancement

## Purpose

E12 tests whether lowering YOLO confidence only for small bbox candidates can improve small-tree recall in the main YOLO predicted box + SAM2 pipeline.

Small-tree proxy: predicted YOLO bbox area. The threshold is computed from the predicted bbox distribution.

Actual threshold used: `bbox_area <= 2860.0 px`, the 50th percentile of `E10_C_conf015_iou070_yolo` predicted boxes.

## Results

| method | normal_conf | small_conf | F1 | Recall | Precision | TP | FP | FN | E3 primary | E3 multilabel | E5 false positive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E10_B baseline | 0.20 | 0.20 | 0.844690 | 0.835052 | 0.854553 | 8343 | 1420 | 1648 | 336 | 1257 | 1182 |
| E12_A | 0.25 | 0.15 | 0.840594 | 0.846862 | 0.834418 | 8461 | 1679 | 1530 | 276 | 1046 | 1426 |
| E12_B | 0.20 | 0.15 | 0.839044 | 0.857772 | 0.821117 | 8570 | 1867 | 1421 | 255 | 1035 | 1601 |

## Answers

1. Yes. Small-box low-conf retention improves Recall: E12_A reaches 0.846862 and E12_B reaches 0.857772, both above E10_B's 0.835052.
2. Yes. Small-tree missed errors decrease from E10_B's E3 primary 336 / multilabel 1257 to E12_A 276 / 1046 and E12_B 255 / 1035.
3. Yes. False positives increase clearly: E5 rises from 1182 to 1426 in E12_A and 1601 in E12_B.
4. Yes. E12 should be combined with E11 false-positive filtering. Standalone E12 improves Recall but lowers Precision and F1.
5. The best E13 candidate is `E12_B_small_box_keep_strategy + E11_E_combined_fp_filter`, because E12_B gives the strongest Recall and smallest E3 errors. `E12_A + E11_E` is the safer fallback if E13 shows FP remains too high.

## Recommendation

Do not select standalone E12 as the final method. Use E12 as a recall-enhancement branch and test it together with E11 in E13.

