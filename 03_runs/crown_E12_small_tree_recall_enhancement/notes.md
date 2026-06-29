# E12_small_tree_recall_enhancement

Purpose: improve small-tree recall in the YOLO predicted box + SAM2 main pipeline without letting false positives grow too much.

Small-tree proxy: YOLO bbox area. The script computes the threshold from predicted bbox areas unless `--small-box-area-threshold` is provided.

Priority groups:
- `E12_A_low_conf_small_boxes`: normal boxes use conf 0.25; small boxes use conf 0.15.
- `E12_B_small_box_keep_strategy`: normal boxes use conf 0.20; small boxes use conf 0.15.

Planned groups:
- `E12_C_small_tree_second_pass`
- `E12_D_tile_overlap_inference`

Status: finished for priority groups A/B. C/D remain planned templates.

Result:
- Small box threshold: bbox_area <= 2860.0 px, computed from predicted YOLO bbox areas at the 50th percentile.
- `E12_A_low_conf_small_boxes`: F1=0.840594, Recall=0.846862, Precision=0.834418, E3 primary=276, E3 multilabel=1046, E5=1426.
- `E12_B_small_box_keep_strategy`: F1=0.839044, Recall=0.857772, Precision=0.821117, E3 primary=255, E3 multilabel=1035, E5=1601.

Conclusion: small-box low-confidence retention improves Recall and reduces small-tree missed errors, but false positives increase too much for standalone use. The best E13 candidate is E12_B combined with E11 false-positive filtering; E12_A is the safer fallback.

