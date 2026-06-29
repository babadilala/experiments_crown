# E11_false_positive_filter

## Purpose

E11 tests lightweight postprocessing on the main paper pipeline: YOLO predicted boxes + SAM2 masks. The base input is `E10_B_conf020_iou070`.

## Results

| method | F1 | Recall | Precision | FP | removed | E5 false positive |
|---|---:|---:|---:|---:|---:|---:|
| E10_B baseline | 0.844690 | 0.835052 | 0.854553 | 1420 | 0 | 1182 |
| E11_A mask area | 0.869701 | 0.834751 | 0.907706 | 848 | 575 | 610 |
| E11_B box-mask ratio | 0.874345 | 0.835052 | 0.917519 | 750 | 670 | 513 |
| E11_C shape | 0.874108 | 0.833951 | 0.918329 | 741 | 690 | 512 |
| E11_D conf-area joint | 0.874168 | 0.834751 | 0.917492 | 750 | 673 | 513 |
| E11_E combined | 0.874895 | 0.833650 | 0.920433 | 720 | 714 | 491 |

## Answers

1. The combined rule reduces false positives most: E5 false positive decreases from 1182 to 491.
2. Filtering sacrifices only a little Recall: 0.835052 to 0.833650 for the selected combined rule.
3. F1 improves from 0.844690 to 0.874895.
4. Removed instances are mostly tiny or low-fill masks: median removed mask area is 26 px and median mask-box ratio is 0.007849 for the combined rule.
5. There is a real small-tree risk because the filter removes small masks. The next version should add small-tree protection or manually inspect removed candidates before finalizing thesis figures.

## Recommendation

Select `E11_E_combined_fp_filter` as the current false-positive filtering module for YOLO+SAM2. Use it as the new postprocess baseline before boundary refinement.

