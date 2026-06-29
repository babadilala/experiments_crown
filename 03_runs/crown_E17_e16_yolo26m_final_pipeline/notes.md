# E17_e16_yolo26m_final_pipeline

Purpose: use the E16_B single-class YOLO26m detector inside the full YOLO + SAM2 + E13 postprocess pipeline.

Baseline to beat:
- `E13_D_best_E10_plus_E11_plus_E12`
- F1=0.879263, Recall=0.855370, Precision=0.904530

Experiments:
- `E17_A_e16_yolo26m_conf020_sam2`: E16_B YOLO conf=0.20 + SAM2.
- `E17_B_e16_yolo26m_plus_E12_sam2`: E16_B YOLO conf=0.15 candidates + E12 small-box keep + SAM2.
- `E17_C_e16_yolo26m_plus_E12_E11_sam2`: E17_B + E11 combined false-positive filter.

Status: finished.

Commands:
- `sh 03_runs/crown_E17_e16_yolo26m_final_pipeline/command.txt`

Results:

| experiment | F1 | Recall | Precision | E3 small missed | E5 false positive |
|---|---:|---:|---:|---:|---:|
| E13_D current best | 0.879263 | 0.855370 | 0.904530 | 258 | 652 |
| E17_A | 0.861111 | 0.906015 | 0.820448 | 158 | 1588 |
| E17_B | 0.849459 | 0.912121 | 0.794854 | 133 | 1901 |
| E17_C | 0.870087 | 0.906316 | 0.836644 | 136 | 1349 |

Conclusion:
- E16_B improves final segmentation Recall strongly.
- E12 on top of E16_B further improves small-tree recall, but false positives increase heavily.
- E11 filtering removes 642 instances in E17_C and improves Precision, but FP remains much higher than E13_D.
- E17_C does not exceed E13_D: F1 is lower by 0.009176.

Decision:
- Keep `E13_D_best_E10_plus_E11_plus_E12` as the current paper main method.
- E16_B is a useful high-recall detector candidate, but it needs stronger false-positive filtering or detector threshold tuning before replacing the old detector in the final pipeline.
