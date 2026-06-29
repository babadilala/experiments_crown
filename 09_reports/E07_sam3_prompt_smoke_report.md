# E07 SAM3 Prompt Smoke Test Report

Date: 2026-05-25

## Purpose

Test SAM3 text prompts on a small benchmark_v1 sample before deciding whether to run full YOLO raw box + SAM3.

## Script

Implemented:

- `10_scripts/inference/run_sam3_text_prompts.py`

The script outputs benchmark-compatible:

- `masks/`
- `polygons/`
- `overlays/`
- `raw_outputs/`
- `prediction_index.csv`

It supports:

- `full_image`
- `yolo_box_crop`

## Tested Prompts

- `tree crown`
- `eucalyptus crown`
- `eucalyptus tree crown`

## Full-Image 10 Mixed Images

Command:

- `03_runs/crown_E07_A_sam3_prompt_smoke/command_10_mixed.txt`

Output:

- `04_predictions/E07_A_sam3_prompt_smoke_10_mixed/`
- `05_metrics/E07_sam3/E07_A_sam3_prompt_smoke_10_mixed_summary.csv`

Result:

- IoU: 0.854544
- Dice: 0.920484
- Precision: 0.988701
- Recall: 0.392377
- F1: 0.561798
- Matched / GT: 175 / 446

Observation:

- The first 6 / 10 images produced zero SAM3 masks.
- The last 4 / 10 images produced 1, 35, 69, and 72 masks.
- Scores were low, with best scores around 0.06 to 0.084.
- Lowering SAM3 processor confidence threshold to 0.0 was necessary; otherwise all 10 images returned zero masks.

## YOLO Box Crop Tiny Test

Command:

- `03_runs/crown_E07_A_sam3_prompt_smoke/command_yolo_crop_tiny.txt`

Output:

- `04_predictions/E07_A_yolo_crop_tiny/`
- `05_metrics/E07_sam3/E07_A_yolo_crop_tiny_summary.csv`

Result:

- F1: 0.0
- Predicted instances: 0

Observation:

- With only the first 5 YOLO boxes per image on 2 images, the current text prompts produced no crop-level masks.

## Decision

Do not run full YOLO raw box + SAM3 yet. The current three prompts are too unstable for full benchmark evaluation. Next, calibrate prompts and SAM3 API usage before full-scale inference.

Recommended next tests:

- Add broader prompts: `tree`, `canopy`, `eucalyptus tree`.
- Test SAM3 geometric prompt API with YOLO boxes instead of crop-only text prompting.
- Sweep score thresholds from 0.0 to 0.10 and inspect false positives visually.
