# E04 YOLO Detection Baseline Report

Date: 2026-05-25

## Purpose

Train a two-class YOLO detection baseline from `benchmark_v1` manual bbox labels and check whether YOLO predicted boxes are strong enough to drive downstream SAM box-guided segmentation.

## Dataset

- Source images: `01_data/benchmark_v1/images`
- Source labels: `01_data/benchmark_v1/yolo_det_labels_truncated_cls`
- YOLO dataset: `01_data/yolo_detection_v1`
- Classes:
  - `0`: eucalyptus
  - `1`: eucalyptus_truncated
- Split: 108 train, 23 val, 24 test, generated deterministically because benchmark train/val split files were empty.

## Outputs

- Config: `02_configs/E04_yolo_detection/E04_yolo_detection_baseline.py`
- Run: `03_runs/crown_E04_yolo_detection_baseline`
- Checkpoint: `08_weights/checkpoints/E04_yolo_detection_baseline/best.pt`
- Predictions: `04_predictions/E04_yolo_detection_baseline`
- Metrics: `05_metrics/E04_yolo_detection`
- Preview: `06_visualizations/E04_yolo_detection/preview`

## YOLO Validation Metrics

From YOLO test validation:

- Precision: 0.7426
- Recall: 0.7043
- mAP50: 0.7555
- mAP50-95: 0.4769

## Box Quality Against benchmark_v1

Class-aware matching:

- Precision: 0.6938
- Recall: 0.6428
- F1: 0.6673
- Mean matched IoU: 0.8375
- False positives: 2834
- Missed boxes: 3569
- Box too small: 191
- Box too large: 548
- Box shifted: 9

Class-agnostic matching for downstream SAM prompts:

- Precision: 0.8677
- Recall: 0.8038
- F1: 0.8345

## Conclusion

YOLO boxes are usable as downstream SAM prompts, but they are not yet equivalent to manual boxes. The class-agnostic F1 is much higher than class-aware F1, indicating that part of the error comes from distinguishing `eucalyptus` vs `eucalyptus_truncated`, while the box localization itself is often acceptable. The next experiment should run SAM2 with YOLO raw boxes and YOLO expanded boxes, then compare whether expansion can recover missed or slightly undersized detections.

## Note

The first training run caused Ultralytics to place raw training artifacts under `runs/detect/...` because its `project` argument received a relative path. The reusable script and saved command were updated to use absolute output paths. The official experiment outputs and copied checkpoint are stored in the required `experiments_crown` folders above.
