# E04 YOLO Detection Baseline

Purpose: train or reproduce a two-class YOLO detection baseline using benchmark_v1 labels exported from manual bbox annotations.

Unique variable: YOLO predicted detection boxes, with class 0 as `eucalyptus` and class 1 as `eucalyptus_truncated`.

Dataset: `01_data/yolo_detection_v1/`, built from `benchmark_v1/images` and `benchmark_v1/yolo_det_labels_truncated_cls`.

Status: finished.

Expected outputs:

- YOLO training outputs: `03_runs/crown_E04_yolo_detection_baseline/train/`
- YOLO prediction boxes: `04_predictions/E04_yolo_detection_baseline/bboxes/`
- Detection metrics: `05_metrics/E04_yolo_detection/`
- Detection previews: `06_visualizations/E04_yolo_detection/preview/`

Main results:

- YOLO test Precision: 0.7426
- YOLO test Recall: 0.7043
- YOLO test mAP50: 0.7555
- YOLO test mAP50-95: 0.4769
- Class-aware bbox F1 against benchmark: 0.6673
- Class-agnostic bbox F1 for SAM prompts: 0.8345

Known issue:

- The first Ultralytics run wrote raw artifacts under `runs/detect/...` because of relative `project` handling. The reusable command and script were updated to use absolute paths. Official checkpoint copies are in `08_weights/checkpoints/E04_yolo_detection_baseline/`.
