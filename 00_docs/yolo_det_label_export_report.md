# YOLO Detection Label Export Report

Export time: 2026-05-25 15:04:57

## Class Mapping

- `0`: eucalyptus
- `1`: eucalyptus_truncated
- `uncertain`: not a YOLO class; retained only as an analysis attribute.

## Export Summary

- bbox files: 155
- exported label files: 155
- total boxes: 9991
- class 0 eucalyptus: 7637
- class 1 eucalyptus_truncated: 2354
- uncertain attribute count: 107
- missing images: 0

## Outputs

- labels: `01_data/benchmark_v1/yolo_det_labels_truncated_cls`
- class mapping: `01_data/benchmark_v1/yolo_class_mapping_truncated_cls.json`
- dataset yaml: `01_data/benchmark_v1/yolo_dataset_truncated_cls.yaml`
- per-image stats: `05_metrics/E00_export_yolo_det_labels/yolo_det_label_export_per_image.csv`
- summary: `05_metrics/E00_export_yolo_det_labels/yolo_det_label_export_summary.csv`
