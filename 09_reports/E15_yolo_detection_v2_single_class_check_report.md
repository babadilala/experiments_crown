# E15 YOLO 数据与划分质量检查报告

## 结论

- 当前数据集：`01_data/yolo_detection_v2_single_class`。
- 图像数：155，目标框数：9991。
- 当前 YOLO 类别数：2，其中 `eucalyptus_truncated` 占比 0.0000。
- 小框阈值：bbox area <= 2736.0 px，小框占比 0.5002。
- 高密度图像阈值：每图 bbox_count >= 82.5。
- 同源切片跨 split 的 source 数：2/2。
- train/val/test 相邻网格泄漏风险对数：130。
- train/test 直接相邻网格泄漏风险对数：0。

当前 `yolo_detection_v2_single_class` 的相邻网格跨 split 情况如上。train/test 直接相邻对越多，评估越可能偏乐观；如果 train/test 直接相邻为 0，则泛化评估会更可信。

## 建议

1. 重建 `yolo_detection_v2_single_class`，类别统一为 `0: eucalyptus`。
2. `truncated`、`uncertain` 不作为 YOLO 类别，保留到错误分析表中。
3. 采用 source/region-blocked split，而不是随机切片 split。
4. val/test 与 train 之间最好留出至少一行或一列空间缓冲，减少相邻图块泄漏。
5. 训练 YOLO26m/YOLO26m-OBB 前，先用 v2 数据集重新建立可信 baseline。

## 输出文件

- `05_metrics/E15_yolo_data_training_optimization/v2_single_class_check/yolo_dataset_quality_summary.csv`
- `05_metrics/E15_yolo_data_training_optimization/v2_single_class_check/yolo_v1_split_summary.csv`
- `05_metrics/E15_yolo_data_training_optimization/v2_single_class_check/yolo_v1_source_split_summary.csv`
- `05_metrics/E15_yolo_data_training_optimization/v2_single_class_check/yolo_v1_spatial_leakage_pairs.csv`
- `05_metrics/E15_yolo_data_training_optimization/v2_single_class_check/recommended_region_split_preview.csv`
