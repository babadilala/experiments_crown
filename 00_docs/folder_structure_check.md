# experiments_crown 文件夹结构检查报告

检查时间：2026-05-24 20:37:12 CST

## 1. 已存在的目录

项目根目录必需目录均已存在：

- `00_docs/`
- `01_data/`
- `02_configs/`
- `03_runs/`
- `04_predictions/`
- `05_metrics/`
- `06_visualizations/`
- `07_error_analysis/`
- `08_weights/`
- `09_reports/`
- `10_scripts/`

根目录必需文件检查：

- `README.md`：已存在
- `experiment_log.csv`：已存在

## 2. 缺失并已创建的目录

无。

本次检查没有发现缺失的必要目录，因此没有创建新的空目录。

## 3. 缺失但需要人工补充的文件

管理手册要求的必要文件目前没有缺失。

补充说明：`01_data/benchmark_v1/missing_pairs.json` 中记录了原始数据中有 2 张图像缺少对应标注，未纳入 `benchmark_v1`。这不影响当前 `benchmark_v1` 完整性，但如需扩大评测集，可后续人工补充对应标注。

## 4. benchmark_v1 数据完整性

`01_data/benchmark_v1/` 已存在，且包含管理手册要求的必要内容：

- `images/`：已存在，155 个文件
- `gt_polygons/`：已存在，155 个文件
- `gt_masks/`：已存在，155 个文件
- `bboxes/`：已存在，155 个文件
- `split_train.txt`：已存在
- `split_val.txt`：已存在
- `split_test.txt`：已存在
- `test_image_list.txt`：已存在
- `dataset_stats.csv`：已存在
- `README.md`：已存在

结论：`benchmark_v1` 当前可作为固定评测数据版本使用。

## 5. experiment_log 是否可用

`experiment_log.csv` 已存在并可用。

日志字段检查结果：

- 字段数：26
- 已包含字段：`experiment_id`、`experiment_name`、`stage`、`purpose`、`dataset_version`、`config_path`、`work_dir`、`checkpoint_path`、`prediction_dir`、`metrics_path`、`visualization_dir`、`box_strategy`、`model_name`、`main_variable`、`IoU`、`Dice`、`Precision`、`Recall`、`F1`、`match_rate`、`truncation_errors`、`adhesion_errors`、`status`、`conclusion`、`next_action`、`date`
- 当前记录数：1

结论：`experiment_log.csv` 可继续用于后续 E01-E07 实验记录。

## 6. 下一步建议

建议进入 E01：框引导必要性验证。

优先准备并运行三组可比较的 baseline：

- `E01_A_full_image`：全图直接分割
- `E01_B_raw_box`：原始检测框约束分割
- `E01_C_expand_box`：扩展检测框约束分割

每组实验应继续按管理手册保存：

- 运行记录：`03_runs/`
- 预测结果：`04_predictions/`
- 评测结果：`05_metrics/`
- 可视化结果：`06_visualizations/`
- 日志更新：`experiment_log.csv`
