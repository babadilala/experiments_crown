# README: Exp6 Ablation, Exp7 Generalization, and Paper Result Collection

本文件说明实验 6 消融实验、实验 7 泛化测试，以及论文正式结果汇总的运行方法。

## 1. 实验目标

实验 6 用来验证本文方法中各模块是否真正有效。当前消融组为：

1. `A0_baseline_raw_box`：YOLO 原始框 + SAM2。
2. `A1_box_expand`：YOLO 扩框 + SAM2。
3. `A2_split`：粘连分离或中心点分离模块，当前没有找到独立预测目录，配置中暂时留空。
4. `A3_full`：当前 Full 方法，即 YOLO + SAM2 + 小树召回 + 误检过滤。

实验 7 用来测试泛化能力。当前只有 benchmark source test；额外 target 区域数据暂未提供，因此脚本会先输出 source 结果，并在日志中说明 target 缺失。

## 2. 配置文件

```text
configs/exp6_ablation.yaml
configs/exp7_generalization.yaml
```

Exp6 当前使用的预测来源：

```text
A0: 04_predictions/E05_B_yolo_raw_box_sam2
A1: 04_predictions/E05_C_yolo_expand15_box_sam2
A2: empty
A3: 04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12
```

Exp7 当前使用的预测来源：

```text
source_test: 04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12
target_test: empty
```

## 3. 脚本说明

```text
scripts/check_exp6_exp7_project_status.py
```

检查 benchmark 图像、GT、Exp5 预测、Full 预测、错误分析文件和额外区域数据是否存在。

```text
scripts/run_exp6_ablation.py
scripts/plot_exp6_ablation.py
scripts/make_exp6_case_figures.py
```

运行实验 6 消融评测、绘制消融图表、生成消融典型案例图。

```text
scripts/run_exp7_generalization.py
scripts/plot_exp7_generalization.py
```

运行实验 7 泛化评测并绘制泛化图。target 数据缺失时只输出 source 结果。

```text
scripts/collect_all_experiment_results.py
scripts/make_paper_figures.py
```

汇总实验 0-7 相关表格，并生成论文正式图片。

## 4. 完整运行顺序

建议使用 `crown-cuda` 环境：

```bash
conda activate crown-cuda
cd /home/yongjian/treedeeplearning/jiajiang/experiment/experiments_crown
```

按顺序运行：

```bash
python scripts/check_exp6_exp7_project_status.py --root /home/yongjian/treedeeplearning/jiajiang/experiment/experiments_crown
python scripts/run_exp6_ablation.py --config configs/exp6_ablation.yaml
python scripts/plot_exp6_ablation.py --summary results/tables/ablation_summary.csv --error results/tables/ablation_error_counts.csv
python scripts/make_exp6_case_figures.py --config configs/exp6_ablation.yaml --metrics results/tables/ablation_results_per_image.csv
python scripts/run_exp7_generalization.py --config configs/exp7_generalization.yaml
python scripts/plot_exp7_generalization.py --summary results/tables/generalization_summary.csv
python scripts/collect_all_experiment_results.py --root /home/yongjian/treedeeplearning/jiajiang/experiment/experiments_crown
python scripts/make_paper_figures.py --root /home/yongjian/treedeeplearning/jiajiang/experiment/experiments_crown
```

## 5. 输出文件

项目状态报告：

```text
results/logs/exp6_exp7_project_status.txt
```

实验 6 表格：

```text
results/tables/ablation_results_per_image.csv
results/tables/ablation_summary.csv
results/tables/ablation_summary.xlsx
results/tables/ablation_error_counts.csv
results/logs/exp6_ablation_log.txt
```

实验 6 图：

```text
results/figures/ablation_metrics_bar.png
results/figures/ablation_metrics_bar.pdf
results/figures/ablation_f1_recall_precision.png
results/figures/ablation_error_counts.png
results/figures/ablation_module_gain.png
results/previews/ablation_cases/
```

实验 7 表格和图：

```text
results/tables/generalization_per_image.csv
results/tables/generalization_summary.csv
results/tables/generalization_summary.xlsx
results/figures/generalization_metrics.png
results/figures/generalization_drop.png
results/logs/generalization_log.txt
```

如果没有 target 数据，`generalization_drop.png` 不会生成，原因记录在：

```text
results/logs/generalization_plot_log.txt
```

论文汇总表：

```text
results/tables/all_experiment_summary.xlsx
results/tables/main_results_table.csv
results/tables/ablation_table.csv
results/tables/error_analysis_table.csv
results/tables/generalization_table.csv
results/logs/all_results_collect_log.txt
```

论文正式图片：

```text
results/figures/paper_figures/framework_pipeline.png
results/figures/paper_figures/main_results.png
results/figures/paper_figures/box_strategy.png
results/figures/paper_figures/model_comparison.png
results/figures/paper_figures/error_analysis.png
results/figures/paper_figures/ablation.png
results/figures/paper_figures/generalization.png
```

## 6. 当前缺失说明

1. `A2_split` 当前没有找到独立预测目录，因此 Exp6 会跳过该组，不伪造结果。
2. Exp7 target 区域图像、GT 和预测结果当前为空，因此只能报告 source benchmark 结果。
3. 本流程只读取已有实验结果，不移动、不删除、不覆盖实验 0-5 的原始结果。

## 7. 文件保护说明

本流程只新增或更新：

```text
configs/
scripts/
results/
```

不会删除已有结果。如果以后确实需要删除文件，请先移动到回收站文件夹，并在处理重要目录前人工确认。
