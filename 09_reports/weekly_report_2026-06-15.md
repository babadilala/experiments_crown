# 周报：桉树林单木树冠实例分割实验进展

日期：2026-06-15

## 一、本周工作概述

本周主要围绕论文实验补充和结果整理开展工作，重点完成了三件事：

1. 补充中文期刊对比实验方法；
2. 完成实验 6 消融实验和实验 7 泛化测试框架；
3. 统一整理论文表格、图片和结果汇总文件。

目前实验体系已经从原来的主方法实验，扩展到“对比实验 + 消融实验 + 泛化测试 + 论文图表整理”的完整论文实验结构。

## 二、对比实验补充

本周在已有对比方法 U-Net、Mask R-CNN、YOLO-seg、SAM2 box、Ours 的基础上，新增了两个方法：

- DeepLabV3+；
- ZS-TreeSeg。

其中 DeepLabV3+ 已完成训练、推理和统一评测。ZS-TreeSeg 因当前缺少官方代码、配置和权重，已先完成接口脚本和结果转换脚本，并在日志中明确记录缺失情况。

最新 7 方法对比结果如下：

| 方法 | Precision | Recall | F1 |
|---|---:|---:|---:|
| U-Net | 0.4754 | 0.1006 | 0.1660 |
| DeepLabV3+ | 0.5036 | 0.1246 | 0.1998 |
| Mask R-CNN | 0.8273 | 0.9180 | 0.8703 |
| YOLO-seg | 0.8339 | 0.9208 | 0.8752 |
| SAM2 box | 0.8271 | 0.8368 | 0.8319 |
| ZS-TreeSeg | 0.0000 | 0.0000 | 0.0000 |
| Ours | 0.9052 | 0.8560 | 0.8799 |

结论：本文方法 Ours 的 Precision 和 F1 最高，说明误检控制和综合性能最好；YOLO-seg 的 Recall 最高，但误检更多。DeepLabV3+ 比 U-Net 略好，但语义分割方法在高密度冠层中仍难以拆分单木实例。

## 三、实验 6 消融实验

本周完成了实验 6 消融实验配置、评测脚本、可视化脚本和案例图生成。

当前消融组包括：

- A0：YOLO raw box + SAM2；
- A1：YOLO expand box + SAM2；
- A2：split 模块，当前没有找到独立预测结果，暂时跳过；
- A3：Full 方法，即 YOLO + SAM2 + 小树召回 + 误检过滤。

实验 6 结果如下：

| 方法 | Precision | Recall | F1 |
|---|---:|---:|---:|
| A0 baseline raw box | 0.8865 | 0.8019 | 0.8421 |
| A1 box expand | 0.8810 | 0.7978 | 0.8373 |
| A3 full | 0.9052 | 0.8560 | 0.8799 |

结论：Full 方法明显优于 baseline，说明“小树召回 + 误检过滤”的组合是有效的。单独扩框没有提升效果，反而降低了 F1。

## 四、实验 7 泛化测试

本周创建了实验 7 泛化测试配置和脚本。

当前情况是：

- source benchmark 数据完整；
- target 额外区域数据暂未提供；
- 因此目前只完成 source_test 评测。

source_test 结果：

| 数据集 | Precision | Recall | F1 |
|---|---:|---:|---:|
| source_test | 0.9052 | 0.8560 | 0.8799 |

后续如果补充额外区域图像、GT 和预测结果，只需要在 `configs/exp7_generalization.yaml` 中填写 target 路径，然后重新运行实验 7 脚本即可。

## 五、论文结果整理

本周已统一生成论文需要的表格和图片。

主要表格包括：

- `results/tables/compare_summary.xlsx`
- `results/tables/ablation_summary.xlsx`
- `results/tables/generalization_summary.xlsx`
- `results/tables/all_experiment_summary.xlsx`
- `results/tables/main_results_table.csv`
- `results/tables/ablation_table.csv`
- `results/tables/error_analysis_table.csv`
- `results/tables/generalization_table.csv`

主要图片包括：

- `results/figures/compare_metrics_bar.png`
- `results/figures/ablation_metrics_bar.png`
- `results/figures/ablation_module_gain.png`
- `results/figures/generalization_metrics.png`
- `results/figures/paper_figures/framework_pipeline.png`
- `results/figures/paper_figures/main_results.png`
- `results/figures/paper_figures/box_strategy.png`
- `results/figures/paper_figures/model_comparison.png`
- `results/figures/paper_figures/error_analysis.png`
- `results/figures/paper_figures/ablation.png`
- `results/figures/paper_figures/generalization.png`

同时生成了消融实验典型案例图：

- `results/previews/ablation_cases/`

## 六、本周重要说明

1. ZS-TreeSeg 当前只是接口占位，不代表真实性能。
2. 实验 6 中 A2 split 没有独立预测结果，因此暂时跳过。
3. 实验 7 目前缺少 target 区域数据，因此暂时只能报告 source benchmark 结果。
4. 本周没有删除已有实验结果；不需要保留的旧 `generalization_drop.png` 已移动到回收站目录。

## 七、下周计划

下周建议重点做以下工作：

1. 如果导师需要 ZS-TreeSeg 对比，补充 ZS-TreeSeg 官方代码、权重和配置后重新评测。
2. 如果要完成实验 7 泛化，需要补充额外区域图像、GT 标注和对应预测结果。
3. 根据论文格式进一步美化 `paper_figures` 中的图。
4. 整理消融实验和对比实验的论文文字说明。
5. 重点解释本文方法为什么不是简单拼接 YOLO 和 SAM2，而是通过错误分析后加入小树召回和误检过滤。

## 八、本周结论

本周完成了论文实验体系的关键补充。当前结果表明，本文 Ours 方法在综合 F1 和 Precision 上优于 U-Net、DeepLabV3+、Mask R-CNN、YOLO-seg 和 SAM2 box。消融实验进一步证明，最终提升主要来自小树召回增强和误检过滤的组合，而不是简单扩框。

总体来看，当前实验已经具备支撑论文“方法有效性、对比优势、模块贡献”的核心证据。
