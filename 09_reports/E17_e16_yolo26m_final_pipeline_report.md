# E17：E16_B YOLO26m 接入最终实例分割链路验证

## 目的

本实验验证新训练的 `E16_B_yolo26m_single_class_512_pretrained` 检测器是否能替换当前最终方法中的 YOLO 检测器，并让完整实例分割结果超过 `E13_D_best_E10_plus_E11_plus_E12`。

主线仍然是：

`YOLO 预测框 -> SAM2 框内分割 -> E12 小树召回 -> E11 误检过滤`

## 实验组

| 实验 | 说明 |
|---|---|
| E17_A | E16_B YOLO conf=0.20 + SAM2 |
| E17_B | E16_B YOLO conf=0.15 候选框 + E12 小树保留 + SAM2 |
| E17_C | E17_B + E11 综合误检过滤 |

## 结果对比

| 方法 | F1 | Recall | Precision | E3 小树漏分 | E5 误检 |
|---|---:|---:|---:|---:|---:|
| E13_D 当前最优 | 0.879263 | 0.855370 | 0.904530 | 258 | 652 |
| E17_A | 0.861111 | 0.906015 | 0.820448 | 158 | 1588 |
| E17_B | 0.849459 | 0.912121 | 0.794854 | 133 | 1901 |
| E17_C | 0.870087 | 0.906316 | 0.836644 | 136 | 1349 |

## 关键发现

1. E16_B 的检测框接入 SAM2 后，最终分割 Recall 明显提高。
2. 小树漏分从 E13_D 的 258 降到 E17_C 的 136，说明 E16_B 对小树候选框确实更友好。
3. 但是 E5 false positive 从 652 上升到 1349，误检压力明显变大。
4. E11 过滤在 E17_C 中移除了 642 个实例，但仍不足以把 Precision 拉回 E13_D 水平。
5. E17_C 相比 E13_D：Recall +0.050946，Precision -0.067886，F1 -0.009176。

## 结论

E16_B 是一个高召回 YOLO 检测器，但当前直接替换进最终 YOLO+SAM2 链路后，不能超过 `E13_D`。主要原因不是漏检，而是新增检测框带来的 SAM2 误分割和 false positive 仍然过多。

因此，当前论文主方法仍建议保留：

`E13_D_best_E10_plus_E11_plus_E12`

E16_B 可以作为后续改进方向：需要更强的误检过滤、重新调高 YOLO conf，或训练时进一步控制 FP。

## 输出

- 汇总表：`05_metrics/E17_e16_yolo26m_final_pipeline/E17_e16_yolo26m_final_pipeline_summary.csv`
- 论文备用表：`05_metrics/final_tables/table_E17_e16_yolo26m_final_pipeline.csv`
- 预测结果：`04_predictions/E17_e16_yolo26m_final_pipeline/`
- 错误分析：`07_error_analysis/E17_e16_yolo26m_final_pipeline/`
- 运行日志：`03_runs/crown_E17_e16_yolo26m_final_pipeline/log.txt`
