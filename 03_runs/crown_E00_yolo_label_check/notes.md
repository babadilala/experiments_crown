# E00_yolo_label_check

- 实验目的：检查 YOLO 数据与标签是否满足后续 YOLO 检测基线实验要求。
- 唯一变量：无模型变量；仅检查标签一致性。
- 运行状态：finished。
- 主要结果：YOLO det/seg label 均为 class 0，没有把 Eucalyptus/eucalyptus 大小写差异拆成多类。
- 关键问题：当前外部 YOLO label 只覆盖 benchmark_v1 的 59/155 张图；96 张 benchmark 图缺少 YOLO label。
- 关键问题：59 张覆盖图中有 42 张 YOLO label 数量与 benchmark bbox/polygon 数量不一致。
- 结论：标签类别映射是正确的，但当前外部 YOLO label 不能直接作为完整 benchmark_v1 的 YOLO 检测训练/评测标签。
- 下一步：从 benchmark_v1/bboxes 重新导出完整单类别 YOLO det label，或补齐现有 YOLO label 后再做 YOLO 检测基线。
