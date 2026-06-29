# E00_export_yolo_det_labels

- 实验目的：从 `benchmark_v1/bboxes` 重新导出完整 YOLO detection labels。
- 唯一变量：类别映射规则。
- 类别映射：`0=eucalyptus`，`1=eucalyptus_truncated`。
- uncertain 处理：不作为 YOLO 类别，仅保留在导出统计中作为后续错误分析属性。
- 运行状态：finished。
- 主要结果：导出 155 个 label 文件，9991 个 bbox；class 0 共 7637 个，class 1 共 2354 个；uncertain 属性 107 个。
- 失败现象：无。
- 下一步：使用该完整 label 集构建 YOLO 检测 baseline 数据配置，并进行 YOLO 检测训练/复现实验。
