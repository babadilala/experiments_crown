# YOLO 数据与标签一致性检查报告

检查时间：2026-05-25 15:00:31

## 1. LabelMe/benchmark 标签归一化

- 原始标签统计：`{'Eucalyptus': 4103, 'Eucalyptus_truncated': 1405, 'Eucalyptus_uncertain': 57, 'eucalyptus': 3427, 'eucalyptus_truncated': 949, 'eucalyptus_uncertain': 50}`
- 小写归一化统计：`{'eucalyptus': 7530, 'eucalyptus_truncated': 2354, 'eucalyptus_uncertain': 107}`

结论：`Eucalyptus` 和 `eucalyptus` 仅为大小写差异，可统一为同一类 `eucalyptus`；`truncated` 和 `uncertain` 建议作为属性保留，不作为 YOLO 独立类别。

## 2. YOLO label 类别检查

- det label 文件数：59
- seg label 文件数：59
- det 类别统计：`{'0': 3294}`
- seg 类别统计：`{'0': 3294}`
- det 格式/类别错误数：0
- seg 格式/类别错误数：0

结论：已有 YOLO label 均为 class `0`，没有把大小写标签错误拆成多类。

## 3. 与 benchmark_v1 配对情况

- benchmark_v1 图像数：155
- 有 YOLO det label 的 benchmark 图像数：59
- 有 YOLO seg label 的 benchmark 图像数：59
- 缺少 YOLO det label 的 benchmark 图像数：96
- 缺少 YOLO seg label 的 benchmark 图像数：96

结论：当前外部 YOLO label 只覆盖 benchmark_v1 的一部分，不能直接作为 155 张固定测试集的完整 YOLO 训练/评测标签。

## 4. 数量与框一致性

- YOLO 覆盖子集中 GT 实例数：3589
- det 数量与 benchmark bbox 数量不一致的文件数：42
- seg 数量与 benchmark polygon 数量不一致的文件数：42
- YOLO det 框与 benchmark bbox 平均 IoU < 0.95 的文件数：57

详见：`05_metrics/E00_yolo_label_check/yolo_label_consistency_per_file.csv`。

## 5. 后续建议

1. 后续 YOLO 检测训练必须使用单类别配置：`names: [eucalyptus]`，所有相关标签映射为 class `0`。
2. 需要为 benchmark_v1 的 155 张图补齐 YOLO det label，或从 benchmark_v1 的 `bboxes/` 重新导出完整 YOLO det 标签。
3. 如果目标是做 YOLO 检测基线，应区分两类数据：训练/验证数据和固定测试 benchmark；不要只用当前 59 个外部 label 代表整个 benchmark。
4. `truncated`、`uncertain` 不进入 YOLO 类别，只进入数据统计与错误分析。
