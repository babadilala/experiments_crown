# E03_A_expand15_sam2

- 实验目的：在 E02 选出的最佳框策略下评测 SAM2，作为模型对比主基线。
- 实验编号保留 expand15，但实际采用框策略：raw_box。原因：E02_summary.csv 中 raw_box 的 F1/Dice 最高。
- 唯一变量：model = SAM2。
- 运行状态：finished。
- 主要结果：IoU=0.832374，Dice=0.907599，Precision=0.993357，Recall=0.987789，F1=0.990565，match_rate=0.987789。
- 失败现象：无；GPU 运行完成。
