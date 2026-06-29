# E03_B_expand15_cellpose_sam

- 实验目的：在 E02 选出的最佳框策略下评测 Cellpose-SAM。
- 实验编号保留 expand15，但实际采用框策略：raw_box。原因：E02_summary.csv 中 raw_box 的 F1/Dice 最高。
- 唯一变量：model = Cellpose-SAM。
- 运行状态：finished。
- 主要结果：IoU=0.774404，Dice=0.872431，Precision=0.000897，Recall=0.000200，F1=0.000327，match_rate=0.000200，truncation_errors=2354。
- 失败现象：无运行失败；但 Cellpose-SAM 在当前 bbox crop 设置下大量框未产生有效 mask，匹配性能很低。
- 下一步：若继续研究 Cellpose-SAM，需要调参或改用更适合 bbox crop 的调用方式；当前不推荐作为主模型。
