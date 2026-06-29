# E01_B_raw_box_sam2

- 实验目的：验证原始检测框约束下的 SAM2 框内分割表现。
- 唯一变量：prompt strategy = raw bbox。
- 数据版本：benchmark_v1。
- 模型：SAM2 hiera tiny checkpoint。
- 运行状态：finished。
- 主要结果：IoU=0.832389，Dice=0.907607，Precision=0.993357，Recall=0.987789，F1=0.990565，match_rate=0.987789。
- 失败现象：无；CUDA 当前不可用，使用 CPU。原始框引导显著提升召回和 F1。
