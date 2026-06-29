# E01_C_expand15_box_sam2

- 实验目的：验证 bbox 扩展 15% 后的 SAM2 框内分割表现。
- 唯一变量：bbox expansion ratio = 15%。
- 数据版本：benchmark_v1。
- 模型：SAM2 hiera tiny checkpoint。
- 运行状态：finished。
- 主要结果：IoU=0.819320，Dice=0.899409，Precision=0.986894，Recall=0.979782，F1=0.983325，match_rate=0.979782。
- 失败现象：无；CUDA 当前不可用，使用 CPU。15% 扩框低于原始框，可能引入相邻冠层干扰。
