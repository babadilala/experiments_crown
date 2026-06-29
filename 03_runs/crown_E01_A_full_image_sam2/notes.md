# E01_A_full_image_sam2

- 实验目的：验证不使用检测框时，SAM2 全图直接分割的基线表现。
- 唯一变量：prompt strategy = full image, no bbox。
- 数据版本：benchmark_v1。
- 模型：SAM2 hiera tiny checkpoint。
- 运行状态：finished。
- 主要结果：IoU=0.769125，Dice=0.866132，Precision=0.726224，Recall=0.390551，F1=0.507941，match_rate=0.390551。
- 失败现象：无；CUDA 当前不可用，使用 CPU。全图直接分割召回较低，漏分明显。
