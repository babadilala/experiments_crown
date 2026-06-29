# E00 数据准备与评测集构建

- 实验目的：建立统一、公平、可重复的单木树冠实例分割评测基础。
- 唯一变量：无模型变量；本实验只固定数据版本 benchmark_v1。
- 运行状态：finished
- 输出数据集：`01_data/benchmark_v1`
- 匹配图像/标注：155 张
- 实例总数：9991
- 缺少标注的图像：2 张
- 缺少图像的标注：0 个
- 主要结果：已生成 image、polygon、instance mask、bbox、manifest 和 dataset_stats。
- 失败现象：无；缺失配对文件已记录到 `01_data/benchmark_v1/missing_pairs.json`。
- 下一步：运行 E01 框引导必要性验证。
