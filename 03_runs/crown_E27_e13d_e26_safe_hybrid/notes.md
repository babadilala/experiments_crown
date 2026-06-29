# E27 E13_D + E26 Safe Hybrid

- 状态：finished
- 主干：保留E13_D已经通过小树召回与误检过滤的实例集合。
- 改进：仅对高置信候选替换边界，不新增或删除实例。
- 防泄漏：train训练GPU排序器，val选择门控，region-blocked test只做最终评价。
- GPU：PyTorch双头MLP优先使用CUDA。


- 最佳混合组：E13_D + HGB/GPU consensus，F1=0.870736，IoU=0.800359。
