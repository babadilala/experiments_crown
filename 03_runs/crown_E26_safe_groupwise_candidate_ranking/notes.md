# E26 Safe Groupwise Candidate Ranking

- 状态：finished
- 输入：E25已缓存的76,818个候选，不重新运行SAM2。
- 防泄漏：train训练、val选择模型和门控、test仅最终评价。
- 模块：delta回归、pairwise排序、小树/密度专家、安全门控回退raw。
- 目标：利用E25 oracle空间，同时保护E13_D的F1和Recall。


- E26_E最终：F1=0.869706，IoU=0.802621；论文条件=未满足。
- E26_F受约束门控：Val替换率上限25%，测试替换率19.3149%；F1=0.868988，IoU=0.802934。
- 最终结论：排序可改善匹配实例边界，但未超过E13_D，不能替换当前论文主方法。
