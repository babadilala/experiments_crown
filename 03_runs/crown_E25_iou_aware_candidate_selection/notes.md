# E25 IoU-aware Candidate Mask Selection

- 状态：finished
- 目的：在同一E10+E12检测框下生成多种轻微SAM2候选，由train-only IoU回归器选择边界最优候选。
- split：region-blocked train=90、val=23、test=42。
- 防泄漏：test GT不参与训练、模型选择或超参数选择；oracle仅作为分析上限。
- 候选：raw、0.97、1.03、1.05、中心正点、弱负点、raw+E23轻量精修。
- 正式比较：E13_D/E23/E25_A/E25_B/E25_C/E25_D均在42张region-blocked test上重评。
- 候选表：76,818行；候选生成失败图像：0。
- val选择模型：HistGradientBoostingRegressor。
- E25_B：F1=0.869300，IoU=0.801123，Dice=0.887654，Boundary-F1=0.763640。
- E25_C：F1=0.868941，IoU=0.801997，Dice=0.888197，Boundary-F1=0.761796。
- Oracle：IoU=0.812089，Dice=0.894506，Boundary-F1=0.788612，仅作为分析上限。
- 结论：正式版本未达到预设论文价值门槛；oracle增益明显而selector平均增益为负，主要瓶颈是selector排序能力。
- 已修复问题：首次汇总缺少可选`tabulate`依赖，已改为内置Markdown表格生成并成功重跑汇总；未安装额外依赖。
