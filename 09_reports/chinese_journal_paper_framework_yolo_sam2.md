# 中文期刊论文章节框架：基于无人机 RGB 影像的桉树林单木树冠实例分割

说明：当前环境未发现可调用的 `academic-research-suite` 工具，因此本框架基于项目内已有实验结果和报告手工整理。论文主线围绕“YOLO 检测框 + SAM2 框内精细分割”展开。

## 题目建议

题目 1：

基于 YOLO 框约束与 SAM2 精细分割的无人机 RGB 桉树林单木树冠实例分割方法

题目 2：

面向高密度桉树林的 YOLO-SAM2 单木树冠实例分割及误差驱动优化

题目 3：

融合小树召回与误检过滤的无人机 RGB 桉树林单木树冠实例分割

推荐使用题目 1。它最直接体现主线：先检测框定位，再框内精细分割。

## 摘要框架

研究背景：

无人机 RGB 影像可为人工林单木树冠提取提供高分辨率数据来源，但高密度桉树林存在树冠相互遮挡、边界粘连、小树目标弱、光照纹理复杂等问题，导致传统语义分割或端到端实例分割方法难以同时保证召回率和精度。

研究目的：

提出一种基于 YOLO 检测框约束和 SAM2 框内精细分割的单木树冠实例分割方法，提高高密度桉树林中单木树冠识别与分割精度。

方法：

首先利用 YOLO 预测树冠候选检测框，将全图分割问题转化为框内局部分割问题；然后将检测框作为 SAM2 的 box prompt 生成树冠实例 mask；进一步根据错误分析结果，设计小树召回增强策略和轻量误检过滤策略，缓解小树漏检和无效 mask 传播问题。

结果：

在 155 张 benchmark 测试影像、9991 个树冠实例上，本文方法取得 Precision 0.9052、Recall 0.8560、F1 0.8799，F1 高于 U-Net、DeepLabV3+、Mask R-CNN、YOLO-seg 和 SAM2 box 基线。消融实验表明，Full 方法相比 YOLO raw box + SAM2 baseline 的 F1 从 0.8421 提升至 0.8799。

结论：

YOLO 检测框约束能够有效限定 SAM2 的分割空间，小树召回增强与误检过滤的组合进一步提升了复杂冠层下的实例分割性能。该方法可为桉树林单木尺度结构提取和人工林经营监测提供技术支持。

关键词：

无人机遥感；RGB 影像；桉树林；单木树冠；实例分割；YOLO；SAM2

## 1 引言

### 1.1 研究背景

建议写作要点：

- 桉树林是重要人工林类型，单木树冠信息对林分密度估计、蓄积量估算、生长监测和经营管理有价值。
- UAV RGB 影像具有分辨率高、成本低、获取灵活等优势。
- 单木树冠实例分割比单纯树冠覆盖提取更难，需要同时判断“哪里是树冠”和“每一棵树冠的边界”。

### 1.2 现有方法不足

建议按三类方法展开：

1. 传统图像处理和面向对象方法：
   对光照、纹理和冠层密度敏感，泛化能力有限。

2. 语义分割方法：
   U-Net、DeepLabV3+ 可以提取树冠区域，但不能天然区分单木实例。本项目中 U-Net F1 为 0.1660，DeepLabV3+ F1 为 0.1998，说明在高密度冠层中实例拆分能力不足。

3. 实例分割和检测分割方法：
   Mask R-CNN、YOLO-seg 可直接输出实例，但在高密度、小目标和误检控制方面仍存在不足。YOLO-seg Recall 较高，为 0.9208，但 Precision 仅 0.8339，说明召回强但误检较多。

### 1.3 本文思路

核心逻辑：

不让 SAM2 在整张复杂影像中直接寻找所有树冠，而是先用 YOLO 给出树冠大致位置，再让 SAM2 在检测框内进行精细分割。

可写成：

本文将单木树冠实例分割分解为“候选树冠定位”和“框内精细分割”两个阶段。YOLO 负责预测树冠检测框，SAM2 负责在检测框约束下生成实例 mask。针对错误分析发现的小树漏检和误检问题，进一步引入小树召回增强和误检过滤模块。

### 1.4 主要贡献

建议写成 3 点：

1. 提出一种面向高密度桉树林 UAV RGB 影像的 YOLO-SAM2 框约束实例分割流程，将全图直接分割转化为检测框约束下的局部分割。
2. 基于错误分析设计小树召回增强和误检过滤策略，在提高小树召回的同时控制无效 mask 传播。
3. 构建了系统的对比实验和消融实验，验证本文方法相较 U-Net、DeepLabV3+、Mask R-CNN、YOLO-seg 和 SAM2 box 基线具有更优综合性能。

## 2 材料与方法

### 2.1 研究区与数据来源

建议内容：

- 数据类型：无人机 RGB 正射影像。
- 对象：高密度桉树林。
- 测试集：benchmark_v1。
- 测试图像数量：155 张。
- GT 实例数量：9991 个树冠实例。

建议表格：

表 1 数据集划分与标注统计

可引用：

- `01_data/benchmark_v1/images`
- `01_data/benchmark_v1/gt_polygons`
- `results/tables/dataset_compare_stats.csv`

### 2.2 数据标注与预处理

建议内容：

- 原始标注为树冠 polygon。
- 检测任务中统一为 eucalyptus 单类别。
- `truncated`、`uncertain` 等信息不作为 YOLO 类别，而保留用于后续错误分析。
- 为不同对比方法转换不同格式：
  U-Net/DeepLabV3+ 使用二值语义 mask；Mask R-CNN 使用 COCO 实例格式；YOLO-seg 使用 YOLO polygon 格式。

### 2.3 方法总体框架

这是论文方法主图位置。

建议图：

图 1 本文方法流程图

已有图片：

`results/figures/paper_figures/framework_pipeline.png`

推荐流程：

UAV RGB 影像 -> YOLO 检测树冠候选框 -> 自适应小树召回 -> SAM2 框内精细分割 -> 形态与置信度误检过滤 -> 单木树冠实例 mask

### 2.4 YOLO 树冠检测框生成

建议内容：

- YOLO 用于预测树冠候选框。
- 检测框是后续 SAM2 的空间约束。
- 该步骤决定后续分割的候选范围，框漏检会导致后续无法恢复对应树冠。

可以强调：

本文不是直接用 YOLO 输出最终树冠 mask，而是用 YOLO 作为定位器，为 SAM2 提供高质量框提示。

### 2.5 SAM2 框内树冠精细分割

建议内容：

- 将 YOLO 检测框作为 SAM2 box prompt。
- 每个检测框对应一个候选单木树冠实例。
- 相比全图分割，框约束减少了搜索空间，有利于降低高密度冠层干扰。

建议对比：

- SAM2 box baseline：Precision 0.8271，Recall 0.8368，F1 0.8319。
- Ours：Precision 0.9052，Recall 0.8560，F1 0.8799。

### 2.6 小树召回增强策略

对应实验：E12。

写作逻辑：

错误分析发现小树漏检在复杂错误中频繁出现，因此对小框或低置信小树候选进行适度保留。

建议表达：

对检测框面积较小的候选目标降低置信度门槛，以避免小树在检测阶段被过早过滤。该策略可提高 Recall，但单独使用会引入更多 false positive，因此需要与后续误检过滤联合使用。

相关结果：

- E12 单独使用提高 Recall，但 Precision 下降。
- E13_C Recall 达到 0.8578，但 Precision 降至 0.8211。

### 2.7 误检过滤策略

对应实验：E11。

写作逻辑：

降低 YOLO 置信度和保留小框会带来更多候选框，SAM2 会对错误框也生成 mask，因此需要在 SAM2 输出后进行轻量过滤。

可写规则：

- mask 面积过小或过大；
- mask 与 bbox 面积比例异常；
- 形状过细长或破碎；
- YOLO 置信度低且 mask 形态异常。

相关结果：

- E11_E combined filter 将 E5 false positive 从 1182 降至 491。
- F1 从 E10_B 的 0.8447 提升到 0.8749。

### 2.8 评价指标

建议指标：

- Precision
- Recall
- F1
- IoU
- Dice
- Match Rate
- TP、FP、FN

实例匹配规则：

预测实例与 GT 实例按 IoU 最大进行一对一匹配，IoU 阈值设为 0.5。

## 3 实验设计

### 3.1 对比实验设计

对比方法：

1. U-Net
2. DeepLabV3+
3. Mask R-CNN
4. YOLO-seg
5. SAM2 box
6. ZS-TreeSeg
7. Ours

注意：

ZS-TreeSeg 当前缺少官方代码、权重和配置，因此为接口占位结果，不建议在正式论文中作为有效数值比较，除非后续补齐并重跑。

建议表格：

表 2 不同方法对比实验设置

### 3.2 框策略实验

对应 E09。

实验目的：

验证 YOLO 框扩展是否能改善树冠截断。

核心结论：

扩框会降低截断错误比例，但会引入边界异常和相邻冠层干扰，导致 F1 下降。因此最终方法不采用简单扩框作为主模块。

### 3.3 YOLO 阈值与 NMS 实验

对应 E10。

实验目的：

寻找最适合 SAM2 后续分割的 YOLO 检测阈值。

核心结果：

- raw baseline F1：0.8413
- conf=0.20, IoU=0.70 F1：0.8447
- conf=0.15 Recall 更高，但 Precision 明显下降

结论：

conf=0.20 是较平衡的候选框生成策略。

### 3.4 错误分析实验

对应 E08/E04_error_analysis。

错误类型：

- E1_truncation
- E2_adhesion
- E3_missed_small_tree
- E4_boundary_error
- E5_false_positive

当前错误分析结果：

| 错误类型 | primary ratio |
|---|---:|
| E1_truncation | 52.1450% |
| E2_adhesion | 2.4122% |
| E3_missed_small_tree | 3.4523% |
| E4_boundary_error | 15.1957% |
| E5_false_positive | 26.7947% |

写作重点：

主要问题不是粘连，而是截断、误检和边界异常。因此本文后续重点放在框质量、小树召回和误检过滤，而不是优先做粘连分离。

### 3.5 消融实验

对应 Exp6/E13。

消融组：

- A0 baseline raw box
- A1 box expand
- A3 full

A2 split 当前无独立预测目录，正式论文中如果没有结果，建议不放数值表，或说明该模块未纳入最终方法。

消融结果：

| 方法 | Precision | Recall | F1 |
|---|---:|---:|---:|
| A0 baseline raw box | 0.8865 | 0.8019 | 0.8421 |
| A1 box expand | 0.8810 | 0.7978 | 0.8373 |
| A3 full | 0.9052 | 0.8560 | 0.8799 |

结论：

Full 方法相对 A0 提升明显，说明最终提升来自小树召回增强与误检过滤的互补作用，而不是简单扩框。

### 3.6 泛化测试

对应 Exp7。

当前状态：

仅完成 source benchmark 测试，target 区域数据尚未提供。

当前结果：

| 数据集 | Precision | Recall | F1 |
|---|---:|---:|---:|
| source_test | 0.9052 | 0.8560 | 0.8799 |

建议：

如果中文期刊要求泛化验证，后续需要补充额外区域测试数据。否则可以将本节改为“方法稳定性分析”或在讨论中说明当前限制。

## 4 结果与分析

### 4.1 不同方法总体对比

建议放主结果表：

| 方法 | Precision | Recall | F1 | IoU | Dice |
|---|---:|---:|---:|---:|---:|
| U-Net | 0.4754 | 0.1006 | 0.1660 | 0.7649 | 0.8617 |
| DeepLabV3+ | 0.5036 | 0.1246 | 0.1998 | 0.7642 | 0.8613 |
| Mask R-CNN | 0.8273 | 0.9180 | 0.8703 | 0.8173 | 0.8974 |
| YOLO-seg | 0.8339 | 0.9208 | 0.8752 | 0.7929 | 0.8822 |
| SAM2 box | 0.8271 | 0.8368 | 0.8319 | 0.8001 | 0.8869 |
| Ours | 0.9052 | 0.8560 | 0.8799 | 0.7984 | 0.8858 |

建议不要把 ZS-TreeSeg 的 0 分放入正式主表，除非补齐真实运行结果。可以在附录或实验说明中写“接口已预留，因权重缺失未纳入有效比较”。

分析重点：

- U-Net 和 DeepLabV3+ 属于语义分割方法，难以拆分密集单木实例。
- Mask R-CNN 和 YOLO-seg Recall 高，但误检更多。
- SAM2 box baseline 证明框引导分割路线可行。
- Ours 在 Precision 和 F1 上最高，说明误检控制与综合性能最好。

### 4.2 YOLO 框策略影响分析

建议放 E09 框策略结果图：

`results/figures/paper_figures/box_strategy.png`

分析重点：

- 简单扩框不能稳定提升结果。
- 扩框可能缓解局部截断，但会引入邻近树冠干扰。
- 最终方法不依赖固定比例扩框，而是转向阈值、小树召回和误检过滤。

### 4.3 YOLO 阈值与候选框召回分析

建议写：

将 YOLO conf 从 0.25 降至 0.20 后，Recall 从 0.8012 提升到 0.8351，但 Precision 从 0.8857 降至 0.8546。说明降低阈值能找回更多树冠，但会带来更多误检。因此该策略适合作为召回基础，必须配合误检过滤。

### 4.4 错误类型分析

建议放错误分析图：

`results/figures/paper_figures/error_analysis.png`

分析重点：

- E1_truncation 和 E5_false_positive 是主要错误。
- E2_adhesion 比例较低，不是当前首要矛盾。
- 后续改进方向应优先围绕候选框覆盖、小树召回、误检过滤和边界精修。

### 4.5 消融实验分析

建议放：

- `results/figures/ablation_metrics_bar.png`
- `results/figures/ablation_module_gain.png`
- `results/figures/paper_figures/ablation.png`

分析重点：

- A1 扩框低于 A0，说明简单扩大框不是有效主模块。
- A3 Full 明显优于 A0，说明小树召回和误检过滤联合有效。
- 最终方法提升不是模型堆叠，而是由错误分析驱动的模块组合。

### 4.6 典型案例分析

建议使用：

- `results/previews/compare_cases/`
- `results/previews/ablation_cases/`

可选案例：

1. 正常样本；
2. 密集冠层样本；
3. 小树较多样本；
4. 边界截断样本；
5. Full 方法明显改善样本；
6. Full 方法失败样本。

分析写法：

从可视化结果看，本文方法在密集树冠和小树候选保留方面较 baseline 有明显改善；但在局部边界复杂、冠层高度粘连或阴影干扰区域仍可能出现边界偏差。

## 5 讨论

### 5.1 YOLO 框约束对 SAM2 分割的意义

建议强调：

SAM2 具有较强分割能力，但在高密度森林影像中，全图直接分割容易受到复杂纹理和相邻冠层干扰。YOLO 框约束把问题缩小到局部候选区域，使 SAM2 更专注于单个树冠边界。

### 5.2 小树召回与误检过滤的互补关系

核心观点：

小树召回增强提高 Recall，但会增加 false positive；误检过滤提高 Precision，但可能误删部分小树。二者联合后取得最优 F1。

可引用 E13：

- E13_C：Recall 0.8578，Precision 0.8211，F1 0.8390。
- E13_B：Precision 0.9204，Recall 0.8337，F1 0.8749。
- E13_D：Precision 0.9045，Recall 0.8554，F1 0.8793。

### 5.3 与端到端实例分割方法的比较

建议观点：

YOLO-seg Recall 最高，说明端到端分割模型具有较强目标覆盖能力；但本文方法 Precision 更高，说明 YOLO+SAM2+过滤的两阶段框架在误检控制方面更有优势。

### 5.4 方法局限

建议如实写：

1. 当前额外区域泛化测试尚未完成。
2. ZS-TreeSeg 尚未获得有效权重，不能作为正式有效对比。
3. Boundary F1 指标尚未完全纳入正式评价。
4. 部分边界异常和树冠截断问题仍存在。
5. 方法依赖 YOLO 检测框质量，若检测漏掉树冠，SAM2 后续无法恢复。

### 5.5 后续改进方向

建议：

- 训练更强的小树增强 YOLO 检测器；
- 加入边界精修或高分辨率 crop 分割；
- 补充跨区域泛化测试；
- 探索 SAM2 点框混合提示；
- 完善 Boundary F1 和截断树冠专门评价。

## 6 结论

建议写成 3 条：

1. 本文提出的 YOLO 框约束 + SAM2 框内精细分割方法能够有效实现 UAV RGB 桉树林单木树冠实例分割。
2. 在 benchmark 测试集上，本文方法取得 Precision 0.9052、Recall 0.8560、F1 0.8799，综合性能优于 U-Net、DeepLabV3+、Mask R-CNN、YOLO-seg 和 SAM2 box 等基线方法。
3. 消融实验表明，小树召回增强和误检过滤的组合是提升性能的关键；简单扩框不能稳定提升分割结果。

## 建议论文图表清单

### 表格

表 1 数据集统计与划分  
来源：`results/tables/dataset_compare_stats.csv`

表 2 不同方法对比实验设置  
可根据 `README_compare_methods.md` 整理

表 3 不同方法实例分割结果对比  
来源：`results/tables/compare_summary.csv`

表 4 错误类型统计  
来源：`results/tables/error_analysis_table.csv`

表 5 消融实验结果  
来源：`results/tables/ablation_summary.csv`

表 6 泛化测试结果  
来源：`results/tables/generalization_summary.csv`

### 图片

图 1 方法流程图  
`results/figures/paper_figures/framework_pipeline.png`

图 2 不同方法指标对比  
`results/figures/paper_figures/main_results.png`

图 3 框策略影响  
`results/figures/paper_figures/box_strategy.png`

图 4 错误类型分析  
`results/figures/paper_figures/error_analysis.png`

图 5 消融实验  
`results/figures/paper_figures/ablation.png`

图 6 泛化测试  
`results/figures/paper_figures/generalization.png`

图 7 典型案例可视化  
`results/previews/compare_cases/` 或 `results/previews/ablation_cases/`

## 推荐最终论文结构

1. 引言
2. 材料与方法
   - 研究区与数据
   - 标注与数据预处理
   - YOLO-SAM2 总体流程
   - YOLO 检测框生成
   - SAM2 框内实例分割
   - 小树召回增强
   - 误检过滤
   - 评价指标
3. 实验设计
   - 对比实验
   - 框策略实验
   - 阈值与 NMS 实验
   - 错误分析
   - 消融实验
   - 泛化测试
4. 结果与分析
   - 总体对比结果
   - 框策略影响
   - 阈值策略影响
   - 错误类型分析
   - 消融实验结果
   - 可视化案例分析
5. 讨论
   - YOLO 框约束的作用
   - 小树召回与误检过滤的互补性
   - 与端到端实例分割方法的比较
   - 局限与展望
6. 结论

