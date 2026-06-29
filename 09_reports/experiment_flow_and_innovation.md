# 单木树冠实例分割实验流程与创新性说明

面向导师汇报时，可以把本文实验主线概括为：

> 不是直接做全图实例分割，而是先用 YOLO 预测单木树冠候选框，再把检测框作为 SAM2 的 prompt，在框约束下生成单木树冠实例 mask；随后根据错误分析加入小树召回增强和误检过滤，形成最终组合方法。

## 1. 整体实验预设流程

```mermaid
flowchart TD
    A["E00 数据准备与固定测试集<br/>benchmark_v1<br/>images / bboxes / masks / polygons"] --> B["E04 YOLO 检测基线<br/>训练或复现树冠检测器<br/>输出 YOLO 预测框"]
    B --> C["E05 YOLO 框引导必要性验证<br/>全图 SAM2 vs YOLO box + SAM2"]
    C --> D["E06/E09 YOLO 框策略实验<br/>raw / expand / adaptive / square"]
    D --> E["E10 YOLO conf/NMS 策略<br/>选择 conf=0.20, IoU=0.70"]
    E --> F["E08 错误分析<br/>截断 / 粘连 / 小树漏分 / 边界 / 误检"]
    F --> G["E11 误检过滤<br/>mask area / box-mask ratio / shape / confidence"]
    F --> H["E12 小树召回增强<br/>小框低 conf 保留策略"]
    G --> I["E13 组合最优策略<br/>E10 + E11 + E12 消融组合"]
    H --> I
    I --> J["最终论文方法<br/>YOLO 小树增强候选框 + SAM2 + 误检过滤"]
```

## 2. 最终方法流程

```mermaid
flowchart LR
    A["UAV RGB 图像"] --> B["YOLO 检测<br/>候选树冠框"]
    B --> C{"小框候选判断<br/>bbox_area <= 2860 px"}
    C -->|普通框| D["normal conf 阈值"]
    C -->|小框| E["降低 small conf 阈值<br/>保留低置信小树候选"]
    D --> F["合并 YOLO 预测框"]
    E --> F
    F --> G["SAM2 框提示分割<br/>每个框内生成实例 mask"]
    G --> H["轻量误检过滤<br/>面积 / mask-box ratio / solidity / aspect ratio"]
    H --> I["最终单木树冠实例 mask"]
    I --> J["评估与错误分析<br/>IoU / Dice / Precision / Recall / F1"]
```

## 3. 实验结果如何支撑最终设计

| 实验 | 目的 | 关键结论 | 是否进入最终方法 |
|---|---|---|---|
| E05 | 验证 YOLO 框引导是否必要 | YOLO box + SAM2 明显优于全图 SAM2 | 是 |
| E09 | 测试 YOLO 框扩展是否有效 | 扩框会引入边界异常和邻冠干扰，raw box 更稳 | 否 |
| E10 | 调整 YOLO conf/NMS | `conf=0.20, IoU=0.70` 提高 Recall，F1 高于 raw baseline | 是 |
| E11 | 过滤 YOLO 误检传播到 SAM2 的无效 mask | 显著提高 Precision 和 F1，E5 false positive 明显下降 | 是 |
| E12 | 小树召回增强 | 小框低 conf 保留提高 Recall 并降低小树漏分，但单独会增加 FP | 作为召回分支进入组合 |
| E13 | 组合消融 | `E10 + E12 + E11` 同时提升 F1、Recall、Precision | 最终方法 |

## 4. 最终组合方法结果

| 方法 | F1 | Recall | Precision | 小树漏分 E3 | 误检 E5 |
|---|---:|---:|---:|---:|---:|
| raw YOLO box + SAM2 baseline | 0.841347 | 0.801221 | 0.885705 | 447 | 830 |
| E10 only | 0.844690 | 0.835052 | 0.854553 | 336 | 1182 |
| E10 + E11 | 0.874895 | 0.833650 | 0.920433 | 339 | 491 |
| E10 + E12 | 0.839044 | 0.857772 | 0.821117 | 255 | 1601 |
| E10 + E12 + E11 | **0.879263** | **0.855370** | **0.904530** | **258** | **652** |

相对 raw YOLO box + SAM2 baseline，最终组合方法：

- F1 提升 `+0.037916`
- Recall 提升 `+0.054149`
- Precision 提升 `+0.018825`
- 小树漏分 E3 从 `447` 降到 `258`
- 误检 E5 从 `830` 降到 `652`

## 5. 创新性说明

### 创新点 1：从“全图分割”转为“检测框约束下的实例分割”

高密度桉树林冠层相邻、遮挡、边界模糊，直接全图分割容易出现实例混淆。本文使用 YOLO 先确定单木树冠的大致范围，再用 SAM2 在框内精细分割，使 SAM2 的搜索空间从整幅图缩小到单个候选树冠区域。

对应实验支撑：E05。

### 创新点 2：面向高密度林分的 YOLO 框质量优化，而不是简单使用检测结果

实验没有直接把 YOLO 默认结果喂给 SAM2，而是系统比较了框扩展、阈值/NMS、小框低置信保留等策略。结果表明：简单扩框不是最优，真正有效的是阈值调节和小树候选框召回。

对应实验支撑：E09、E10、E12。

### 创新点 3：错误分析驱动的模块设计

E08 明确发现主要问题不是粘连，而是截断、边界异常、误检和小树漏分。因此后续模块没有盲目做粘连分离，而是优先设计误检过滤和小树召回增强。

对应实验支撑：E08、E11、E12。

### 创新点 4：小树召回增强与误检过滤的互补组合

E12 单独使用会提高 Recall，但 false positive 增加；E11 单独使用会提高 Precision，但对小树召回帮助有限。最终 E13 证明，先用小框低 conf 策略补召回，再用轻量规则过滤误检，可以同时提升 Recall、Precision 和 F1。

对应实验支撑：E13。

### 创新点 5：模块级消融证明最终方法不是简单堆叠

最终方法不是把所有模块无条件加入，而是通过 E13_A/B/C/D 消融比较决定哪些模块保留。扩框模块没有进入最终方法，小树增强和误检过滤进入最终方法，因为它们在组合后带来稳定收益。

对应实验支撑：E09、E13。

## 6. 推荐给导师看的简洁表述

> 本实验的创新性在于构建了一个“YOLO 检测框约束 + SAM2 框内分割 + 错误分析驱动后处理”的单木树冠实例分割流程。针对高密度桉树林中小树漏检和误检传播的问题，本文进一步设计了小框低置信保留策略和轻量误检过滤策略，并通过组合消融证明最终方法相较 raw YOLO box + SAM2 同时提升了 F1、Recall 和 Precision。

## 7. 图文件位置

- 实验预设总流程图：`06_visualizations/experiment_flow/experiment_design_flowchart.svg`
- 最终方法创新流程图：`06_visualizations/experiment_flow/final_method_innovation_flowchart.svg`

