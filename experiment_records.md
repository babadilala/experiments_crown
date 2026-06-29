# Experiment Records

## 2026-05-24 20:05:41 - E00 数据准备与评测集构建

- 输出数据集：`01_data/benchmark_v1`
- 匹配图像/标注：155 张
- 实例总数：9991
- 缺少标注的图像：2 张
- 缺少图像的标注：0 个
- 处理结果：生成 `images/`、`gt_polygons/`、`gt_masks/`、`bboxes/`、`manifest.csv`、`dataset_stats.csv`、`test_image_list.txt`。
- 下一步：运行 E01 框引导必要性基线实验。
## 2026-05-24 20:43:03 - E00_dataset_check benchmark_v1 数据集统计与固定测试集检查

- 状态：finished
- 图像数量：155
- 固定测试集数量：155
- bbox 总数：9991
- polygon 总数：9991
- mask 实例总数：9991
- 缺失文件报告：`01_data/benchmark_v1/missing_files_report.txt`
- 预览图目录：`06_visualizations/E00_dataset_check`
- 结论：benchmark_v1完整，可用于后续E01-E06实验；图像155张，固定测试集155张，bbox总数9991，polygon总数9991，mask实例总数9991。

## 2026-05-24 - E01 框引导必要性验证

- 状态：finished
- E01_A_full_image_sam2：IoU=0.769125，Dice=0.866132，Precision=0.726224，Recall=0.390551，F1=0.507941，match_rate=0.390551，truncation_errors=1585。
- E01_B_raw_box_sam2：IoU=0.832389，Dice=0.907607，Precision=0.993357，Recall=0.987789，F1=0.990565，match_rate=0.987789，truncation_errors=24。
- E01_C_expand15_box_sam2：IoU=0.819320，Dice=0.899409，Precision=0.986894，Recall=0.979782，F1=0.983325，match_rate=0.979782，truncation_errors=49。
- 输出：`04_predictions/E01_*`，`05_metrics/E01_box_guidance/`，`06_visualizations/E01_box_guidance/`。
- 结论：框引导路线成立；原始框 SAM2 明显优于全图直接分割，15% 扩框仍优于全图但弱于原始框。
- 下一步：进入 E02，系统比较 raw、expand10、expand15、expand20 和自适应框策略。

## 2026-05-25 - E02 检测框策略影响实验

- 状态：finished
- E02_A_raw_box_sam2：IoU=0.832374，Dice=0.907599，Precision=0.993357，Recall=0.987789，F1=0.990565，truncation_errors=24，adhesion_errors=0。
- E02_B_expand10_box_sam2：IoU=0.828307，Dice=0.905012，Precision=0.991230，Recall=0.984186，F1=0.987695，truncation_errors=37，adhesion_errors=0。
- E02_C_expand15_box_sam2：IoU=0.819338，Dice=0.899421，Precision=0.986894，Recall=0.979782，F1=0.983325，truncation_errors=49，adhesion_errors=0。
- E02_D_expand20_box_sam2：IoU=0.806898，Dice=0.891562，Precision=0.983959，Recall=0.976179，F1=0.980053，truncation_errors=57，adhesion_errors=0。
- E02_E_adaptive_expand_sam2：IoU=0.799558，Dice=0.886791，Precision=0.987503，Recall=0.980683，F1=0.984081，truncation_errors=50，adhesion_errors=0。
- 输出：`04_predictions/E02_*`，`05_metrics/E02_box_strategy/`，`06_visualizations/E02_box_strategy/`。
- 结论：raw_box 是当前最佳框策略；固定扩展没有减少截断错误，扩展比例越大 Recall/F1 越低；adaptive_expand 没有优于 raw_box。
- 下一步：E03 模型对比建议采用 raw_box 作为统一框策略。

## 2026-05-25 - E03 框内分割模型对比实验

- 状态：finished
- 自动框策略选择：从 `E02_summary.csv` 按 F1/Dice 最高选择 `raw_box`；E03 实验编号保留 `expand15`，但实际运行采用 `raw_box`。
- E03_A_expand15_sam2：finished，IoU=0.832374，Dice=0.907599，Precision=0.993357，Recall=0.987789，F1=0.990565，match_rate=0.987789。
- E03_B_expand15_cellpose_sam：finished，IoU=0.774404，Dice=0.872431，Precision=0.000897，Recall=0.000200，F1=0.000327，match_rate=0.000200。Cellpose-SAM 跑通，但在当前 bbox crop 调用下大量框没有产生有效 mask。
- E03_C_expand15_light_model：planned/deprecated，原因是暂无轻量模型架构、配置和 checkpoint。
- 输出：`04_predictions/E03_A_expand15_sam2/`，`04_predictions/E03_B_expand15_cellpose_sam/`，`05_metrics/E03_model_compare/`，`06_visualizations/E03_model_compare/`。
- 结论：SAM2 明显优于 Cellpose-SAM，是后续主模型。
- 下一步：进入 E04 错误分析。

## 2026-05-25 - E00_yolo_label_check YOLO 数据与标签一致性检查

- 状态：finished
- 原始 LabelMe 标签存在大小写差异：`Eucalyptus/eucalyptus`、`Eucalyptus_truncated/eucalyptus_truncated`、`Eucalyptus_uncertain/eucalyptus_uncertain`。
- 归一化后为三类属性：`eucalyptus` 7530，`eucalyptus_truncated` 2354，`eucalyptus_uncertain` 107。
- 已有外部 YOLO det/seg label 均为 class `0`，没有把大小写标签错误拆成多类。
- 当前外部 YOLO label 文件数：det 59 个，seg 59 个。
- benchmark_v1 图像数：155；缺少 YOLO det/seg label 的 benchmark 图像数：96。
- 已覆盖的 59 张中，有 42 张 YOLO label 数量与 benchmark bbox/polygon 数量不一致。
- 结论：类别映射正确，但当前外部 YOLO label 不能直接作为完整 benchmark_v1 的 YOLO 检测训练/评测标签。
- 下一步：从 `benchmark_v1/bboxes` 重新导出完整单类别 YOLO det label，或补齐现有 YOLO label 后再做 YOLO 检测基线。

## 2026-05-25 - E00_export_yolo_det_labels 从 benchmark_v1 导出 YOLO 检测标签

- 状态：finished
- 输入：`01_data/benchmark_v1/bboxes`
- 输出：`01_data/benchmark_v1/yolo_det_labels_truncated_cls`
- 类别映射：`0=eucalyptus`，`1=eucalyptus_truncated`
- uncertain 处理：不作为 YOLO 类别，仅作为后续错误分析属性统计。
- 导出 label 文件数：155
- 导出 bbox 总数：9991
- class 0 eucalyptus：7637
- class 1 eucalyptus_truncated：2354
- uncertain 属性数量：107
- 格式复检：YOLO 列数、类别值、归一化坐标范围均无错误。
- 下一步：基于该完整 label 集构建 YOLO 检测 baseline 数据配置，并进行 YOLO 检测训练/复现实验。

## 2026-05-25 - E04_yolo_detection_baseline YOLO 目标检测基线实验

- 状态：finished
- 数据集：`01_data/yolo_detection_v1`，由 benchmark_v1 图像和两类别 YOLO det label 构建。
- 划分：train 108，val 23，test 24；因 benchmark train/val 为空，使用固定 seed=42 生成。
- 模型：`yolo26n.pt` detect 预训练模型，两类别微调。
- checkpoint：`08_weights/checkpoints/E04_yolo_detection_baseline/best.pt`
- YOLO test 指标：Precision=0.7426，Recall=0.7043，mAP50=0.7555，mAP50-95=0.4769。
- 与 benchmark bbox 按类别匹配：Precision=0.6938，Recall=0.6428，F1=0.6673，mean IoU=0.8375。
- 作为 SAM 提示框按类别无关匹配：Precision=0.8677，Recall=0.8038，F1=0.8345。
- 框质量问题：漏检 3569，误检 2834，框过小 191，框过大 548，明显偏移 9。
- 输出：`04_predictions/E04_yolo_detection_baseline/`，`05_metrics/E04_yolo_detection/`，`06_visualizations/E04_yolo_detection/preview/`。
- 注意：Ultralytics 首次运行的原始训练 artifacts 写入了 `runs/detect/...`；正式权重已复制到 `08_weights/checkpoints/`，脚本和 command 已改为绝对输出路径。
- 下一步：用 YOLO raw/expand 框重跑 SAM2 框引导实验与框策略实验，判断扩框能否补偿 YOLO 框质量缺陷。

## 2026-05-25 - E05 YOLO 框引导必要性验证

- 状态：finished
- 对照：复用 `E01_A_full_image_sam2`，F1=0.507941，Recall=0.390551，truncation_errors=1585。
- E05_B_yolo_raw_box_sam2：IoU=0.801084，Dice=0.887530，Precision=0.885705，Recall=0.801221，F1=0.841347，truncation_errors=678。
- E05_C_yolo_expand15_box_sam2：IoU=0.792900，Dice=0.882095，Precision=0.880747，Recall=0.797618，F1=0.837124，truncation_errors=682。
- 输出：`04_predictions/E05_B_yolo_raw_box_sam2/`，`04_predictions/E05_C_yolo_expand15_box_sam2/`，`05_metrics/E05_yolo_box_guidance/`，`06_visualizations/E05_yolo_box_guidance/`。
- 结论：YOLO框引导路线成立，raw YOLO box + SAM2 明显优于全图 SAM2；15%扩框暂未优于 raw。
- 下一步：做完整 YOLO 框策略实验 raw/expand10/expand15/expand20/adaptive，然后决定后续 YOLO+SAM2 主策略。

## 2026-05-25 - E06 YOLO 预测框策略实验

- 状态：finished
- E06_A_yolo_raw_box_sam2：F1=0.841347，Recall=0.801221，truncation_errors=678；复用 E05_B 结果。
- E06_B_yolo_expand10_box_sam2：F1=0.838920，Recall=0.799119，truncation_errors=679。
- E06_C_yolo_expand15_box_sam2：F1=0.837124，Recall=0.797618，truncation_errors=682；复用 E05_C 结果。
- E06_D_yolo_expand20_box_sam2：F1=0.834182，Recall=0.794815，truncation_errors=695。
- E06_E_yolo_adaptive_expand_sam2：F1=0.833053，Recall=0.794115，truncation_errors=699。
- 输出：`05_metrics/E06_yolo_box_strategy/E06_yolo_box_strategy_summary.csv`，`06_visualizations/E06_yolo_box_strategy/`。
- 结论：YOLO raw box 是最佳策略；扩展比例越大整体越差，adaptive 也没有收益。扩框没有补偿 YOLO 框偏小/偏移，反而更可能引入相邻树冠干扰。
- 下一步：SAM3实验仍未进入体系，需要先确认 SAM3 代码、权重、模型接口和提示词输入方式。

## 2026-05-25 - E07 SAM3 纳入 experiments_crown 体系检查

- 状态：planned
- 已找到 SAM3 source：`/home/yongjian/treedeeplearning/jiajiang/数据标注外包/夹江桉树林正射202306_Clip2_tiles_512_jpg---OK/sam3_official_source/sam3-main`
- 已找到 SAM3 checkpoint：`/home/yongjian/treedeeplearning/jiajiang/数据标注外包/夹江桉树林正射202306_Clip2_tiles_512_jpg---OK/sam3_modelscope_weights/sam3.pt`
- `dl-cuda13` 默认不能直接 `import sam3`；设置 `PYTHONPATH` 指向本地源码后可以导入。
- 已创建配置：`02_configs/E07_sam3/E07_A_yolo_raw_box_sam3.py`
- 已创建检查报告：`00_docs/sam3_integration_check.md`
- 未运行原因：还缺少 benchmark_v1 兼容的 SAM3 实例 mask/polygon 推理脚本，需要先小样本校准文本提示和阈值。
- 下一步：实现 `10_scripts/inference/run_sam3_text_prompts.py`，先跑 5-10 张图，提示词从 `tree crown`、`eucalyptus crown`、`eucalyptus tree crown` 开始。

## 2026-05-25 - E07_A_sam3_prompt_smoke SAM3 文本提示小样本测试

- 状态：finished
- 新增脚本：`10_scripts/inference/run_sam3_text_prompts.py`
- 测试提示词：`tree crown`、`eucalyptus crown`、`eucalyptus tree crown`
- 5张默认起始图：全部返回 0 个 SAM3 mask。
- 10张混合图：前6张返回0个mask，后4张分别返回1、35、69、72个mask；最高分约0.06-0.084。
- 10张混合图实例评测：IoU=0.854544，Dice=0.920484，Precision=0.988701，Recall=0.392377，F1=0.561798。
- YOLO box crop tiny 测试：2张图、每张前5个YOLO框，返回0个mask，F1=0。
- 关键修复：SAM3 CUDA前向需要 autocast；bfloat16 输出转 numpy 前需要转 float32；processor 内部 confidence threshold 需降到0.0才能看到候选。
- 输出：`04_predictions/E07_A_sam3_prompt_smoke_10_mixed/`，`04_predictions/E07_A_yolo_crop_tiny/`，`05_metrics/E07_sam3/`。
- 结论：暂不建议直接全量跑 YOLO raw box + SAM3；当前三组提示词不稳定，召回偏低，box crop 模式还没有产生有效结果。
- 下一步：先做 SAM3 提示词扩展和几何提示 API 校准，再决定是否全量评测。

## 2026-05-30 - E04_error_analysis / E08 错误分析实验

- 状态：finished
- 修正说明：错误分析必须服务于本文创新主线，因此分析对象改为 YOLO 预测框 + SAM2，而不是人工框 + SAM2 上限结果。
- 自动选择实验：`E05_B_yolo_raw_box_sam2`，来源 `05_metrics/E06_yolo_box_strategy/E06_yolo_box_strategy_summary.csv`，选择原因是 YOLO框+SAM2 策略中 F1 最高。
- 新增脚本：`10_scripts/analysis/classify_errors.py`，`10_scripts/visualization/plot_error_charts.py`。
- E1_truncation：3609，primary_ratio=59.6332%。
- E2_adhesion：142，primary_ratio=2.3463%。
- E3_missed_small_tree：447，primary_ratio=7.3860%；作为多标签错误出现1478次。
- E4_boundary_error：1024，primary_ratio=16.9200%。
- E5_false_positive：830，primary_ratio=13.7145%。
- 小树阈值：GT实例面积中位数 1978.0 pixels。
- 输出：`07_error_analysis/E04_error_analysis/error_labels.csv`，`07_error_analysis/E04_error_analysis/error_summary.csv`，`07_error_analysis/E04_error_analysis/charts/`，`05_metrics/final_tables/table_4_4_error_analysis.csv`。
- 结论：当前实际 YOLO+SAM2 链路中，主要问题是树冠截断/覆盖不足，其次是边界异常、误检和小树漏分；粘连不是首要矛盾。
- 下一步：优先优化 YOLO 框召回/覆盖与小树检测，同时加入 SAM2 边界精修和误检过滤；粘连分离作为次优先级。

## 2026-05-31 - E09_yolo_box_coverage_fix YOLO框覆盖修复实验

- 状态：finished
- 主线：YOLO预测框 + SAM2，不使用人工框。
- baseline：`E05_B_yolo_raw_box_sam2`，F1=0.841347，Recall=0.801221，truncation_errors=678。
- E09_A_yolo_expand10_sam2：复用 `E06_B_yolo_expand10_box_sam2`，F1=0.838920，Recall=0.799119，truncation_errors=679。
- E09_B_yolo_expand15_sam2：复用 `E05_C_yolo_expand15_box_sam2`，F1=0.837124，Recall=0.797618，truncation_errors=682。
- E09_C_yolo_expand20_sam2：复用 `E06_D_yolo_expand20_box_sam2`，F1=0.834182，Recall=0.794815，truncation_errors=695。
- E09_D_yolo_adaptive_expand_sam2：复用 `E06_E_yolo_adaptive_expand_sam2`，F1=0.833053，Recall=0.794115，truncation_errors=699。
- E09_E_yolo_square_expand_sam2：新增运行，F1=0.802776，Recall=0.764088，truncation_errors=901。
- 错误分析：扩框会降低 E1_truncation 的 primary ratio，但会显著增加 E4_boundary_error 和相邻树冠干扰，总体 F1 下降。
- 输出：`05_metrics/E09_yolo_box_coverage_fix/E09_yolo_box_coverage_fix_summary.csv`，`05_metrics/E09_yolo_box_coverage_fix/E09_error_compare.csv`，`07_error_analysis/E09_yolo_box_coverage_fix/`，`09_reports/E09_yolo_box_coverage_fix_report.md`。
- 结论：YOLO raw box 仍是最佳框策略；不建议把扩框作为主改进模块。
- 下一步：优先做 YOLO 检测阈值/NMS/小树召回与误检过滤实验，再考虑 SAM2 边界精修。

## 2026-05-31 - E10_yolo_threshold_nms_filter YOLO阈值与NMS实验

- 状态：finished
- 主线：YOLO预测框 + SAM2，不使用人工框。
- E10_A_conf025_iou070：复用 baseline，F1=0.841347，Recall=0.801221，Precision=0.885705，truncation_errors=678。
- E10_B_conf020_iou070：F1=0.844690，Recall=0.835052，Precision=0.854553，truncation_errors=559。
- E10_C_conf015_iou070：F1=0.830661，Recall=0.863377，Precision=0.800334，truncation_errors=439。
- E10_D_conf010_iou070：F1=0.798316，Recall=0.892003，Precision=0.722438，truncation_errors=322。
- E10_E_conf020_iou085：F1=0.844690，Recall=0.835052，Precision=0.854553，truncation_errors=559；与E10_B输出一致。
- E10_F_conf015_iou085：F1=0.830661，Recall=0.863377，Precision=0.800334，truncation_errors=439；与E10_C输出一致。
- 检测框层面：降低conf能提高class-agnostic YOLO框Recall，但会快速增加FP；NMS IoU 0.70与0.85在本批数据上没有改变输出。
- 错误分析：conf=0.20降低E1_truncation和E3_missed_small_tree，但提高E5_false_positive；总体F1最佳。
- 输出：`05_metrics/E10_yolo_threshold_nms_filter/E10_sam2_summary.csv`，`05_metrics/E10_yolo_threshold_nms_filter/E10_yolo_box_quality_agnostic_summary.csv`，`05_metrics/E10_yolo_threshold_nms_filter/E10_error_compare.csv`，`05_metrics/final_tables/table_4_5_yolo_threshold_nms.csv`，`09_reports/E10_yolo_threshold_nms_filter_report.md`。
- 结论：选择 `E10_B_conf020_iou070` 作为新的YOLO推理推荐设置。
- 下一步：围绕conf=0.20结果做误检过滤或小树召回/后处理优化。

## 2026-05-31 - E11_false_positive_filter 误检过滤实验

- 状态：finished
- 主线：YOLO预测框 + SAM2；基于 `E10_B_conf020_iou070` 的预测结果，不使用人工框，不重新训练模型。
- 新增脚本：`10_scripts/postprocess/filter_sam2_masks.py`；`10_scripts/analysis/classify_errors.py` 增加 `--prediction-dir-override`。
- baseline `E10_B_conf020_iou070`：F1=0.844690，Recall=0.835052，Precision=0.854553，E5_false_positive=1182。
- E11_A_mask_area_filter：F1=0.869701，Recall=0.834751，Precision=0.907706，removed=575，E5_false_positive=610。
- E11_B_box_mask_ratio_filter：F1=0.874345，Recall=0.835052，Precision=0.917519，removed=670，E5_false_positive=513。
- E11_C_shape_filter：F1=0.874108，Recall=0.833951，Precision=0.918329，removed=690，E5_false_positive=512。
- E11_D_conf_area_joint_filter：F1=0.874168，Recall=0.834751，Precision=0.917492，removed=673，E5_false_positive=513。
- E11_E_combined_fp_filter：F1=0.874895，Recall=0.833650，Precision=0.920433，removed=714，E5_false_positive=491。
- 被过滤实例特征：综合规则下 removed mask 的中位面积为 26 pixels，mask/bbox 面积比中位数为 0.007849，主要由低 mask-box ratio、低 solidity 和过小 mask 触发。
- 输出：`04_predictions/E11_false_positive_filter/`，`05_metrics/E11_false_positive_filter/E11_false_positive_filter_summary.csv`，`05_metrics/E11_false_positive_filter/E11_filter_log.csv`，`05_metrics/E11_false_positive_filter/E11_removed_instance_features.csv`，`07_error_analysis/E11_false_positive_filter/`，`09_reports/E11_false_positive_filter_report.md`。
- 结论：`E11_E_combined_fp_filter` 最优，显著降低误检并提升 F1，但存在过滤真实小树的风险。
- 下一步：在综合误检过滤基础上做小树保护阈值或 SAM2 边界精修。

## 2026-05-31 - E12_small_tree_recall_enhancement 小树召回增强实验

- 状态：A/B finished；C/D planned。
- 主线：YOLO预测框 + SAM2；不使用人工框。
- 新增脚本：`10_scripts/postprocess/keep_low_conf_small_boxes.py`。
- 小树候选框定义：预测 YOLO bbox_area 的 50th percentile，实际阈值为 `bbox_area <= 2860.0 pixels`。
- baseline `E10_B_conf020_iou070`：F1=0.844690，Recall=0.835052，Precision=0.854553，E3 primary=336，E3 multilabel=1257，E5_false_positive=1182。
- E12_A_low_conf_small_boxes：normal_conf=0.25，small_conf=0.15；kept_boxes=10643，kept_low_conf_small_boxes=1387；F1=0.840594，Recall=0.846862，Precision=0.834418，E3 primary=276，E3 multilabel=1046，E5_false_positive=1426。
- E12_B_small_box_keep_strategy：normal_conf=0.20，small_conf=0.15；kept_boxes=10974，kept_low_conf_small_boxes=866；F1=0.839044，Recall=0.857772，Precision=0.821117，E3 primary=255，E3 multilabel=1035，E5_false_positive=1601。
- 输出：`04_predictions/E12_small_tree_recall_enhancement/`，`05_metrics/E12_small_tree_recall_enhancement/E12_small_tree_recall_summary.csv`，`05_metrics/E12_small_tree_recall_enhancement/E12_box_keep_log.csv`，`07_error_analysis/E12_small_tree_recall_enhancement/`，`05_metrics/final_tables/table_4_7_small_tree_recall.csv`，`09_reports/E12_small_tree_recall_enhancement_report.md`。
- 结论：小框低 conf 保留能提高 Recall 并减少小树漏检，但 false positive 明显增加，单独不适合作为最终方法。
- 下一步：E13 组合实验优先测试 `E12_B_small_box_keep_strategy + E11_E_combined_fp_filter`；如果 FP 仍过高，则退回 `E12_A + E11_E`。

## 2026-05-31 - E13_combined_best_strategy 组合最优策略实验

- 状态：finished。
- 主线：YOLO预测框 + SAM2；组合 E10 阈值策略、E11 误检过滤、E12 小树召回增强。
- raw baseline `E05_B_yolo_raw_box_sam2`：F1=0.841347，Recall=0.801221，Precision=0.885705，E3=447，E5=830。
- E13_A_best_E10_only：复用 `E10_B_conf020_iou070`，F1=0.844690，Recall=0.835052，Precision=0.854553，E3=336，E5=1182。
- E13_B_best_E10_plus_E11：复用 `E11_E_combined_fp_filter`，F1=0.874895，Recall=0.833650，Precision=0.920433，E3=339，E5=491。
- E13_C_best_E10_plus_E12：复用 `E12_B_small_box_keep_strategy`，F1=0.839044，Recall=0.857772，Precision=0.821117，E3=255，E5=1601。
- E13_D_best_E10_plus_E11_plus_E12：新增运行，在 E12_B 结果上加入 E11_E 综合误检过滤；F1=0.879263，Recall=0.855370，Precision=0.904530，E3=258，E5=652。
- 相对 raw baseline：E13_D 的 F1 +0.037916，Recall +0.054149，Precision +0.018825。
- 可视化：已补充 E10/E11/E12/E13 的 F1/Recall/Precision 柱状图、错误类型堆叠图、相对 baseline 差值图；E13 另有改善样例、变差样例、小树样例、误检过滤样例。
- 输出：`05_metrics/E13_combined_best_strategy/E13_combined_best_strategy_summary.csv`，`05_metrics/final_tables/table_E13_final_method_comparison.csv`，`04_predictions/E13_combined_best_strategy/`，`07_error_analysis/E13_combined_best_strategy/`，`06_visualizations/E13_combined_best_strategy/`，`09_reports/E13_combined_best_strategy_report.md`。
- 结论：选择 `E13_D_best_E10_plus_E11_plus_E12` 作为当前论文主方法。E11 是主要 F1/Precision 增益来源，E12 是主要 Recall/小树召回增益来源；二者组合后优于 raw YOLO box + SAM2。
- 下一步：进入最终论文方法描述、消融实验表和典型案例图整理；后续提升可考虑重新训练 YOLO 小树增强版或加入边界精修。

## 2026-06-08 - E14_yolo_nwd_loss_optimization YOLO框回归损失优化实验

- 状态：E14_A finished；E14_B pending。
- 主线：继续服务 YOLO 预测框 + SAM2，不回到人工框实验。
- 目的：在 YOLO 训练阶段引入 `0.5 * CIoU + 0.5 * NWD` 混合框回归损失，提高密集小树冠检测框定位质量。
- 新增脚本：`10_scripts/detection/yolo_nwd_loss.py`。
- 更新脚本：`10_scripts/detection/run_yolo_detection.py`，新增 `--bbox-loss ciou_nwd`、`--nwd-constant`、`--ciou-weight`、`--nwd-weight`。
- 新增配置：`02_configs/E14_yolo_nwd_loss_optimization/E14_A_yolo_ciou_nwd_train.py`，`02_configs/E14_yolo_nwd_loss_optimization/E14_B_yolo_ciou_nwd_final_pipeline.py`。
- 验证结果：NWD 单元测试通过；Ultralytics `BboxLoss` patch 通过；CPU smoke test 已进入训练器、数据扫描和训练循环。
- 用户侧 GPU 运行：CUDA 可用，E14 已在 RTX 3080 上进入第 1 个 epoch。
- 已发现并修复问题：第一次 GPU 运行在保存 checkpoint 时失败，报错为 `Can't pickle local object 'patch_ultralytics_bbox_loss.<locals>.BboxLossWithNWD'`；原因是 loss 类定义在函数内部，PyTorch 无法保存局部类。现已将 `BboxLossWithNWD` 移到模块顶层，并通过 pickle 验证。
- 额外修复：统一 CIoU/NWD/weight 张量形状为 `[N, 1]`，避免广播导致 `box_loss` 异常偏大。
- E14_A 训练已完成：`03_runs/crown_E14_yolo_nwd_loss_optimization/train_ciou_nwd/weights/best.pt`。
- E14_A YOLO test 指标：Precision=0.680898，Recall=0.755572，mAP50=0.756497，mAP50-95=0.478964。
- 相对 E04 baseline：mAP50 +0.000971，mAP50-95 +0.002066，Recall +0.051231，Precision -0.061658。
- 同阈值 class-agnostic 框质量对比 E10_B：Precision 0.828848 -> 0.763334，Recall 0.838555 -> 0.878090，F1 0.833673 -> 0.816701；TP +395，FN -395，但 FP +990。
- 结论：NWD-YOLO 提高了召回并小幅提高 mAP，但带来更多误检，不能直接替代最终 YOLO；需要继续 E14_B，看 SAM2+E11 是否能把新增 FP 消化掉。
- 输出：`04_predictions/E14_A_yolo_ciou_nwd_train_yolo/`，`05_metrics/E14_yolo_nwd_loss_optimization/E14_summary.csv`，`05_metrics/E14_yolo_nwd_loss_optimization/E14_detection_metric_comparison.csv`，`05_metrics/E14_yolo_nwd_loss_optimization/E14_yolo_box_quality_comparison.csv`，`09_reports/E14_yolo_nwd_loss_optimization_plan.md`。
- 下一步：运行 E14_B，将 NWD-YOLO 预测框接入 E13 最终流程，比较最终实例分割 F1、E3 小树漏分和 E5 误检。

## 2026-06-08 - E15_yolo_dataset_quality_check YOLO数据与划分质量检查

- 状态：finished。
- 目的：检查当前 `yolo_detection_v1` 是否适合继续作为 YOLO 精度提升实验的数据基础。
- 新增脚本：`10_scripts/data/check_yolo_dataset_quality.py`。
- 检查对象：`01_data/yolo_detection_v1`。
- 图像数：155；目标框数：9991。
- 当前类别：2 类，`eucalyptus_truncated` 占 23.56%。
- 小框阈值：bbox area <= 2736.0 pixels；小框占比 50.02%。
- 高密度图像阈值：每图 bbox_count >= 82.5。
- 标签完整性：未发现缺失 label；未发现 label 格式错误；未发现 other class。
- 同源划分风险：2/2 个 source 同时跨 train/val/test。
- 相邻网格泄漏风险：237 对相邻切片跨越 train/val/test。
- 结论：当前 `yolo_detection_v1` 是随机切片划分，存在明显同源相邻图块泄漏风险；旧的 60 张图高精度不能直接说明当前 benchmark 泛化效果。
- 建议：重建 `yolo_detection_v2_single_class`，类别统一为 `0: eucalyptus`；`truncated/uncertain` 保留为错误分析字段，不作为 YOLO 类别；采用 source/region-blocked split，并尽量保留空间缓冲。
- 输出：`05_metrics/E15_yolo_data_training_optimization/yolo_dataset_quality_summary.csv`，`05_metrics/E15_yolo_data_training_optimization/yolo_v1_split_summary.csv`，`05_metrics/E15_yolo_data_training_optimization/yolo_v1_spatial_leakage_pairs.csv`，`05_metrics/E15_yolo_data_training_optimization/recommended_region_split_preview.csv`，`09_reports/E15_yolo_dataset_quality_check_report.md`。
- 下一步：构建 `yolo_detection_v2_single_class` 后训练 `YOLO26m` / `YOLO26m-OBB`，再接入 YOLO+SAM2 最终流程评估。

## 2026-06-08 - E16_yolo26m_single_class_training YOLO26m单类别区域阻断训练准备

- 状态：dataset ready；E16_A/E16_B planned。
- 已构建数据集：`01_data/yolo_detection_v2_single_class`。
- 类别规则：单类别 `0: eucalyptus`；`truncated/uncertain` 不作为 YOLO 类别，只保留到错误分析元信息。
- 划分规则：source/row-band region-blocked split；val 行作为 train-test 空间缓冲。
- 数据规模：train=90 images / 5643 boxes；val=23 images / 1509 boxes；test=42 images / 2839 boxes。
- v2 复查：缺失标签 0；label 格式错误 0；class_1 数量 0；train-test 直接相邻网格对 0。
- 新增脚本：`10_scripts/data/build_yolo_detection_v2_single_class.py`。
- 新增配置：`02_configs/E16_yolo26m_single_class_training/E16_A_yolo26m_single_class_512_from_scratch.py`，`02_configs/E16_yolo26m_single_class_training/E16_B_yolo26m_single_class_512_pretrained.py`。
- 新增命令：`03_runs/crown_E16_yolo26m_single_class_training/command_E16_A_from_scratch.txt`，`03_runs/crown_E16_yolo26m_single_class_training/command_E16_B_pretrained.txt`。
- 权重补充：已将 `yolo26n.pt` 复制到 `08_weights/pretrained/yolo/yolo26n.pt`；已将 `yolo26m-obb.pt` 复制到 `08_weights/pretrained/yolo_obb/yolo26m-obb.pt`；已下载水平框 `yolo26m.pt` 到 `08_weights/pretrained/yolo/yolo26m.pt`。
- 注意：不要直接用 `yolo26m-obb.pt` 训练水平 bbox label，因为 OBB 与 detect label 格式不同。
- 可运行方案：E16_A 使用 `yolo26m.yaml` 从零训练；E16_B 使用 `08_weights/pretrained/yolo/yolo26m.pt` 预训练微调，推荐优先运行 E16_B。
- 输出：`01_data/yolo_detection_v2_single_class/`，`09_reports/E16_yolo26m_single_class_training_plan.md`，`09_reports/E15_yolo_detection_v2_single_class_check_report.md`。
- 下一步：优先运行 `sh 03_runs/crown_E16_yolo26m_single_class_training/command_E16_B_pretrained.txt`。

## 2026-06-08 - E16_B_yolo26m_single_class_512_pretrained YOLO26m单类别预训练微调

- 状态：finished。
- 主线：继续服务 YOLO 预测框 + SAM2；不使用人工框作为最终方法输入。
- 训练数据：`01_data/yolo_detection_v2_single_class`，单类别 `0: eucalyptus`，`truncated/uncertain` 不作为 YOLO 类别。
- 划分策略：source/row-band region-blocked split；train-test 直接相邻网格对为 0。
- 预训练权重：`08_weights/pretrained/yolo/yolo26m.pt`。
- 训练命令：`sh 03_runs/crown_E16_yolo26m_single_class_training/command_E16_B_pretrained.txt`。
- best 权重：`03_runs/crown_E16_yolo26m_single_class_training/E16_B_yolo26m_single_class_512_pretrained/weights/best.pt`。
- 权重归档：`08_weights/checkpoints/E16_yolo26m_single_class_training/E16_B_yolo26m_single_class_512_pretrained_best.pt`。
- YOLO val：Precision=0.878573，Recall=0.863332，mAP50=0.933876，mAP50-95=0.600476。
- benchmark class-agnostic 框质量：Precision=0.823785，Recall=0.912421，F1=0.865840，TP=9116，FP=1950，FN=875。
- 对比 `E10_B_conf020_iou070`：F1 +0.032167，Recall +0.073866，Precision -0.005064。
- 说明：class-aware 结果不是主口径，因为 v2 已统一为单类别 YOLO；`truncated` 只保留给错误分析。
- 输出：`04_predictions/E16_yolo26m_single_class_training/E16_B_yolo26m_single_class_512_pretrained/`，`05_metrics/E16_yolo26m_single_class_training/E16_summary.csv`，`05_metrics/E16_yolo26m_single_class_training/E16_yolo_box_quality_comparison.csv`，`05_metrics/final_tables/table_E16_yolo26m_single_class_training.csv`。
- 结论：E16_B 是目前更好的 YOLO 框候选器，召回和框级 F1 明显优于 E10_B，但 FP 增加，需要接入 SAM2 和 E13 后处理验证最终实例分割收益。
- 下一步：用 E16_B 的预测框重跑 `YOLO + SAM2 + E13`，比较最终 mask 的 F1、Recall、Precision、E3 小树漏分和 E5 误检。

## 2026-06-08 - E17_e16_yolo26m_final_pipeline E16_B接入最终YOLO+SAM2链路验证

- 状态：finished。
- 目的：验证 `E16_B_yolo26m_single_class_512_pretrained` 是否能替换旧 YOLO 检测器，并超过当前最优 `E13_D_best_E10_plus_E11_plus_E12`。
- 主线：YOLO 预测框 + SAM2 框内分割 + E12 小树召回 + E11 误检过滤；不使用人工框。
- 运行命令：`sh 03_runs/crown_E17_e16_yolo26m_final_pipeline/command.txt`。
- baseline `E13_D`：F1=0.879263，Recall=0.855370，Precision=0.904530，E3=258，E5=652。
- E17_A_e16_yolo26m_conf020_sam2：F1=0.861111，Recall=0.906015，Precision=0.820448，E3=158，E5=1588。
- E17_B_e16_yolo26m_plus_E12_sam2：F1=0.849459，Recall=0.912121，Precision=0.794854，E3=133，E5=1901。
- E17_C_e16_yolo26m_plus_E12_E11_sam2：F1=0.870087，Recall=0.906316，Precision=0.836644，E3=136，E5=1349。
- E17_B 小树筛框：conf=0.15 原始候选框 11689 个，E12 保留 11518 个，其中低置信小框 452 个；小框阈值 bbox_area <= 2464.0 pixels。
- E17_C 误检过滤：保留 10823 个实例，移除 642 个实例。
- 对比 E13_D：E17_C Recall +0.050946，但 Precision -0.067886，F1 -0.009176。
- 结论：E16_B 是高召回检测器，小树漏分明显减少，但当前 E11 过滤不足以消化新增 FP，因此最终实例分割没有超过 E13_D。
- 决策：当前论文主方法仍保留 `E13_D_best_E10_plus_E11_plus_E12`；E16_B 作为后续高召回检测器候选，需要进一步调阈值或增强误检过滤。
- 输出：`05_metrics/E17_e16_yolo26m_final_pipeline/E17_e16_yolo26m_final_pipeline_summary.csv`，`05_metrics/final_tables/table_E17_e16_yolo26m_final_pipeline.csv`，`04_predictions/E17_e16_yolo26m_final_pipeline/`，`07_error_analysis/E17_e16_yolo26m_final_pipeline/`，`09_reports/E17_e16_yolo26m_final_pipeline_report.md`。
- 下一步：若继续优化 E16_B，应优先做检测阈值再搜索或更强 E11 过滤，而不是继续降低 conf。

## 2026-06-16 - E18_sam2_box_point_prompt_refinement SAM2框点联合提示精修实验

- 状态：finished
- 主线：YOLO预测框 + SAM2；不重新训练模型，不使用人工框。
- 实验目的：比较 box-only、中心正点、角点负点、密度感知负点和小树自适应提示对分割结果的影响。
- baseline：`E18_A_yolo_box_only_sam2`，F1=0.844690，Recall=0.835052，Precision=0.854553。
- E18_A_yolo_box_only_sam2：F1=0.844690，Recall=0.835052，Precision=0.854553。
- E18_B_yolo_box_center_point_sam2：F1=0.844843，Recall=0.833850，Precision=0.856130。
- E18_C_yolo_box_center_corner_neg_sam2：F1=0.843661，Recall=0.833951，Precision=0.853601。
- E18_D_yolo_box_density_neg_sam2：F1=0.838343，Recall=0.833350，Precision=0.843395。
- E18_E_yolo_box_small_tree_adaptive_sam2：F1=0.843070，Recall=0.833450，Precision=0.852914。
- 最优：`E18_B_yolo_box_center_point_sam2`，F1=0.844843，相对baseline变化 +0.000153。
- 输出：`05_metrics/E18_sam2_box_point_prompt_refinement/E18_prompt_refinement_summary.csv`，`05_metrics/E18_sam2_box_point_prompt_refinement/E18_error_compare.csv`，`06_visualizations/E18_sam2_box_point_prompt_refinement`，`09_reports/E18_sam2_box_point_prompt_refinement_report.md`。
- 下一步：根据E18结果决定是否把最佳点提示接入E13最终组合，或改做无训练质量评分过滤。

## 2026-06-16 - E19/E20/E22/E23 桉树冠特征先验优化实验

- 状态：finished
- 主线：基于 `E13_D_best_E10_plus_E11_plus_E12` 的最终预测继续做轻量后处理，不使用人工框，不重新训练大模型。
- E13_D_best_E10_plus_E11_plus_E12：F1=0.879263，Recall=0.855370，Precision=0.904530，removed=0。
- E19_eucalyptus_crown_morphology_filter：F1=0.879263，Recall=0.855370，Precision=0.904530，removed=0。
- E20_rgb_vegetation_index_filter：F1=0.879263，Recall=0.855370，Precision=0.904530，removed=0。
- E22_small_tree_true_false_classifier：F1=0.879263，Recall=0.855370，Precision=0.904530，removed=0。
- E23_crown_boundary_refinement：F1=0.879366，Recall=0.855470，Precision=0.904636，removed=0。
- 最优：`E23_crown_boundary_refinement`，相对 E13_D F1 变化 +0.000103。
- 输出：`05_metrics/E19_E20_E22_E23_crown_feature_optimization/crown_feature_optimization_summary.csv`，`05_metrics/final_tables/table_E19_E20_E22_E23_crown_feature_optimization.csv`，`09_reports/E19_E20_E22_E23_crown_feature_optimization_report.md`。
- 下一步：若新增特征过滤提升有限，建议改为基于少量人工审核样本训练质量评分器，而不是继续加硬阈值。

## 2026-06-17 - E24_quality_score_filter 少量监督质量评分过滤实验

- 状态：finished
- 主线：基于 `E13_D_best_E10_plus_E11_plus_E12` 的最终预测提取实例特征，使用 RandomForest 做图像级5折 cross-fitting 质量评分。
- 注意：benchmark train/val 为空，因此该结果是诊断性少量监督实验，不能直接替代独立测试集论文结论。
- 平均折内 F1=0.948280，ROC-AUC=0.879359，AP=0.988020。
- E13_D_best_E10_plus_E11_plus_E12：threshold=，F1=0.879263，Recall=0.855370，Precision=0.904530，removed=0。
- E24_B_rf_thr030：threshold=0.3，F1=0.877228，Recall=0.837454，Precision=0.920969，removed=363。
- E24_B_rf_thr040：threshold=0.4，F1=0.873521，Recall=0.823641，Precision=0.929831，removed=598。
- E24_B_rf_thr050：threshold=0.5，F1=0.864897，Recall=0.802222，Precision=0.938195，removed=905。
- E24_B_rf_thr060：threshold=0.6，F1=0.848354，Recall=0.765989，Precision=0.950565，removed=1397。
- E24_B_rf_thr070：threshold=0.7，F1=0.815974，Recall=0.709639，Precision=0.959794，removed=2061。
- 最优：`E13_D_best_E10_plus_E11_plus_E12`，相对 E13_D F1 变化 +0.000000。
- 输出：`05_metrics/E24_quality_score_filter/E24_quality_score_summary.csv`，`05_metrics/final_tables/table_E24_quality_score_filter.csv`，`09_reports/E24_quality_score_filter_report.md`。


## 2026-06-22 - E25 IoU-aware多候选SAM2掩膜选择

- 状态：finished
- split：region-blocked train=90/val=23/test=42，test GT未参与训练或调参。
- selector：hgb。
- raw/selector/oracle候选平均IoU：0.723942/0.723673/0.735551。
- 最佳正式版本：E25_C_candidate_selection_plus_E11_plus_E23，F1=0.868941，IoU=0.801997，Dice=0.888197，Boundary-F1=0.761796。
- 结论：未满足预设论文价值条件。
- 输出：`05_metrics/E25_iou_aware_candidate_selection/eval/metrics_summary.csv`，`09_reports/README_E25.md`。

## 2026-06-22 - E26 Safe Groupwise Candidate Ranking

- 状态：finished
- 基础排序器：delta_hgb；安全门控阈值=0.0，margin=0.0。
- E26_E：F1=0.869706，Recall=0.853470，IoU=0.802621，Dice=0.888567，Boundary-F1=0.763860。
- 相对E13_D：F1 -0.000671，IoU +0.002637。
- 结论：未满足预设论文价值条件。
- 补充保守门控 `E26_F`：Val替换率限制不超过25%，测试实际替换19.3149%；F1=0.868988，IoU=0.802934，仍未超过E13_D。
- 总结：组内排序能提高匹配实例的IoU，但会损失少量临界TP，因此保留E13_D作为当前主方法。
- 输出：`05_metrics/E26_safe_groupwise_candidate_ranking/eval/E26_metrics_summary.csv`，`09_reports/E26_safe_groupwise_candidate_ranking_report.md`。

## 2026-06-22 - E27 E13_D + E26/GPU Safe Hybrid

- 状态：finished
- GPU：`cuda`。
- 最佳混合组：`E13_D + HGB/GPU consensus`，F1=0.870736，IoU=0.800359，Dice=0.887203，Boundary-F1=0.766263。
- 相对E13_D：F1 +0.000359，IoU +0.000375。
- 结论：组合方法超过E13_D。
- 输出：`05_metrics/E27_e13d_e26_safe_hybrid/eval/E27_hybrid_summary.csv`，`09_reports/E27_e13d_e26_safe_hybrid_report.md`。

## 2026-06-25 - E28 Recall/IoU Enhancement Modules

- 状态：finished。
- 目的：针对当前 Recall 偏低、IoU/Boundary-F1 提升有限的问题，准备下一轮可插拔增强模块。
- 代码库扫描：YOLO 检测入口为 `10_scripts/detection/run_yolo_detection.py`；SAM2 提示入口为 `10_scripts/inference/run_sam2_with_boxes.py`；E11/E12 后处理分别在 `10_scripts/postprocess/filter_sam2_masks.py` 和 `10_scripts/postprocess/keep_low_conf_small_boxes.py`；E27 安全边界模块在 `10_scripts/e27/`。
- 新增 YOLO 小目标模块：`10_scripts/enhancements/yolo_small_object.py`，包含 CBAM、WIoU、Shape-IoU、P2 检测头 YAML 模板和兼容式权重加载。
- 新增 YOLO 训练入口：`10_scripts/detection/yolo_e28_loss_patch.py`，`10_scripts/detection/train_yolo_e28_small_object.py`。
- 新增 SAM2 混合提示模块：`10_scripts/enhancements/sam2_hybrid_prompts.py`，`10_scripts/inference/run_sam2_hybrid_prompts.py`；支持普通树 box+中心点、小树/低置信框点提示、第一轮 mask 质心二次精修。
- 新增学习型误检过滤：`10_scripts/enhancements/learned_fp_filter.py`，用候选 patch 训练 MobileNetV3-Small/轻量CNN二分类器，阈值建议 0.35。
- 新增自适应 Soft-NMS：`10_scripts/enhancements/adaptive_nms.py`，密集区域使用更严格 IoU 阈值并采用 Soft-NMS 降分保护相邻树冠。
- 新增 SAM2 LoRA 微调脚本：`10_scripts/training/train_sam2_lora_crown.py`，rank=8、alpha=16，BCE+Dice 监督，保存 adapter 不覆盖原 checkpoint。
- 单元测试：`10_scripts/tests/test_adaptive_nms.py` 和 `10_scripts/tests/test_learned_fp_filter.py` 已在 `dl-cuda13` 环境通过。
- 输出：`02_configs/E28_recall_iou_enhancement_modules/E28_config.yaml`，`02_configs/E28_recall_iou_enhancement_modules/yolo_p2_cbam_template.yaml`，`03_runs/crown_E28_recall_iou_enhancement_modules/`。
- 低成本验证：先跑 E28_A 自适应 Soft-NMS，再跑 E28_B/E28_D SAM2 混合提示，并分别接 E11 过滤形成 E28_C/E28_E。
- YOLO框结果：E10_B 和 E28_A 在 42 张 region-blocked test 上完全一致，Precision=0.823201，Recall=0.829870，F1=0.826522；Soft-NMS kept=10108，removed=0。
- E28_B 点提示混合：F1=0.584350，Recall=0.489257，IoU=0.760524，明显劣化。
- E28_C 点提示混合+E11：F1=0.618107，Recall=0.473758，Precision=0.888962，过滤提高 Precision 但无法救回 Recall。
- E28_D 保守 box+中心点+二轮质心：F1=0.836312，Recall=0.824234，IoU=0.787435，仍低于 E10_B 和 E27_D。
- E28_E 保守提示+E11：F1=0.862463，Precision=0.904836，Recall=0.823882，低于 E27_D 的 F1=0.870736。
- 输出：`05_metrics/E28_recall_iou_enhancement_modules/E28_yolo_box_quality_summary.csv`，`05_metrics/E28_recall_iou_enhancement_modules/E28_low_cost_summary.csv`，`09_reports/E28_recall_iou_enhancement_modules_report.md`。
- 结论：低成本 Soft-NMS 和 SAM2 混合提示没有超过当前最佳 E27_D；小树/低置信点-only 策略过于激进，不建议进入主方法。
- 下一步：暂不启动 YOLO P2/Shape-IoU/WIoU 长训或 SAM2 LoRA；若继续提升 Recall，应优先回到 YOLO 训练数据和小树样本增强。

## 2026-06-25 - E29 YOLO Small-Tree Data Enhancement

- 状态：finished。
- 决策背景：停止继续硬调 SAM2 点提示，回到 YOLO 训练数据侧做小树样本重采样和增强。
- 新增数据集：`01_data/yolo_detection_v3_small_tree_aug/`，训练图像由 90 张增强到 343 张，val/test 保持 region-blocked 划分不变。
- 小树候选定义：bbox area <= 2860.0 pixels。
- 训练：基于 `E16_B_yolo26m_single_class_512_pretrained_best.pt` 微调 YOLO26m，best epoch=30，early stopped at epoch 45。
- 权重归档：`08_weights/checkpoints/E29_yolo_small_tree_data_enhancement/E29_B_yolo26m_small_tree_aug_best.pt`。
- YOLO测试指标：Precision=0.874，Recall=0.878，mAP50=0.933，mAP50-95=0.600。
- 42张 region-blocked test 框质量：conf=0.20 时 box Precision=0.818848，Recall=0.905953，F1=0.860201；conf=0.25 时 box Precision=0.838474，Recall=0.890454，F1=0.863683。
- E29_C conf0.20 + SAM2：F1=0.854170，Recall=0.896442，Precision=0.815705。
- E29_D conf0.20 + SAM2 + E11：F1=0.870253，Recall=0.891863，Precision=0.849664，Boundary-F1=0.758272。
- E29_E conf0.20 + SAM2 + E11 + E23：F1=0.870596，Recall=0.892216，Precision=0.850000，IoU=0.795134，Dice=0.883870，Boundary-F1=0.755980。
- E29_I conf0.25 + SAM2 + E11 + E23：F1=0.869717，Recall=0.877069，Precision=0.862487，IoU=0.795886，Dice=0.884394，Boundary-F1=0.756176。
- 对比当前最佳 E27_D：E29_E 的 Recall 明显更高（+0.038042），但 F1 低 0.000140，Precision 低 0.037953，IoU/Dice/Boundary-F1 也低于 E27_D。
- 结论：小树增强训练方向有效，但当前 E11/E23 不足以消化高召回检测器带来的新增 FP；论文主方法暂时仍保留 `E27_D`。
- 输出：`05_metrics/E29_yolo_small_tree_data_enhancement/E29_final_pipeline_summary.csv`，`05_metrics/E29_yolo_small_tree_data_enhancement/E29_yolo_box_quality_summary.csv`，`05_metrics/final_tables/table_E29_yolo_small_tree_data_enhancement.csv`，`09_reports/E29_yolo_small_tree_data_enhancement_report.md`。
- 下一步：围绕 E29 高召回框训练学习型 FP 过滤器或做置信度校准，不再继续硬调 SAM2 点提示。
