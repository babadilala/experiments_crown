#!/usr/bin/env python3
"""Summarize E25 metrics, selector analysis, plots, README and experiment logs."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


METHODS = [
    ("E13_D_baseline", "E13_D_region_test"),
    ("E23_baseline_optional", "E23_region_test"),
    ("E25_A_candidate_selection_only", "E25_A_candidate_selection_only"),
    ("E25_B_candidate_selection_plus_E11", "E25_B_candidate_selection_plus_E11"),
    ("E25_C_candidate_selection_plus_E11_plus_E23", "E25_C_candidate_selection_plus_E11_plus_E23"),
    ("E25_D_oracle_upper_bound_analysis_only", "E25_D_oracle_upper_bound"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", default="05_metrics/E25_iou_aware_candidate_selection/eval")
    parser.add_argument("--selector-dir", default="05_metrics/E25_iou_aware_candidate_selection/selector")
    parser.add_argument("--model-dir", default="08_weights/checkpoints/E25_iou_aware_candidate_selection")
    parser.add_argument("--visualization-dir", default="06_visualizations/E25_iou_aware_candidate_selection")
    parser.add_argument("--readme", default="09_reports/README_E25.md")
    return parser.parse_args()


def markdown_table(df: pd.DataFrame, float_digits: int = 6) -> str:
    columns = list(df.columns)
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in df.iterrows():
        values = []
        for col in columns:
            value = row[col]
            if isinstance(value, float):
                values.append(f"{value:.{float_digits}f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    args = parse_args(); eval_dir = Path(args.eval_dir); vis_dir = Path(args.visualization_dir)
    vis_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for method, exp_id in METHODS:
        path = eval_dir / f"{exp_id}_summary.csv"
        if not path.exists(): continue
        row = pd.read_csv(path).iloc[0].to_dict(); row["method"] = method; rows.append(row)
    metrics = pd.DataFrame(rows)
    error_root = Path("07_error_analysis/E25_iou_aware_candidate_selection")
    error_map = {
        "E13_D_baseline": "E13_D_region_test",
        "E23_baseline_optional": "E23_region_test",
        "E25_A_candidate_selection_only": "E25_A_candidate_selection_only",
        "E25_B_candidate_selection_plus_E11": "E25_B_candidate_selection_plus_E11",
        "E25_C_candidate_selection_plus_E11_plus_E23": "E25_C_candidate_selection_plus_E11_plus_E23",
        "E25_D_oracle_upper_bound_analysis_only": "E25_D_oracle_upper_bound",
    }
    for error_type in ["E1_truncation", "E2_adhesion", "E3_missed_small_tree", "E4_boundary_error", "E5_false_positive"]:
        metrics[error_type] = 0
    for idx, row in metrics.iterrows():
        error_path = error_root / error_map.get(row["method"], "") / "error_summary.csv"
        if error_path.exists():
            error_df = pd.read_csv(error_path)
            counts = dict(zip(error_df.error_type, error_df.primary_count))
            for error_type in counts:
                if error_type in metrics.columns:
                    metrics.loc[idx, error_type] = int(counts[error_type])
    selection = pd.read_csv(Path(args.selector_dir) / "per_instance_selection.csv")
    test_sel = selection[selection.split == "test"]
    selector_metrics = pd.read_csv(Path(args.selector_dir) / "selector_regression_metrics.csv")
    selected_model = test_sel.model.iloc[0] if len(test_sel) else "unknown"
    test_stats = {
        "mean_selected_candidate_iou": test_sel.selected_true_iou.mean(),
        "mean_raw_candidate_iou": test_sel.raw_box_true_iou.mean(),
        "mean_oracle_candidate_iou": test_sel.oracle_best_iou.mean(),
        "mean_gain_over_raw": test_sel.gain_over_raw.mean(),
        "oracle_gain_over_raw": test_sel.oracle_gain_over_raw.mean(),
        "improved_bbox_ratio": (test_sel.gain_over_raw > 1e-9).mean(),
        "mean_regret": test_sel.regret.mean(),
    }
    metrics["mean_selected_candidate_iou"] = ""
    metrics["mean_gain_over_raw"] = ""
    for idx, row in metrics.iterrows():
        if row["method"].startswith("E25_A") or row["method"].startswith("E25_B") or row["method"].startswith("E25_C"):
            metrics.loc[idx, "mean_selected_candidate_iou"] = test_stats["mean_selected_candidate_iou"]
            metrics.loc[idx, "mean_gain_over_raw"] = test_stats["mean_gain_over_raw"]
        elif row["method"].startswith("E25_D"):
            metrics.loc[idx, "mean_selected_candidate_iou"] = test_stats["mean_oracle_candidate_iou"]
            metrics.loc[idx, "mean_gain_over_raw"] = test_stats["oracle_gain_over_raw"]
    metrics.to_csv(eval_dir / "metrics_summary.csv", index=False)
    metrics.to_csv(eval_dir / "compare_E13_E23_E25.csv", index=False)
    test_sel.to_csv(eval_dir / "per_instance_selection.csv", index=False)

    freq = test_sel.selected_candidate_type.value_counts().rename_axis("candidate_type").reset_index(name="selected_count")
    freq["selected_ratio"] = freq.selected_count / max(1, freq.selected_count.sum())
    freq.to_csv(eval_dir / "candidate_selection_frequency.csv", index=False)
    subset_rows = []
    for subset, frame in [("small_tree", test_sel[test_sel.is_small_box > 0]), ("large_tree", test_sel[test_sel.is_small_box <= 0]), ("high_density", test_sel[test_sel.is_high_density_region > 0]), ("low_density", test_sel[test_sel.is_high_density_region <= 0])]:
        subset_rows.append({"subset": subset, "count": len(frame), "mean_raw_iou": frame.raw_box_true_iou.mean(), "mean_selected_iou": frame.selected_true_iou.mean(), "mean_oracle_iou": frame.oracle_best_iou.mean(), "mean_gain": frame.gain_over_raw.mean(), "improved_ratio": (frame.gain_over_raw > 1e-9).mean()})
    pd.DataFrame(subset_rows).to_csv(eval_dir / "subset_selection_analysis.csv", index=False)

    importance_path = Path(args.model_dir) / "feature_importance.csv"
    if importance_path.exists():
        imp = pd.read_csv(importance_path).head(20).iloc[::-1]
        plt.figure(figsize=(8, 7)); plt.barh(imp.feature, imp.importance); plt.xlabel("Importance"); plt.title("E25 RF Feature Importance"); plt.tight_layout(); plt.savefig(vis_dir / "feature_importance.png", dpi=300); plt.close()
    plt.figure(figsize=(10, 5))
    for metric in ["F1", "IoU", "Dice", "Boundary_F1"]:
        if metric in metrics: plt.plot(metrics.method, metrics[metric], marker="o", label=metric)
    plt.xticks(rotation=30, ha="right"); plt.ylabel("Score"); plt.legend(); plt.tight_layout(); plt.savefig(vis_dir / "E25_method_metrics.png", dpi=300); plt.close()

    base = metrics[metrics.method == "E13_D_baseline"].iloc[0]
    formal = metrics[metrics.method.isin(["E25_B_candidate_selection_plus_E11", "E25_C_candidate_selection_plus_E11_plus_E23"])]
    best = formal.sort_values("IoU", ascending=False).iloc[0]
    valuable = (best.IoU - base.IoU >= 0.003 and best.Dice - base.Dice >= 0.002 and best.F1 - base.F1 >= -0.002 and best.Recall - base.Recall >= -0.003)
    val_row = selector_metrics[(selector_metrics.model == selected_model) & (selector_metrics.split == "val")].iloc[0]
    test_row = selector_metrics[(selector_metrics.model == selected_model) & (selector_metrics.split == "test")].iloc[0]
    readme = [
        "# E25：基于 IoU 感知的多候选树冠掩膜选择模块", "",
        "## 1. 实验目的", "", "对每个 E10+E12 YOLO 框生成多种轻微扰动 SAM2 候选，并由仅使用 train 标签训练的 IoU 回归器选择边界质量最高的候选。", "",
        "## 2. 数据与 split", "", "使用 `yolo_detection_v2_single_class` 的 region-blocked split：train=90、val=23、test=42。训练仅使用 train，模型选择仅使用 val，test 只用于最终评价。", "",
        "## 3. 候选类型", "", "raw_box、0.97微缩、1.03/1.05微扩、中心正点、弱负点、raw+E23轻量精修。当前SAM2路径保留 predicted IoU；稳定的全分辨率logits接口不可用，因此跳过mask阈值候选。", "",
        "## 4. 特征", "", "检测框、mask形貌、SAM2分数、RGB/ExG/VARI、边界梯度、局部框密度和候选类型one-hot；GT字段不进入特征。", "",
        "## 5. Selector", "", f"训练 RandomForestRegressor 与 HistGradientBoostingRegressor；val选择模型为 `{selected_model}`。", f"Val MAE={val_row.MAE:.6f}，selected IoU={val_row.mean_selected_iou:.6f}；Test MAE={test_row.MAE:.6f}，selected IoU={test_row.mean_selected_iou:.6f}。", "",
        "## 6. 最终对比", "", markdown_table(metrics[["method","Precision","Recall","F1","IoU","Dice","Boundary_F1","TP","FP","FN","E1_truncation","E5_false_positive"]]), "",
        "## 7. 候选选择分析", "", f"Test raw候选平均IoU={test_stats['mean_raw_candidate_iou']:.6f}，selector={test_stats['mean_selected_candidate_iou']:.6f}，oracle={test_stats['mean_oracle_candidate_iou']:.6f}。", f"selector平均增益={test_stats['mean_gain_over_raw']:+.6f}，oracle平均增益={test_stats['oracle_gain_over_raw']:+.6f}，selector regret={test_stats['mean_regret']:.6f}。", "",
        "## 8. 小树与高密度子集", "", markdown_table(pd.DataFrame(subset_rows)), "",
        "## 9. 候选选择频次", "", markdown_table(freq), "",
        "## 10. Oracle 上限", "", "E25_D 使用 test GT 选候选，仅用于理论上限分析，绝不作为正式方法。", "",
        "## 11. 可视化", "", "good/bad、小树、高密度、raw-selected-oracle及E13/E25最终对比位于 `06_visualizations/E25_iou_aware_candidate_selection/`。", "",
        "## 12. 结论", "", f"论文价值判断：{'满足预设条件，可考虑纳入主方法。' if valuable else '未满足预设条件，暂不纳入主方法。'}", f"相对region-blocked E13_D，最佳正式版本 `{best.method}`：IoU {best.IoU-base.IoU:+.6f}，Dice {best.Dice-base.Dice:+.6f}，F1 {best.F1-base.F1:+.6f}，Recall {best.Recall-base.Recall:+.6f}。", "",
        "## 13. 失败分析与下一步", "", "若oracle增益明显而selector增益有限，瓶颈是selector；若oracle也低，瓶颈是候选生成。后续应据此选择增强回归器或增加真正互补的边界候选。", "",
        f"项目绝对路径：`{Path.cwd().resolve()}`",
    ]
    Path(args.readme).parent.mkdir(parents=True, exist_ok=True); Path(args.readme).write_text("\n".join(readme), encoding="utf-8")

    # Log and records.
    log_path = Path("experiment_log.csv")
    with log_path.open(newline="", encoding="utf-8") as f: reader=csv.DictReader(f); fields=list(reader.fieldnames or []); old=list(reader)
    old = [r for r in old if r.get("experiment_id") not in {"E25_A_candidate_selection_only","E25_B_candidate_selection_plus_E11","E25_C_candidate_selection_plus_E11_plus_E23","E25_D_oracle_upper_bound"}]
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for _, row in metrics.iterrows():
        exp_id = row.experiment_id
        if not str(exp_id).startswith("E25_"): continue
        rec = {k:"" for k in fields}; rec.update({"experiment_id":exp_id,"experiment_name":row.method,"stage":"E25","purpose":"IoU-aware多候选SAM2掩膜选择","dataset_version":"benchmark_v1_region_blocked_test","config_path":"02_configs/E25_iou_aware_candidate_selection/E25_config.py","work_dir":"03_runs/crown_E25_iou_aware_candidate_selection","checkpoint_path":str(Path(args.model_dir)/f"iou_selector_{selected_model}.pkl"),"prediction_dir":f"04_predictions/E25_iou_aware_candidate_selection/{exp_id}","metrics_path":str(eval_dir/"metrics_summary.csv"),"visualization_dir":str(vis_dir),"box_strategy":"E10_E12_boxes","model_name":f"SAM2+{selected_model}","main_variable":row.method,"IoU":row.IoU,"Dice":row.Dice,"Precision":row.Precision,"Recall":row.Recall,"F1":row.F1,"match_rate":row.Recall,"status":"finished","conclusion":f"region-blocked test IoU={row.IoU:.6f}, F1={row.F1:.6f}","next_action":"根据oracle与selector增益差异决定增强候选或增强回归器","date":now}); old.append(rec)
    with log_path.open("w",newline="",encoding="utf-8") as f: writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(old)
    records_path = Path("experiment_records.md")
    records_text = records_path.read_text(encoding="utf-8")
    if "- E25 IoU-aware多候选SAM2掩膜选择" not in records_text:
        with records_path.open("a",encoding="utf-8") as f:
            f.write(f"\n## {datetime.now().strftime('%Y-%m-%d')} - E25 IoU-aware多候选SAM2掩膜选择\n\n- 状态：finished\n- split：region-blocked train=90/val=23/test=42，test GT未参与训练或调参。\n- selector：{selected_model}。\n- raw/selector/oracle候选平均IoU：{test_stats['mean_raw_candidate_iou']:.6f}/{test_stats['mean_selected_candidate_iou']:.6f}/{test_stats['mean_oracle_candidate_iou']:.6f}。\n- 最佳正式版本：{best.method}，F1={best.F1:.6f}，IoU={best.IoU:.6f}，Dice={best.Dice:.6f}，Boundary-F1={best.Boundary_F1:.6f}。\n- 结论：{'满足' if valuable else '未满足'}预设论文价值条件。\n- 输出：`05_metrics/E25_iou_aware_candidate_selection/eval/metrics_summary.csv`，`09_reports/README_E25.md`。\n")
    print(f"summary: {eval_dir/'metrics_summary.csv'}\nreadme: {args.readme}")


if __name__ == "__main__":
    main()
