#!/usr/bin/env python3
"""Run E24 quality score filtering experiment."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path("/home/yongjian/treedeeplearning/jiajiang/experiment/experiments_crown")
PYTHON = Path("/home/yongjian/anaconda3/envs/dl-cuda13/bin/python")
RUN_DIR = Path("03_runs/crown_E24_quality_score_filter")
METRIC_DIR = Path("05_metrics/E24_quality_score_filter")
PRED_ROOT = Path("04_predictions/E24_quality_score_filter")
ERROR_ROOT = Path("07_error_analysis/E24_quality_score_filter")
VIS_DIR = Path("06_visualizations/E24_quality_score_filter")
WEIGHTS_DIR = Path("08_weights/checkpoints/E24_quality_score_filter")
CONFIG_DIR = Path("02_configs/E24_quality_score_filter")
REPORT_PATH = Path("09_reports/E24_quality_score_filter_report.md")
BASELINE_SUMMARY = Path("05_metrics/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12_summary.csv")


THRESHOLDS = [0.30, 0.40, 0.50, 0.60, 0.70]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-quality", action="store_true")
    parser.add_argument("--skip-error-analysis", action="store_true")
    parser.add_argument("--overwrite-log", action="store_true")
    return parser.parse_args()


def run_command(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n$ " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, text=True)
        log.write(f"\n[exit_code] {proc.returncode}\n")
        return proc.returncode


def setup(args: argparse.Namespace) -> None:
    for d in [RUN_DIR, METRIC_DIR, PRED_ROOT, ERROR_ROOT, VIS_DIR, WEIGHTS_DIR, CONFIG_DIR]:
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    if args.overwrite_log:
        (ROOT / RUN_DIR / "log.txt").write_text("", encoding="utf-8")
    config = '''"""
Experiment: E24_quality_score_filter
Purpose: 少量监督/自动标签的桉树冠质量评分过滤
Dataset: benchmark_v1
Compared with: E13_D_best_E10_plus_E11_plus_E12
Main variable: random_forest_quality_score_threshold
Note: benchmark train/val split is empty, so this run uses image-level cross-fitting as a diagnostic experiment.
"""

input_prediction_dir = "04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12"
model = "random_forest"
thresholds = [0.30, 0.40, 0.50, 0.60, 0.70]
'''
    (ROOT / CONFIG_DIR / "E24_quality_score_filter.py").write_text(config, encoding="utf-8")
    (ROOT / RUN_DIR / "config.py").write_text(config, encoding="utf-8")
    env = subprocess.run(
        [str(PYTHON), "-c", "import sys, torch, sklearn; print(sys.executable); print(torch.__version__); print(torch.cuda.is_available()); print(sklearn.__version__)"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    (ROOT / RUN_DIR / "env.txt").write_text(env.stdout + env.stderr, encoding="utf-8")
    notes = [
        "# E24_quality_score_filter",
        "",
        "- 状态：running",
        "- 主线：E13_D最终预测 -> 实例特征 -> RandomForest质量评分 -> 低质量mask过滤。",
        "- 注意：benchmark train/val为空，因此采用按图像5折cross-fitting，作为诊断实验，不直接作为无泄漏论文最终结果。",
    ]
    (ROOT / RUN_DIR / "notes.md").write_text("\n".join(notes) + "\n", encoding="utf-8")


def run_quality(args: argparse.Namespace) -> None:
    cmd = [
        str(PYTHON),
        "10_scripts/quality/run_quality_score_filter.py",
        "--experiment-id",
        "E24_quality_score_filter",
        "--model",
        "random_forest",
        "--n-folds",
        "5",
        "--thresholds",
    ] + [str(x) for x in THRESHOLDS]
    (ROOT / RUN_DIR / "command.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    if args.skip_quality and (ROOT / METRIC_DIR / "E24_quality_threshold_outputs.csv").exists():
        with (ROOT / RUN_DIR / "log.txt").open("a", encoding="utf-8") as f:
            f.write("skip_quality=True and threshold outputs exist.\n")
        return
    code = run_command(cmd, ROOT / RUN_DIR / "log.txt")
    if code != 0:
        raise RuntimeError("E24 quality scorer failed")


def exp_id_for_threshold(thr: float) -> str:
    return f"E24_B_rf_thr{int(thr * 100):03d}"


def pred_dir_for_threshold(thr: float) -> Path:
    return PRED_ROOT / f"E24_B_rf_thr{int(thr * 100):03d}"


def evaluate_threshold(thr: float) -> Path:
    exp_id = exp_id_for_threshold(thr)
    cmd = [
        str(PYTHON),
        "10_scripts/evaluation/evaluate_instance_segmentation.py",
        "--experiment-id",
        exp_id,
        "--method",
        "random_forest_quality_filter",
        "--dataset",
        "benchmark_v1",
        "--box-strategy",
        f"E13_D_quality_score_thr{thr:.2f}",
        "--model",
        "yolo_sam2_quality_filter",
        "--pred-dir",
        str(pred_dir_for_threshold(thr)),
        "--output-dir",
        str(METRIC_DIR),
    ]
    code = run_command(cmd, ROOT / RUN_DIR / "log.txt")
    if code != 0:
        raise RuntimeError(f"Evaluation failed for {exp_id}")
    return METRIC_DIR / f"{exp_id}_summary.csv"


def classify_errors(thr: float, summary_path: Path, args: argparse.Namespace) -> Path | None:
    if args.skip_error_analysis:
        return None
    exp_id = exp_id_for_threshold(thr)
    cmd = [
        str(PYTHON),
        "10_scripts/analysis/classify_errors.py",
        "--summary-candidates",
        str(summary_path),
        "--prediction-root",
        str(PRED_ROOT),
        "--prediction-dir-override",
        str(pred_dir_for_threshold(thr)),
        "--output-dir",
        str(ERROR_ROOT / exp_id),
        "--paper-vis-dir",
        str(VIS_DIR / exp_id),
        "--final-table",
        str(METRIC_DIR / f"{exp_id}_error_table.csv"),
        "--max-cases-per-type",
        "15",
    ]
    code = run_command(cmd, ROOT / RUN_DIR / "log.txt")
    if code != 0:
        raise RuntimeError(f"Error analysis failed for {exp_id}")
    return ERROR_ROOT / exp_id / "error_summary.csv"


def read_errors(path: Path | None) -> dict[str, int]:
    out = {k: 0 for k in ["E1_truncation", "E2_adhesion", "E3_missed_small_tree", "E4_boundary_error", "E5_false_positive"]}
    if path is None or not (ROOT / path).exists():
        return out
    df = pd.read_csv(ROOT / path)
    for _, row in df.iterrows():
        out[str(row["error_type"])] = int(row["primary_count"])
    return out


def collect_summary(rows: list[dict[str, Any]]) -> pd.DataFrame:
    base = pd.read_csv(ROOT / "05_metrics/E13_combined_best_strategy/E13_combined_best_strategy_summary.csv")
    base_row = base[base["experiment_id"] == "E13_D_best_E10_plus_E11_plus_E12"].iloc[0].to_dict()
    threshold_outputs = pd.read_csv(ROOT / METRIC_DIR / "E24_quality_threshold_outputs.csv")
    out_rows = [{
        "experiment_id": "E13_D_best_E10_plus_E11_plus_E12",
        "quality_threshold": "",
        "F1": base_row["F1"],
        "Recall": base_row["Recall"],
        "Precision": base_row["Precision"],
        "IoU": base_row["IoU"],
        "Dice": base_row["Dice"],
        "removed_instances": 0,
        "kept_instances": "",
        "E1_truncation": base_row.get("E1_truncation", ""),
        "E2_adhesion": base_row.get("E2_adhesion", ""),
        "E3_missed_small_tree": base_row.get("E3_missed_small_tree", ""),
        "E4_boundary_error": base_row.get("E4_boundary_error", ""),
        "E5_false_positive": base_row.get("E5_false_positive", ""),
        "delta_F1_vs_E13_D": 0.0,
        "delta_Recall_vs_E13_D": 0.0,
        "delta_Precision_vs_E13_D": 0.0,
    }]
    for row in rows:
        summary = pd.read_csv(ROOT / row["summary"]).iloc[0].to_dict()
        errors = row["errors"]
        out_info = threshold_outputs[threshold_outputs["threshold"].round(6) == round(row["threshold"], 6)].iloc[0].to_dict()
        out_rows.append({
            "experiment_id": row["experiment_id"],
            "quality_threshold": row["threshold"],
            "F1": summary["F1"],
            "Recall": summary["Recall"],
            "Precision": summary["Precision"],
            "IoU": summary["IoU"],
            "Dice": summary["Dice"],
            "removed_instances": int(out_info["removed"]),
            "kept_instances": int(out_info["kept"]),
            "E1_truncation": errors["E1_truncation"],
            "E2_adhesion": errors["E2_adhesion"],
            "E3_missed_small_tree": errors["E3_missed_small_tree"],
            "E4_boundary_error": errors["E4_boundary_error"],
            "E5_false_positive": errors["E5_false_positive"],
            "delta_F1_vs_E13_D": float(summary["F1"]) - float(base_row["F1"]),
            "delta_Recall_vs_E13_D": float(summary["Recall"]) - float(base_row["Recall"]),
            "delta_Precision_vs_E13_D": float(summary["Precision"]) - float(base_row["Precision"]),
        })
    df = pd.DataFrame(out_rows)
    df.to_csv(ROOT / METRIC_DIR / "E24_quality_score_summary.csv", index=False)
    (ROOT / "05_metrics/final_tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "05_metrics/final_tables/table_E24_quality_score_filter.csv", index=False)
    return df


def plot_outputs(df: pd.DataFrame) -> None:
    (ROOT / VIS_DIR).mkdir(parents=True, exist_ok=True)
    plot_df = df.copy()
    labels = plot_df["experiment_id"].str.replace("E24_B_rf_quality_", "", regex=False).str.replace("E13_D_best_E10_plus_E11_plus_E12", "E13_D", regex=False)
    plt.figure(figsize=(11, 5))
    for metric in ["F1", "Recall", "Precision"]:
        plt.plot(range(len(plot_df)), plot_df[metric].astype(float), marker="o", label=metric)
    plt.xticks(range(len(plot_df)), labels, rotation=25, ha="right")
    plt.ylim(0.78, 0.95)
    plt.ylabel("Score")
    plt.title("E24 Quality Score Filter")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ROOT / VIS_DIR / "E24_quality_score_metrics.png", dpi=300)
    plt.close()

    imp = ROOT / METRIC_DIR / "E24_quality_feature_importance.csv"
    if imp.exists():
        imp_df = pd.read_csv(imp).head(15).iloc[::-1]
        plt.figure(figsize=(8, 6))
        plt.barh(imp_df["feature"], imp_df["importance"])
        plt.xlabel("Importance")
        plt.title("Top Quality Features")
        plt.tight_layout()
        plt.savefig(ROOT / VIS_DIR / "E24_feature_importance.png", dpi=300)
        plt.close()


def update_logs(df: pd.DataFrame) -> None:
    best = df.sort_values("F1", ascending=False).iloc[0]
    fold_metrics = pd.read_csv(ROOT / METRIC_DIR / "E24_quality_model_fold_metrics.csv")
    report_lines = [
        "# E24：少量监督质量评分过滤实验",
        "",
        "## 说明",
        "",
        "benchmark_v1 的 train/val 列表为空，因此本实验采用图像级 5-fold cross-fitting。每个实例由未见过该图像的模型打分，但该实验仍应作为诊断性少量监督实验，不直接等同于独立测试集结果。",
        "",
        "## 质量评分模型",
        "",
        f"- 模型：RandomForestClassifier",
        f"- 平均折内 F1：{fold_metrics['F1'].mean():.6f}",
        f"- 平均 ROC-AUC：{fold_metrics['ROC_AUC'].mean():.6f}",
        f"- 平均 AP：{fold_metrics['AP'].mean():.6f}",
        "",
        "## 汇总结果",
        "",
        "| 实验 | threshold | F1 | Recall | Precision | removed | E5 FP |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in df.iterrows():
        report_lines.append(f"| {row['experiment_id']} | {row['quality_threshold']} | {float(row['F1']):.6f} | {float(row['Recall']):.6f} | {float(row['Precision']):.6f} | {row['removed_instances']} | {row['E5_false_positive']} |")
    report_lines.extend([
        "",
        "## 结论",
        "",
        f"- 当前最优：`{best['experiment_id']}`，F1={float(best['F1']):.6f}。",
        f"- 相对 E13_D F1 变化：{float(best['delta_F1_vs_E13_D']):+.6f}。",
        "- 如果最佳阈值没有超过 E13_D，说明质量评分器应引入真正的人工审核样本或独立训练预测，而不是只依赖当前测试集自动标签。",
    ])
    (ROOT / REPORT_PATH).write_text("\n".join(report_lines), encoding="utf-8")

    # experiment_log
    log_path = ROOT / "experiment_log.csv"
    rows = []
    fields = []
    if log_path.exists():
        with log_path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = list(reader.fieldnames or [])
            rows = list(reader)
    required = [
        "experiment_id", "experiment_name", "stage", "purpose", "dataset_version", "config_path", "work_dir",
        "checkpoint_path", "prediction_dir", "metrics_path", "visualization_dir", "box_strategy", "model_name",
        "main_variable", "IoU", "Dice", "Precision", "Recall", "F1", "match_rate", "truncation_errors",
        "adhesion_errors", "status", "conclusion", "next_action", "date",
    ]
    for field in required:
        if field not in fields:
            fields.append(field)
    new_ids = set(df["experiment_id"]) - {"E13_D_best_E10_plus_E11_plus_E12"}
    rows = [r for r in rows if r.get("experiment_id") not in new_ids]
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for _, row in df[df["experiment_id"].isin(new_ids)].iterrows():
        thr = row["quality_threshold"]
        rows.append({
            "experiment_id": row["experiment_id"],
            "experiment_name": f"质量评分过滤 RF threshold={thr}",
            "stage": "E24",
            "purpose": "基于桉树冠实例特征训练轻量质量评分器，过滤低质量SAM2 mask。",
            "dataset_version": "benchmark_v1",
            "config_path": "02_configs/E24_quality_score_filter/E24_quality_score_filter.py",
            "work_dir": str(RUN_DIR),
            "checkpoint_path": str(WEIGHTS_DIR / "E24_crossfit_quality_scorer.pkl"),
            "prediction_dir": str(pred_dir_for_threshold(float(thr))),
            "metrics_path": str(METRIC_DIR / "E24_quality_score_summary.csv"),
            "visualization_dir": str(VIS_DIR),
            "box_strategy": "E13_D_final_prediction",
            "model_name": "random_forest_quality_scorer",
            "main_variable": f"quality_threshold_{thr}",
            "IoU": row["IoU"],
            "Dice": row["Dice"],
            "Precision": row["Precision"],
            "Recall": row["Recall"],
            "F1": row["F1"],
            "match_rate": row["Recall"],
            "truncation_errors": row["E1_truncation"],
            "adhesion_errors": row["E2_adhesion"],
            "status": "finished",
            "conclusion": f"相对E13_D F1变化 {float(row['delta_F1_vs_E13_D']):+.6f}。",
            "next_action": "若有效，补充人工审核样本与独立训练预测；若无效，保持E13_D为主方法。",
            "date": now,
        })
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({field: r.get(field, "") for field in fields})

    records = [
        "",
        f"## {datetime.now().strftime('%Y-%m-%d')} - E24_quality_score_filter 少量监督质量评分过滤实验",
        "",
        "- 状态：finished",
        "- 主线：基于 `E13_D_best_E10_plus_E11_plus_E12` 的最终预测提取实例特征，使用 RandomForest 做图像级5折 cross-fitting 质量评分。",
        "- 注意：benchmark train/val 为空，因此该结果是诊断性少量监督实验，不能直接替代独立测试集论文结论。",
        f"- 平均折内 F1={fold_metrics['F1'].mean():.6f}，ROC-AUC={fold_metrics['ROC_AUC'].mean():.6f}，AP={fold_metrics['AP'].mean():.6f}。",
    ]
    for _, row in df.iterrows():
        records.append(f"- {row['experiment_id']}：threshold={row['quality_threshold']}，F1={float(row['F1']):.6f}，Recall={float(row['Recall']):.6f}，Precision={float(row['Precision']):.6f}，removed={row['removed_instances']}。")
    records.extend([
        f"- 最优：`{best['experiment_id']}`，相对 E13_D F1 变化 {float(best['delta_F1_vs_E13_D']):+.6f}。",
        "- 输出：`05_metrics/E24_quality_score_filter/E24_quality_score_summary.csv`，`05_metrics/final_tables/table_E24_quality_score_filter.csv`，`09_reports/E24_quality_score_filter_report.md`。",
    ])
    with (ROOT / "experiment_records.md").open("a", encoding="utf-8") as f:
        f.write("\n".join(records) + "\n")

    notes_path = ROOT / RUN_DIR / "notes.md"
    notes = notes_path.read_text(encoding="utf-8")
    notes = notes.replace("- 状态：running", "- 状态：finished")
    notes += f"\n- 最优：`{best['experiment_id']}`，F1={float(best['F1']):.6f}。\n"
    notes_path.write_text(notes, encoding="utf-8")


def main() -> None:
    args = parse_args()
    setup(args)
    run_quality(args)
    rows = []
    for thr in THRESHOLDS:
        exp_id = exp_id_for_threshold(thr)
        summary = evaluate_threshold(thr)
        err = classify_errors(thr, summary, args)
        rows.append({"experiment_id": exp_id, "threshold": thr, "summary": summary, "errors": read_errors(err)})
    df = collect_summary(rows)
    plot_outputs(df)
    update_logs(df)
    print(json.dumps({
        "summary": str(METRIC_DIR / "E24_quality_score_summary.csv"),
        "report": str(REPORT_PATH),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
