#!/usr/bin/env python3
"""Run eucalyptus crown feature postprocess experiments E19/E20/E22/E23."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path("/home/yongjian/treedeeplearning/jiajiang/experiment/experiments_crown")
PYTHON = Path("/home/yongjian/anaconda3/envs/dl-cuda13/bin/python")
BASE_INPUT = Path("04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12")
BASE_SUMMARY = Path("05_metrics/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12_summary.csv")
IMAGE_DIR = Path("01_data/benchmark_v1/images")
PRED_ROOT = Path("04_predictions")
METRIC_ROOT = Path("05_metrics")
ERROR_ROOT = Path("07_error_analysis")
VIS_ROOT = Path("06_visualizations")
CONFIG_ROOT = Path("02_configs")
REPORT_ROOT = Path("09_reports")


EXPERIMENTS: list[dict[str, Any]] = [
    {
        "id": "E19_eucalyptus_crown_morphology_filter",
        "stage": "E19",
        "name": "桉树冠形貌先验过滤",
        "mode": "morphology",
        "purpose": "在E13_D最终预测后加入桉树树冠圆度、实心度、长宽比等形貌先验，进一步降低误检。",
        "main_variable": "morphology_filter",
        "extra": [],
    },
    {
        "id": "E20_rgb_vegetation_index_filter",
        "stage": "E20",
        "name": "RGB植被指数过滤",
        "mode": "vegetation",
        "purpose": "利用RGB派生ExG/VARI、绿色比例和阴影比例过滤裸土、阴影和林间空隙假阳性。",
        "main_variable": "rgb_vegetation_filter",
        "extra": [],
    },
    {
        "id": "E22_small_tree_true_false_classifier",
        "stage": "E22",
        "name": "小树真假候选判别",
        "mode": "small_tree_classifier",
        "purpose": "针对E12带来的小树候选，利用小目标形貌、植被响应和局部密度区分真小树与假小树。",
        "main_variable": "small_tree_feature_classifier",
        "extra": [],
    },
    {
        "id": "E23_crown_boundary_refinement",
        "stage": "E23",
        "name": "树冠边界形态学精修",
        "mode": "boundary_refine",
        "purpose": "对E13_D最终mask进行闭运算填孔和开运算去毛刺，验证边界精修是否改善指标与可视化。",
        "main_variable": "boundary_refine",
        "extra": ["--closing-radius", "3", "--opening-radius", "2"],
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-postprocess", action="store_true")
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


def write_config(exp: dict[str, Any]) -> Path:
    cfg_dir = ROOT / CONFIG_ROOT / exp["id"]
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / f"{exp['id']}.py"
    content = f'''"""
Experiment: {exp["id"]}
Purpose: {exp["purpose"]}
Dataset: benchmark_v1
Compared with: E13_D_best_E10_plus_E11_plus_E12
Main variable: {exp["main_variable"]}
"""

experiment_id = "{exp["id"]}"
input_prediction_dir = "{BASE_INPUT}"
mode = "{exp["mode"]}"
dataset_version = "benchmark_v1"
'''
    cfg_path.write_text(content, encoding="utf-8")
    return cfg_path


def setup_run(exp: dict[str, Any], cfg_path: Path, args: argparse.Namespace) -> Path:
    run_dir = ROOT / "03_runs" / f"crown_{exp['id']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.overwrite_log:
        (run_dir / "log.txt").write_text("", encoding="utf-8")
    (run_dir / "config.py").write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
    env_cmd = [str(PYTHON), "-c", "import sys, torch, cv2, numpy; print(sys.executable); print(torch.__version__); print(torch.cuda.is_available()); print(cv2.__version__)"]
    result = subprocess.run(env_cmd, cwd=ROOT, capture_output=True, text=True)
    (run_dir / "env.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
    notes = [
        f"# {exp['id']}",
        "",
        f"- 目的：{exp['purpose']}",
        f"- 输入：`{BASE_INPUT}`",
        f"- 唯一变量：`{exp['main_variable']}`",
        "- 状态：running",
        "",
    ]
    (run_dir / "notes.md").write_text("\n".join(notes), encoding="utf-8")
    return run_dir


def run_postprocess(exp: dict[str, Any], run_dir: Path, args: argparse.Namespace) -> Path:
    output_dir = PRED_ROOT / exp["id"]
    feature_log = METRIC_ROOT / exp["id"] / f"{exp['id']}_feature_log.csv"
    cmd = [
        str(PYTHON),
        "10_scripts/postprocess/eucalyptus_crown_feature_postprocess.py",
        "--experiment-id",
        exp["id"],
        "--input-pred",
        str(BASE_INPUT),
        "--output-pred",
        str(output_dir),
        "--image-dir",
        str(IMAGE_DIR),
        "--mode",
        exp["mode"],
        "--feature-log",
        str(feature_log),
    ] + exp.get("extra", [])
    (run_dir / "command.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    if args.skip_postprocess and (ROOT / output_dir / "prediction_index.csv").exists():
        with (run_dir / "log.txt").open("a", encoding="utf-8") as f:
            f.write("skip_postprocess=True and prediction exists.\n")
        return output_dir
    code = run_command(cmd, run_dir / "log.txt")
    if code != 0:
        raise RuntimeError(f"Postprocess failed for {exp['id']}")
    return output_dir


def evaluate(exp: dict[str, Any], pred_dir: Path, run_dir: Path) -> Path:
    out_dir = METRIC_ROOT / exp["id"]
    cmd = [
        str(PYTHON),
        "10_scripts/evaluation/evaluate_instance_segmentation.py",
        "--experiment-id",
        exp["id"],
        "--method",
        exp["main_variable"],
        "--dataset",
        "benchmark_v1",
        "--box-strategy",
        "E13_D_plus_" + exp["main_variable"],
        "--model",
        "yolo_sam2_postprocess",
        "--pred-dir",
        str(pred_dir),
        "--output-dir",
        str(out_dir),
    ]
    code = run_command(cmd, run_dir / "log.txt")
    if code != 0:
        raise RuntimeError(f"Evaluation failed for {exp['id']}")
    return out_dir / f"{exp['id']}_summary.csv"


def classify_errors(exp: dict[str, Any], summary_path: Path, pred_dir: Path, run_dir: Path, args: argparse.Namespace) -> Path | None:
    if args.skip_error_analysis:
        return None
    out_dir = ERROR_ROOT / exp["id"]
    vis_dir = VIS_ROOT / exp["id"]
    final_table = METRIC_ROOT / exp["id"] / f"{exp['id']}_error_table.csv"
    cmd = [
        str(PYTHON),
        "10_scripts/analysis/classify_errors.py",
        "--summary-candidates",
        str(summary_path),
        "--prediction-root",
        "04_predictions",
        "--prediction-dir-override",
        str(pred_dir),
        "--output-dir",
        str(out_dir),
        "--paper-vis-dir",
        str(vis_dir),
        "--final-table",
        str(final_table),
        "--max-cases-per-type",
        "15",
    ]
    code = run_command(cmd, run_dir / "log.txt")
    if code != 0:
        raise RuntimeError(f"Error classification failed for {exp['id']}")
    return out_dir / "error_summary.csv"


def read_summary(path: Path) -> dict[str, Any]:
    return pd.read_csv(ROOT / path if not path.is_absolute() else path).iloc[0].to_dict()


def error_counts(path: Path | None) -> dict[str, int]:
    counts = {k: 0 for k in ["E1_truncation", "E2_adhesion", "E3_missed_small_tree", "E4_boundary_error", "E5_false_positive"]}
    if path is None or not (ROOT / path if not path.is_absolute() else path).exists():
        return counts
    df = pd.read_csv(ROOT / path if not path.is_absolute() else path)
    for _, row in df.iterrows():
        counts[str(row["error_type"])] = int(row["primary_count"])
    return counts


def feature_removed_count(exp: dict[str, Any]) -> tuple[int, int]:
    path = ROOT / METRIC_ROOT / exp["id"] / f"{exp['id']}_feature_log.csv"
    if not path.exists():
        return 0, 0
    df = pd.read_csv(path)
    removed = int((df["keep_or_remove"] == "remove").sum())
    kept = int((df["keep_or_remove"] == "keep").sum())
    return kept, removed


def write_summary_table(rows: list[dict[str, Any]]) -> pd.DataFrame:
    base = pd.read_csv(ROOT / "05_metrics/E13_combined_best_strategy/E13_combined_best_strategy_summary.csv")
    base_row = base[base["experiment_id"] == "E13_D_best_E10_plus_E11_plus_E12"].iloc[0].to_dict()
    out_rows = []
    base_out = {
        "experiment_id": "E13_D_best_E10_plus_E11_plus_E12",
        "module": "baseline_final_method",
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
    }
    out_rows.append(base_out)
    for row in rows:
        summary = row["summary"]
        errors = row["errors"]
        kept, removed = feature_removed_count(row["exp"])
        out_rows.append({
            "experiment_id": row["exp"]["id"],
            "module": row["exp"]["main_variable"],
            "F1": summary["F1"],
            "Recall": summary["Recall"],
            "Precision": summary["Precision"],
            "IoU": summary["IoU"],
            "Dice": summary["Dice"],
            "removed_instances": removed,
            "kept_instances": kept,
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
    out_dir = ROOT / METRIC_ROOT / "E19_E20_E22_E23_crown_feature_optimization"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "crown_feature_optimization_summary.csv", index=False)
    final_dir = ROOT / METRIC_ROOT / "final_tables"
    final_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(final_dir / "table_E19_E20_E22_E23_crown_feature_optimization.csv", index=False)
    return df


def plot_summary(df: pd.DataFrame) -> None:
    out_dir = ROOT / VIS_ROOT / "E19_E20_E22_E23_crown_feature_optimization"
    out_dir.mkdir(parents=True, exist_ok=True)
    methods = df["module"].tolist()
    x = range(len(methods))
    plt.figure(figsize=(12, 5))
    for metric in ["F1", "Recall", "Precision"]:
        plt.plot(list(x), df[metric].astype(float), marker="o", label=metric)
    plt.xticks(list(x), methods, rotation=25, ha="right")
    plt.ylim(0.78, 0.94)
    plt.ylabel("Score")
    plt.title("Eucalyptus Crown Feature Optimization")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "feature_optimization_metrics.png", dpi=300)
    plt.close()

    errors = ["E1_truncation", "E2_adhesion", "E3_missed_small_tree", "E4_boundary_error", "E5_false_positive"]
    plt.figure(figsize=(12, 5))
    bottom = [0] * len(df)
    for err in errors:
        vals = pd.to_numeric(df[err], errors="coerce").fillna(0).tolist()
        plt.bar(methods, vals, bottom=bottom, label=err)
        bottom = [b + v for b, v in zip(bottom, vals)]
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Primary Error Count")
    plt.title("Error Type Comparison")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "feature_optimization_errors.png", dpi=300)
    plt.close()


def update_experiment_log(df: pd.DataFrame, rows: list[dict[str, Any]]) -> None:
    path = ROOT / "experiment_log.csv"
    existing: list[dict[str, str]] = []
    fields: list[str] = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = list(reader.fieldnames or [])
            existing = list(reader)
    field_set = set(fields)
    for required in [
        "experiment_id", "experiment_name", "stage", "purpose", "dataset_version", "config_path", "work_dir",
        "checkpoint_path", "prediction_dir", "metrics_path", "visualization_dir", "box_strategy", "model_name",
        "main_variable", "IoU", "Dice", "Precision", "Recall", "F1", "match_rate", "truncation_errors",
        "adhesion_errors", "status", "conclusion", "next_action", "date",
    ]:
        if required not in field_set:
            fields.append(required)
            field_set.add(required)
    new_ids = {row["exp"]["id"] for row in rows}
    existing = [row for row in existing if row.get("experiment_id") not in new_ids]
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    df_idx = {row["experiment_id"]: row for _, row in df.iterrows()}
    for item in rows:
        exp = item["exp"]
        summary = item["summary"]
        table_row = df_idx[exp["id"]]
        existing.append({
            "experiment_id": exp["id"],
            "experiment_name": exp["name"],
            "stage": exp["stage"],
            "purpose": exp["purpose"],
            "dataset_version": "benchmark_v1",
            "config_path": str(CONFIG_ROOT / exp["id"] / f"{exp['id']}.py"),
            "work_dir": str(Path("03_runs") / f"crown_{exp['id']}"),
            "checkpoint_path": "",
            "prediction_dir": str(PRED_ROOT / exp["id"]),
            "metrics_path": str(METRIC_ROOT / exp["id"] / f"{exp['id']}_summary.csv"),
            "visualization_dir": str(VIS_ROOT / exp["id"]),
            "box_strategy": "E13_D_final_prediction",
            "model_name": "yolo_sam2_postprocess",
            "main_variable": exp["main_variable"],
            "IoU": summary["IoU"],
            "Dice": summary["Dice"],
            "Precision": summary["Precision"],
            "Recall": summary["Recall"],
            "F1": summary["F1"],
            "match_rate": summary["match_rate"],
            "truncation_errors": summary["truncation_errors"],
            "adhesion_errors": summary["adhesion_errors"],
            "status": "finished",
            "conclusion": f"相对E13_D F1变化 {float(table_row['delta_F1_vs_E13_D']):+.6f}。",
            "next_action": "若提升有限，优先分析被移除实例特征并调整阈值；若提升明显，纳入最终组合消融。",
            "date": now,
        })
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in existing:
            writer.writerow({field: row.get(field, "") for field in fields})


def write_report(df: pd.DataFrame) -> None:
    report = ROOT / REPORT_ROOT / "E19_E20_E22_E23_crown_feature_optimization_report.md"
    best = df.sort_values("F1", ascending=False).iloc[0]
    lines = [
        "# E19/E20/E22/E23：桉树冠特征先验优化实验",
        "",
        "## 实验目的",
        "",
        "在当前最终方法 `E13_D_best_E10_plus_E11_plus_E12` 的基础上，验证桉树冠形貌、RGB植被响应、小树真假判别和边界形态学精修是否能继续提升结果。",
        "",
        "## 汇总结果",
        "",
        "| 实验 | 模块 | F1 | Recall | Precision | removed | E5 FP |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in df.iterrows():
        lines.append(
            f"| {row['experiment_id']} | {row['module']} | {float(row['F1']):.6f} | {float(row['Recall']):.6f} | {float(row['Precision']):.6f} | {row['removed_instances']} | {row['E5_false_positive']} |"
        )
    lines.extend([
        "",
        "## 结论",
        "",
        f"- 当前表内最优为 `{best['experiment_id']}`，F1={float(best['F1']):.6f}。",
        f"- 相对 E13_D 的 F1 变化为 {float(best['delta_F1_vs_E13_D']):+.6f}。",
        "- 如果新增模块没有超过 E13_D，说明当前最终方法的轻量过滤已经接近最优，后续应转向更强的检测器误检建模或小样本监督质量评分。",
        "",
        "## 输出",
        "",
        "- 汇总表：`05_metrics/E19_E20_E22_E23_crown_feature_optimization/crown_feature_optimization_summary.csv`",
        "- 论文表：`05_metrics/final_tables/table_E19_E20_E22_E23_crown_feature_optimization.csv`",
        "- 可视化：`06_visualizations/E19_E20_E22_E23_crown_feature_optimization/`",
    ])
    report.write_text("\n".join(lines), encoding="utf-8")


def update_records(df: pd.DataFrame) -> None:
    path = ROOT / "experiment_records.md"
    best = df.sort_values("F1", ascending=False).iloc[0]
    lines = [
        "",
        f"## {datetime.now().strftime('%Y-%m-%d')} - E19/E20/E22/E23 桉树冠特征先验优化实验",
        "",
        "- 状态：finished",
        "- 主线：基于 `E13_D_best_E10_plus_E11_plus_E12` 的最终预测继续做轻量后处理，不使用人工框，不重新训练大模型。",
    ]
    for _, row in df.iterrows():
        lines.append(f"- {row['experiment_id']}：F1={float(row['F1']):.6f}，Recall={float(row['Recall']):.6f}，Precision={float(row['Precision']):.6f}，removed={row['removed_instances']}。")
    lines.extend([
        f"- 最优：`{best['experiment_id']}`，相对 E13_D F1 变化 {float(best['delta_F1_vs_E13_D']):+.6f}。",
        "- 输出：`05_metrics/E19_E20_E22_E23_crown_feature_optimization/crown_feature_optimization_summary.csv`，`05_metrics/final_tables/table_E19_E20_E22_E23_crown_feature_optimization.csv`，`09_reports/E19_E20_E22_E23_crown_feature_optimization_report.md`。",
        "- 下一步：若新增特征过滤提升有限，建议改为基于少量人工审核样本训练质量评分器，而不是继续加硬阈值。",
    ])
    with path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    for exp in EXPERIMENTS:
        cfg_path = write_config(exp)
        run_dir = setup_run(exp, cfg_path, args)
        pred_dir = run_postprocess(exp, run_dir, args)
        summary_path = evaluate(exp, pred_dir, run_dir)
        error_path = classify_errors(exp, summary_path, pred_dir, run_dir, args)
        summary = read_summary(summary_path)
        errors = error_counts(error_path)
        rows.append({"exp": exp, "summary": summary, "errors": errors})
        notes_path = run_dir / "notes.md"
        notes = notes_path.read_text(encoding="utf-8")
        notes = notes.replace("- 状态：running", "- 状态：finished")
        notes += f"\n- F1={summary['F1']}，Recall={summary['Recall']}，Precision={summary['Precision']}。\n"
        notes_path.write_text(notes, encoding="utf-8")

    df = write_summary_table(rows)
    plot_summary(df)
    write_report(df)
    update_experiment_log(df, rows)
    update_records(df)
    print(json.dumps({
        "summary": "05_metrics/E19_E20_E22_E23_crown_feature_optimization/crown_feature_optimization_summary.csv",
        "report": "09_reports/E19_E20_E22_E23_crown_feature_optimization_report.md",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
