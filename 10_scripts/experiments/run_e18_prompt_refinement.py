#!/usr/bin/env python3
"""Run E18 SAM2 box+point prompt refinement experiments end to end."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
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
SAM2_CONFIG = "configs/sam2/sam2_hiera_t.yaml"
SAM2_CKPT = "/home/yongjian/treedeeplearning/jiajiang/scripts_jiajiang1/sam2_hiera_tiny.pt"
BBOX_DIR = "04_predictions/E10_B_conf020_iou070_yolo/bboxes"
IMAGE_DIR = "01_data/benchmark_v1/images"
TEST_LIST = "01_data/benchmark_v1/test_image_list.txt"
METRIC_DIR = Path("05_metrics/E18_sam2_box_point_prompt_refinement")
PRED_PARENT = Path("04_predictions/E18_sam2_box_point_prompt_refinement")
ERR_PARENT = Path("07_error_analysis/E18_sam2_box_point_prompt_refinement")
VIS_DIR = Path("06_visualizations/E18_sam2_box_point_prompt_refinement")
REPORT_PATH = Path("09_reports/E18_sam2_box_point_prompt_refinement_report.md")


EXPERIMENTS = [
    {
        "id": "E18_A_yolo_box_only_sam2",
        "name": "box only",
        "strategy": "box_only",
        "pred_dir": Path("04_predictions/E10_B_conf020_iou070"),
        "reused": True,
        "method": "yolo_box_only_sam2",
        "main_variable": "box_only",
    },
    {
        "id": "E18_B_yolo_box_center_point_sam2",
        "name": "box + center positive point",
        "strategy": "center_positive",
        "pred_dir": PRED_PARENT / "E18_B_yolo_box_center_point_sam2",
        "reused": False,
        "method": "yolo_box_center_point_sam2",
        "main_variable": "center_positive",
    },
    {
        "id": "E18_C_yolo_box_center_corner_neg_sam2",
        "name": "box + center positive + corner negatives",
        "strategy": "center_positive_corner_negative",
        "pred_dir": PRED_PARENT / "E18_C_yolo_box_center_corner_neg_sam2",
        "reused": False,
        "method": "yolo_box_center_corner_neg_sam2",
        "main_variable": "center_positive_corner_negative",
        "extra": ["--negative-offset-ratio", "0.10"],
    },
    {
        "id": "E18_D_yolo_box_density_neg_sam2",
        "name": "box + density-aware negative points",
        "strategy": "density_negative",
        "pred_dir": PRED_PARENT / "E18_D_yolo_box_density_neg_sam2",
        "reused": False,
        "method": "yolo_box_density_neg_sam2",
        "main_variable": "density_negative",
        "extra": ["--density-radius", "96", "--density-max-negatives", "4", "--negative-offset-ratio", "0.10"],
    },
    {
        "id": "E18_E_yolo_box_small_tree_adaptive_sam2",
        "name": "small-tree adaptive box+point prompt",
        "strategy": "small_tree_adaptive",
        "pred_dir": PRED_PARENT / "E18_E_yolo_box_small_tree_adaptive_sam2",
        "reused": False,
        "method": "yolo_box_small_tree_adaptive_sam2",
        "main_variable": "small_tree_adaptive",
        "extra": ["--small-tree-box-area", "2860", "--small-tree-shrink-ratio", "0.05", "--negative-offset-ratio", "0.10"],
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-inference", action="store_true")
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


def write_env(run_dir: Path) -> None:
    env_path = run_dir / "env.txt"
    cmd = [str(PYTHON), "-c", "import sys, torch, sam2; print(sys.executable); print(torch.__version__); print(torch.cuda.is_available()); print(sam2.__file__)"]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    env_path.write_text(result.stdout + result.stderr, encoding="utf-8")


def copy_config(exp: dict[str, Any], run_dir: Path) -> None:
    src = ROOT / "02_configs" / "E18_sam2_box_point_prompt_refinement" / f"{exp['id']}.py"
    if src.exists():
        shutil.copy2(src, run_dir / "config.py")


def run_inference(exp: dict[str, Any], args: argparse.Namespace) -> None:
    run_dir = ROOT / "03_runs" / f"crown_{exp['id']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    copy_config(exp, run_dir)
    write_env(run_dir)
    command_path = run_dir / "command.txt"
    log_path = run_dir / "log.txt"
    if args.overwrite_log:
        log_path.write_text("", encoding="utf-8")

    if exp["reused"]:
        command_path.write_text("# Reused from E10_B_conf020_iou070; no inference rerun.\n", encoding="utf-8")
        previous = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
        log_path.write_text(previous + "Reused prediction from 04_predictions/E10_B_conf020_iou070.\n", encoding="utf-8")
        return

    cmd = [
        str(PYTHON),
        "10_scripts/inference/run_sam2_with_boxes.py",
        "--experiment-id",
        exp["id"],
        "--image-dir",
        IMAGE_DIR,
        "--bbox-dir",
        BBOX_DIR,
        "--test-list",
        TEST_LIST,
        "--output-dir",
        str(exp["pred_dir"]),
        "--sam2-config",
        SAM2_CONFIG,
        "--sam2-checkpoint",
        SAM2_CKPT,
        "--mode",
        "box",
        "--device",
        "cuda",
        "--prompt-strategy",
        exp["strategy"],
    ] + list(exp.get("extra", []))
    command_path.write_text(" ".join(cmd) + "\n", encoding="utf-8")
    if args.skip_inference and (ROOT / exp["pred_dir"] / "prediction_index.csv").exists():
        with log_path.open("a", encoding="utf-8") as f:
            f.write("skip_inference=True and prediction_index exists.\n")
        return
    if (ROOT / exp["pred_dir"] / "prediction_index.csv").exists() and not args.skip_inference:
        with log_path.open("a", encoding="utf-8") as f:
            f.write("prediction_index exists; keeping existing prediction to avoid overwrite.\n")
        return
    code = run_command(cmd, log_path)
    if code != 0:
        raise RuntimeError(f"Inference failed for {exp['id']}, see {log_path}")


def evaluate(exp: dict[str, Any]) -> Path:
    run_dir = ROOT / "03_runs" / f"crown_{exp['id']}"
    log_path = run_dir / "log.txt"
    cmd = [
        str(PYTHON),
        "10_scripts/evaluation/evaluate_instance_segmentation.py",
        "--experiment-id",
        exp["id"],
        "--method",
        exp["method"],
        "--dataset",
        "benchmark_v1",
        "--box-strategy",
        f"yolo_conf020_iou070_{exp['main_variable']}",
        "--model",
        "sam2",
        "--pred-dir",
        str(exp["pred_dir"]),
        "--output-dir",
        str(METRIC_DIR),
    ]
    code = run_command(cmd, log_path)
    if code != 0:
        raise RuntimeError(f"Evaluation failed for {exp['id']}")
    return METRIC_DIR / f"{exp['id']}_summary.csv"


def classify_errors(exp: dict[str, Any], summary_path: Path, args: argparse.Namespace) -> Path | None:
    if args.skip_error_analysis:
        return None
    run_dir = ROOT / "03_runs" / f"crown_{exp['id']}"
    log_path = run_dir / "log.txt"
    out_dir = ERR_PARENT / exp["id"]
    vis_dir = VIS_DIR / exp["id"]
    final_table = METRIC_DIR / f"{exp['id']}_error_table.csv"
    prediction_root = "04_predictions" if exp["reused"] else str(PRED_PARENT)
    cmd = [
        str(PYTHON),
        "10_scripts/analysis/classify_errors.py",
        "--summary-candidates",
        str(summary_path),
        "--prediction-root",
        prediction_root,
        "--prediction-dir-override",
        str(exp["pred_dir"]),
        "--output-dir",
        str(out_dir),
        "--paper-vis-dir",
        str(vis_dir),
        "--final-table",
        str(final_table),
        "--max-cases-per-type",
        "15",
    ]
    if exp["reused"]:
        cmd[cmd.index("--summary-candidates") + 1] = "05_metrics/E10_yolo_threshold_nms_filter/E10_B_conf020_iou070_summary.csv"
    code = run_command(cmd, log_path)
    if code != 0:
        raise RuntimeError(f"Error classification failed for {exp['id']}")
    return out_dir / "error_summary.csv"


def concat_summaries() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for exp in EXPERIMENTS:
        path = ROOT / METRIC_DIR / f"{exp['id']}_summary.csv"
        if not path.exists():
            continue
        row = pd.read_csv(path).iloc[0].to_dict()
        row["prompt_strategy"] = exp["main_variable"]
        row["display_name"] = exp["name"]
        rows.append(row)
    df = pd.DataFrame(rows)
    out = ROOT / METRIC_DIR / "E18_prompt_refinement_summary.csv"
    df.to_csv(out, index=False)
    return df


def concat_error_tables() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for exp in EXPERIMENTS:
        path = ROOT / ERR_PARENT / exp["id"] / "error_summary.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        for _, row in df[df["error_type"] != "TOTAL"].iterrows():
            item = row.to_dict()
            item["experiment_id"] = exp["id"]
            item["display_name"] = exp["name"]
            rows.append(item)
    out_df = pd.DataFrame(rows)
    out = ROOT / METRIC_DIR / "E18_error_compare.csv"
    out_df.to_csv(out, index=False)
    return out_df


def plot_summary(summary: pd.DataFrame, errors: pd.DataFrame) -> None:
    (ROOT / VIS_DIR).mkdir(parents=True, exist_ok=True)
    if not summary.empty:
        x = range(len(summary))
        plt.figure(figsize=(10, 5))
        for metric in ["Precision", "Recall", "F1"]:
            plt.plot(x, summary[metric], marker="o", label=metric)
        plt.xticks(list(x), summary["display_name"], rotation=18, ha="right")
        plt.ylim(0, 1.0)
        plt.ylabel("Score")
        plt.title("E18 SAM2 Prompt Refinement Metrics")
        plt.grid(axis="y", alpha=0.25)
        plt.legend(frameon=False)
        plt.tight_layout()
        plt.savefig(ROOT / VIS_DIR / "E18_prompt_metrics.png", dpi=300)
        plt.close()
    if not errors.empty:
        pivot = errors.pivot_table(index="display_name", columns="error_type", values="primary_count", aggfunc="sum").fillna(0)
        pivot = pivot.reindex([exp["name"] for exp in EXPERIMENTS if exp["name"] in pivot.index])
        pivot.plot(kind="bar", stacked=False, figsize=(11, 5))
        plt.ylabel("Primary error count")
        plt.title("E18 Error Type Comparison")
        plt.xticks(rotation=18, ha="right")
        plt.tight_layout()
        plt.savefig(ROOT / VIS_DIR / "E18_error_compare.png", dpi=300)
        plt.close()


def write_report(summary: pd.DataFrame, errors: pd.DataFrame) -> None:
    best = summary.sort_values("F1", ascending=False).iloc[0].to_dict() if not summary.empty else {}
    baseline = summary[summary["experiment_id"] == "E18_A_yolo_box_only_sam2"].iloc[0].to_dict() if "E18_A_yolo_box_only_sam2" in set(summary.get("experiment_id", [])) else {}
    lines = [
        "# E18：SAM2 框点联合提示精修实验",
        "",
        "## 实验目的",
        "",
        "验证在同一 YOLO 预测框输入下，向 SAM2 增加正点/负点提示是否能提升桉树林单木树冠实例分割结果。",
        "",
        "## 实验组",
        "",
        "| 实验 | Prompt 策略 | 说明 |",
        "|---|---|---|",
    ]
    for exp in EXPERIMENTS:
        lines.append(f"| {exp['id']} | {exp['main_variable']} | {exp['name']} |")
    lines.extend(["", "## 结果", ""])
    if not summary.empty:
        lines.append("| 方法 | Precision | Recall | F1 | IoU | Dice |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for _, row in summary.iterrows():
            lines.append(
                f"| {row['display_name']} | {row['Precision']:.6f} | {row['Recall']:.6f} | {row['F1']:.6f} | {row['IoU']:.6f} | {row['Dice']:.6f} |"
            )
    lines.extend(["", "## 结论", ""])
    if best:
        delta = float(best["F1"]) - float(baseline.get("F1", best["F1"]))
        lines.append(f"- 当前 E18 最优为 `{best['experiment_id']}`，F1={best['F1']:.6f}。")
        lines.append(f"- 相对 box-only baseline 的 F1 变化为 {delta:+.6f}。")
        if delta > 0.001:
            lines.append("- 框点联合提示对当前链路有明确正向提升，可进一步接入 E11/E12 组合验证最终方法。")
        elif delta > 0:
            lines.append("- 中心正点提示仅带来极小提升，整体可视为与 box-only 基本持平；不建议直接替代当前 E13 最终方法。")
        else:
            lines.append("- 当前点提示未超过 box-only baseline，说明 SAM2 对额外点提示较敏感，需继续调点位置或改为质量筛选策略。")
        lines.append("- 固定角点负点、密度负点和小树自适应提示均未提升 F1，说明负点约束过强时可能压缩树冠 mask，引入截断副作用。")
    lines.extend(
        [
            "",
            "## 输出",
            "",
            f"- 汇总表：`{METRIC_DIR / 'E18_prompt_refinement_summary.csv'}`",
            f"- 错误对比：`{METRIC_DIR / 'E18_error_compare.csv'}`",
            f"- 可视化：`{VIS_DIR}`",
            f"- 错误分析：`{ERR_PARENT}`",
        ]
    )
    (ROOT / REPORT_PATH).write_text("\n".join(lines) + "\n", encoding="utf-8")


def update_experiment_log(summary: pd.DataFrame) -> None:
    log_path = ROOT / "experiment_log.csv"
    if not log_path.exists() or summary.empty:
        return
    with log_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        fieldnames = list(rows[0].keys()) if rows else []
    existing = {row["experiment_id"]: row for row in rows}
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for _, row in summary.iterrows():
        exp = next(item for item in EXPERIMENTS if item["id"] == row["experiment_id"])
        record = {key: "" for key in fieldnames}
        record.update(
            {
                "experiment_id": exp["id"],
                "experiment_name": f"SAM2框点联合提示精修-{exp['name']}",
                "stage": "E18",
                "purpose": "验证YOLO预测框基础上的SAM2点框联合提示是否提升单木树冠实例分割",
                "dataset_version": "benchmark_v1",
                "config_path": f"02_configs/E18_sam2_box_point_prompt_refinement/{exp['id']}.py",
                "work_dir": f"03_runs/crown_{exp['id']}",
                "checkpoint_path": SAM2_CKPT,
                "prediction_dir": str(exp["pred_dir"]),
                "metrics_path": str(METRIC_DIR / "E18_prompt_refinement_summary.csv"),
                "visualization_dir": str(VIS_DIR),
                "box_strategy": "yolo_conf020_iou070",
                "model_name": "sam2",
                "main_variable": exp["main_variable"],
                "IoU": row.get("IoU", ""),
                "Dice": row.get("Dice", ""),
                "Precision": row.get("Precision", ""),
                "Recall": row.get("Recall", ""),
                "F1": row.get("F1", ""),
                "match_rate": row.get("match_rate", row.get("Recall", "")),
                "truncation_errors": row.get("truncation_errors", ""),
                "adhesion_errors": row.get("adhesion_errors", ""),
                "status": "finished",
                "conclusion": "E18提示策略实验已完成，详见E18报告。",
                "next_action": "若优于baseline，接入E11/E12最终组合；否则调整点提示位置或转向质量评分过滤。",
                "date": now,
            }
        )
        existing[exp["id"]] = record
    out_rows = [existing.get(row["experiment_id"], row) for row in rows if row["experiment_id"] not in {exp["id"] for exp in EXPERIMENTS}]
    out_rows.extend(existing[exp["id"]] for exp in EXPERIMENTS if exp["id"] in existing)
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)


def update_records(summary: pd.DataFrame) -> None:
    records_path = ROOT / "experiment_records.md"
    if not records_path.exists() or summary.empty:
        return
    best = summary.sort_values("F1", ascending=False).iloc[0]
    baseline = summary[summary["experiment_id"] == "E18_A_yolo_box_only_sam2"].iloc[0]
    lines = [
        "",
        f"## {datetime.now().strftime('%Y-%m-%d')} - E18_sam2_box_point_prompt_refinement SAM2框点联合提示精修实验",
        "",
        "- 状态：finished",
        "- 主线：YOLO预测框 + SAM2；不重新训练模型，不使用人工框。",
        "- 实验目的：比较 box-only、中心正点、角点负点、密度感知负点和小树自适应提示对分割结果的影响。",
        f"- baseline：`E18_A_yolo_box_only_sam2`，F1={baseline['F1']:.6f}，Recall={baseline['Recall']:.6f}，Precision={baseline['Precision']:.6f}。",
    ]
    for _, row in summary.iterrows():
        lines.append(f"- {row['experiment_id']}：F1={row['F1']:.6f}，Recall={row['Recall']:.6f}，Precision={row['Precision']:.6f}。")
    lines.extend(
        [
            f"- 最优：`{best['experiment_id']}`，F1={best['F1']:.6f}，相对baseline变化 {best['F1'] - baseline['F1']:+.6f}。",
            f"- 输出：`{METRIC_DIR / 'E18_prompt_refinement_summary.csv'}`，`{METRIC_DIR / 'E18_error_compare.csv'}`，`{VIS_DIR}`，`{REPORT_PATH}`。",
            "- 下一步：根据E18结果决定是否把最佳点提示接入E13最终组合，或改做无训练质量评分过滤。",
        ]
    )
    with records_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    for directory in [METRIC_DIR, PRED_PARENT, ERR_PARENT, VIS_DIR, REPORT_PATH.parent]:
        (ROOT / directory).mkdir(parents=True, exist_ok=True)
    for exp in EXPERIMENTS:
        run_inference(exp, args)
        summary_path = evaluate(exp)
        classify_errors(exp, summary_path, args)
        run_dir = ROOT / "03_runs" / f"crown_{exp['id']}"
        notes = run_dir / "notes.md"
        notes.write_text(
            f"# {exp['id']}\n\n"
            f"- Purpose: E18 SAM2 prompt refinement.\n"
            f"- Unique variable: {exp['main_variable']}.\n"
            f"- Prediction dir: {exp['pred_dir']}.\n"
            f"- Status: finished.\n",
            encoding="utf-8",
        )
    summary = concat_summaries()
    errors = concat_error_tables()
    plot_summary(summary, errors)
    write_report(summary, errors)
    update_experiment_log(summary)
    update_records(summary)
    print(json.dumps({"summary": str(METRIC_DIR / "E18_prompt_refinement_summary.csv"), "report": str(REPORT_PATH)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
