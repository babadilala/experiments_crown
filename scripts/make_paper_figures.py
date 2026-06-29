#!/usr/bin/env python3
"""Generate paper-ready figures from collected experiment tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="/home/yongjian/treedeeplearning/jiajiang/experiment/experiments_crown")
    return parser.parse_args()


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def save_both(base: Path) -> None:
    savefig(base.with_suffix(".png"))
    # Re-create current figure is not possible after close, so callers should call pdf separately if needed.


def read_csv(path: Path, logs: list[str]) -> pd.DataFrame:
    if not path.exists():
        logs.append(f"SKIP missing {path}")
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
        logs.append(f"OK read {path} rows={len(df)}")
        return df
    except Exception as exc:
        logs.append(f"FAILED read {path}: {exc}")
        return pd.DataFrame()


def framework_pipeline(out_dir: Path) -> None:
    labels = [
        "UAV RGB image",
        "YOLO crown boxes",
        "Small-tree recall",
        "SAM2 box masks",
        "FP filtering",
        "Final crown instances",
    ]
    fig, ax = plt.subplots(figsize=(12, 2.6))
    ax.axis("off")
    xs = np.linspace(0.08, 0.92, len(labels))
    for idx, (x, label) in enumerate(zip(xs, labels)):
        ax.text(x, 0.55, label, ha="center", va="center", fontsize=10, bbox={"boxstyle": "round,pad=0.35", "facecolor": "#EAF2F8", "edgecolor": "#4F81BD"})
        if idx < len(labels) - 1:
            ax.annotate("", xy=(xs[idx + 1] - 0.055, 0.55), xytext=(x + 0.055, 0.55), arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#555555"})
    ax.set_title("Proposed Tree Crown Instance Segmentation Pipeline", fontsize=13)
    savefig(out_dir / "framework_pipeline.png")


def bar_metrics(df: pd.DataFrame, label_col: str, metrics: list[str], title: str, path: Path) -> None:
    x = np.arange(len(df))
    width = 0.78 / len(metrics)
    plt.figure(figsize=(10, 5))
    for i, metric in enumerate(metrics):
        if metric not in df.columns:
            continue
        offset = (i - (len(metrics) - 1) / 2) * width
        plt.bar(x + offset, pd.to_numeric(df[metric], errors="coerce").fillna(0), width=width, label=metric)
    plt.xticks(x, df[label_col].astype(str), rotation=20, ha="right")
    plt.ylim(0, 1.02)
    plt.ylabel("Score")
    plt.title(title)
    plt.legend(frameon=False)
    plt.grid(axis="y", alpha=0.25)
    savefig(path)


def count_bar(df: pd.DataFrame, label_col: str, count_cols: list[str], title: str, path: Path) -> None:
    available = [c for c in count_cols if c in df.columns]
    if not available:
        return
    x = np.arange(len(df))
    width = 0.78 / len(available)
    plt.figure(figsize=(10, 5))
    for i, col in enumerate(available):
        offset = (i - (len(available) - 1) / 2) * width
        plt.bar(x + offset, pd.to_numeric(df[col], errors="coerce").fillna(0), width=width, label=col)
    plt.xticks(x, df[label_col].astype(str), rotation=20, ha="right")
    plt.ylabel("Count")
    plt.title(title)
    plt.legend(frameon=False, fontsize=8)
    plt.grid(axis="y", alpha=0.25)
    savefig(path)


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    out_dir = root / "results" / "figures" / "paper_figures"
    log_dir = root / "results" / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    logs = [f"root={root}", f"output={out_dir}"]

    framework_pipeline(out_dir)
    logs.append(f"wrote {out_dir / 'framework_pipeline.png'}")

    main_df = read_csv(root / "results" / "tables" / "compare_summary.csv", logs)
    if not main_df.empty:
        bar_metrics(main_df, "method", ["Precision", "Recall", "F1"], "Main Method Comparison", out_dir / "main_results.png")
        bar_metrics(main_df, "method", ["F1", "IoU", "Dice"], "Model Comparison", out_dir / "model_comparison.png")
        logs.append("wrote main_results/model_comparison")

    box_df = read_csv(root / "05_metrics" / "E09_yolo_box_coverage_fix" / "E09_yolo_box_coverage_fix_summary.csv", logs)
    if not box_df.empty:
        label = "experiment_id" if "experiment_id" in box_df.columns else box_df.columns[0]
        bar_metrics(box_df, label, ["Precision", "Recall", "F1"], "YOLO Box Strategy", out_dir / "box_strategy.png")
        logs.append("wrote box_strategy")

    err_df = read_csv(root / "results" / "tables" / "error_analysis_table.csv", logs)
    if err_df.empty:
        err_df = read_csv(root / "05_metrics" / "final_tables" / "table_4_4_error_analysis.csv", logs)
    if not err_df.empty:
        label = "error_type" if "error_type" in err_df.columns else err_df.columns[0]
        count_cols = [c for c in ["count", "primary_count", "primary_error_count", "E1_truncation", "E2_adhesion", "E3_missed_small_tree", "E4_boundary_error", "E5_false_positive"] if c in err_df.columns]
        if count_cols:
            count_bar(err_df, label, count_cols, "Error Analysis", out_dir / "error_analysis.png")
            logs.append("wrote error_analysis")

    ablation_df = read_csv(root / "results" / "tables" / "ablation_summary.csv", logs)
    if not ablation_df.empty:
        bar_metrics(ablation_df, "method", ["Precision", "Recall", "F1"], "Ablation Study", out_dir / "ablation.png")
        logs.append("wrote ablation")

    gen_df = read_csv(root / "results" / "tables" / "generalization_summary.csv", logs)
    if not gen_df.empty:
        bar_metrics(gen_df, "dataset", ["Precision", "Recall", "F1"], "Generalization Test", out_dir / "generalization.png")
        logs.append("wrote generalization")

    log_path = log_dir / "paper_figures_log.txt"
    log_path.write_text("\n".join(logs) + "\n", encoding="utf-8")
    print("\n".join(logs))


if __name__ == "__main__":
    main()
