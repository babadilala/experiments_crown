#!/usr/bin/env python3
"""Plot Exp6 ablation metrics and error counts."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ORDER = ["A0_baseline_raw_box", "A1_box_expand", "A2_split", "A3_full"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", default="results/tables/ablation_summary.csv")
    parser.add_argument("--error", default="results/tables/ablation_error_counts.csv")
    return parser.parse_args()


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def ordered(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["method"] = pd.Categorical(df["method"], categories=ORDER, ordered=True)
    return df.dropna(subset=["method"]).sort_values("method").reset_index(drop=True)


def grouped_bar(df: pd.DataFrame, metrics: list[str], path_png: Path, path_pdf: Path | None = None) -> None:
    x = np.arange(len(df))
    width = 0.78 / len(metrics)
    plt.figure(figsize=(9, 5))
    for idx, metric in enumerate(metrics):
        offset = (idx - (len(metrics) - 1) / 2) * width
        plt.bar(x + offset, df[metric], width=width, label=metric)
    plt.xticks(x, df["method"], rotation=18, ha="right")
    plt.ylim(0, 1.02)
    plt.ylabel("Score")
    plt.title("Exp6 Ablation Metrics")
    plt.legend(frameon=False)
    plt.grid(axis="y", alpha=0.25)
    savefig(path_png)
    if path_pdf is not None:
        grouped_bar(df, metrics, path_pdf, None)


def error_plot(error_df: pd.DataFrame, path: Path) -> None:
    cols = [c for c in ["E1_truncation", "E2_adhesion", "E3_missed_small_tree", "E4_boundary_error", "E5_false_positive"] if c in error_df.columns]
    if not cols:
        cols = ["false_positive_count", "missed_gt_count"]
    plot_df = error_df.copy()
    for col in cols:
        plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce").fillna(0)
    x = np.arange(len(plot_df))
    width = 0.78 / len(cols)
    plt.figure(figsize=(10, 5))
    for idx, col in enumerate(cols):
        offset = (idx - (len(cols) - 1) / 2) * width
        plt.bar(x + offset, plot_df[col], width=width, label=col)
    plt.xticks(x, plot_df["method"], rotation=18, ha="right")
    plt.ylabel("Count")
    plt.title("Exp6 Ablation Error Counts")
    plt.legend(frameon=False, fontsize=8)
    plt.grid(axis="y", alpha=0.25)
    savefig(path)


def module_gain(df: pd.DataFrame, path: Path) -> None:
    base = float(df.iloc[0]["F1"]) if not df.empty else 0.0
    gains = df["F1"].astype(float) - base
    plt.figure(figsize=(8, 4.5))
    plt.bar(df["method"], gains, color=["#6C8EBF", "#D6B656", "#82B366", "#6A4C93"][: len(df)])
    plt.axhline(0, color="black", linewidth=0.8)
    plt.xticks(rotation=18, ha="right")
    plt.ylabel("F1 gain over A0")
    plt.title("Exp6 Module Gain")
    plt.grid(axis="y", alpha=0.25)
    savefig(path)


def main() -> None:
    args = parse_args()
    summary_path = Path(args.summary)
    error_path = Path(args.error)
    figure_dir = summary_path.parents[1] / "figures"
    summary_df = ordered(pd.read_csv(summary_path))
    error_df = ordered(pd.read_csv(error_path)) if error_path.exists() else pd.DataFrame()
    grouped_bar(summary_df, ["Precision", "Recall", "F1", "IoU", "Dice"], figure_dir / "ablation_metrics_bar.png", figure_dir / "ablation_metrics_bar.pdf")
    grouped_bar(summary_df, ["F1", "Recall", "Precision"], figure_dir / "ablation_f1_recall_precision.png")
    if not error_df.empty:
        error_plot(error_df, figure_dir / "ablation_error_counts.png")
    module_gain(summary_df, figure_dir / "ablation_module_gain.png")
    print(f"[plot_exp6_ablation] figures={figure_dir}")


if __name__ == "__main__":
    main()
