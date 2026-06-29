#!/usr/bin/env python3
"""Plot comparison metrics for journal figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHOD_ORDER = ["U-Net", "DeepLabV3+", "Mask R-CNN", "YOLO-seg", "SAM2 box", "ZS-TreeSeg", "Ours"]
COLORS = {
    "U-Net": "#6C8EBF",
    "DeepLabV3+": "#4FA3A5",
    "Mask R-CNN": "#B85450",
    "YOLO-seg": "#82B366",
    "SAM2 box": "#D6B656",
    "ZS-TreeSeg": "#A64D79",
    "Ours": "#6A4C93",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", default="results/tables/compare_summary.csv")
    return parser.parse_args()


def ordered_summary(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["method"] = pd.Categorical(df["method"], categories=METHOD_ORDER, ordered=True)
    return df.dropna(subset=["method"]).sort_values("method").reset_index(drop=True)


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def grouped_bar(df: pd.DataFrame, metrics: list[str], path_png: Path, path_pdf: Path | None = None) -> None:
    x = np.arange(len(df))
    width = 0.78 / len(metrics)
    plt.figure(figsize=(10, 5))
    for idx, metric in enumerate(metrics):
        offset = (idx - (len(metrics) - 1) / 2) * width
        plt.bar(x + offset, df[metric], width=width, label=metric)
    plt.xticks(x, df["method"], rotation=20, ha="right")
    plt.ylim(0, 1.02)
    plt.ylabel("Score")
    plt.title("Comparison of Segmentation Metrics")
    plt.legend(frameon=False, ncol=min(len(metrics), 5))
    plt.grid(axis="y", alpha=0.25)
    savefig(path_png)
    if path_pdf is not None:
        grouped_bar(df, metrics, path_pdf, None)


def line_rank(df: pd.DataFrame, path: Path) -> None:
    metrics = ["Precision", "Recall", "F1", "IoU", "Dice"]
    rank_df = df[["method"] + metrics].copy()
    for metric in metrics:
        rank_df[metric] = rank_df[metric].rank(ascending=False, method="min")
    x = np.arange(len(metrics))
    plt.figure(figsize=(9, 5))
    for _, row in rank_df.iterrows():
        plt.plot(x, [row[m] for m in metrics], marker="o", label=row["method"], color=COLORS.get(row["method"]))
    plt.xticks(x, metrics)
    plt.gca().invert_yaxis()
    plt.yticks(range(1, len(df) + 1))
    plt.ylabel("Rank (lower is better)")
    plt.title("Method Ranking Across Metrics")
    plt.legend(frameon=False, ncol=3)
    plt.grid(axis="y", alpha=0.25)
    savefig(path)


def line_rank_pair(df: pd.DataFrame, path_png: Path, path_pdf: Path) -> None:
    line_rank(df, path_png)
    line_rank(df, path_pdf)


def main() -> None:
    args = parse_args()
    summary_path = Path(args.summary)
    df = ordered_summary(summary_path)
    figure_dir = summary_path.parents[1] / "figures"
    grouped_bar(
        df,
        ["Precision", "Recall", "F1", "IoU", "Dice"],
        figure_dir / "compare_metrics_bar.png",
        figure_dir / "compare_metrics_bar.pdf",
    )
    grouped_bar(df, ["F1", "IoU", "Dice"], figure_dir / "compare_f1_iou_dice.png", figure_dir / "compare_f1_iou_dice.pdf")
    grouped_bar(df, ["Precision", "Recall"], figure_dir / "compare_precision_recall.png", figure_dir / "compare_precision_recall.pdf")
    line_rank_pair(df, figure_dir / "compare_method_rank.png", figure_dir / "compare_method_rank.pdf")
    print(f"[plot_compare_results] figures={figure_dir}")


if __name__ == "__main__":
    main()
