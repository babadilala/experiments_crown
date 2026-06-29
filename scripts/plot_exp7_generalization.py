#!/usr/bin/env python3
"""Plot Exp7 generalization metrics and source-target drops."""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", default="results/tables/generalization_summary.csv")
    return parser.parse_args()


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def main() -> None:
    args = parse_args()
    summary_path = Path(args.summary)
    figure_dir = summary_path.parents[1] / "figures"
    log_path = summary_path.parents[1] / "logs" / "generalization_plot_log.txt"
    df = pd.read_csv(summary_path)
    metrics = ["Precision", "Recall", "F1", "IoU", "Dice"]
    x = np.arange(len(df))
    width = 0.78 / len(metrics)
    plt.figure(figsize=(9, 5))
    for idx, metric in enumerate(metrics):
        offset = (idx - (len(metrics) - 1) / 2) * width
        plt.bar(x + offset, df[metric], width=width, label=metric)
    plt.xticks(x, df["dataset"], rotation=12, ha="right")
    plt.ylim(0, 1.02)
    plt.ylabel("Score")
    plt.title("Exp7 Generalization Metrics")
    plt.legend(frameon=False)
    plt.grid(axis="y", alpha=0.25)
    savefig(figure_dir / "generalization_metrics.png")

    if len(df) >= 2 and "F1_drop_vs_source" in df.columns:
        drop_cols = [c for c in df.columns if c.endswith("_drop_vs_source")]
        target = df[df["dataset"] != "source_test"].copy()
        plt.figure(figsize=(9, 4.5))
        x2 = np.arange(len(drop_cols))
        values = [float(target.iloc[0][c]) for c in drop_cols]
        plt.bar(x2, values, color="#B85450")
        plt.xticks(x2, [c.replace("_drop_vs_source", "") for c in drop_cols], rotation=15, ha="right")
        plt.axhline(0, color="black", linewidth=0.8)
        plt.ylabel("Drop from source")
        plt.title("Exp7 Generalization Drop")
        plt.grid(axis="y", alpha=0.25)
        savefig(figure_dir / "generalization_drop.png")
        log_path.write_text(f"status=plotted_source_target\nfigures={figure_dir}\n", encoding="utf-8")
    else:
        stale = figure_dir / "generalization_drop.png"
        recycle_msg = ""
        if stale.exists():
            recycle_dir = summary_path.parents[2] / "recycle_bin" / "exp7_generalization"
            recycle_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            dst = recycle_dir / f"{stale.stem}_{stamp}{stale.suffix}"
            shutil.move(str(stale), str(dst))
            recycle_msg = f"stale_generalization_drop_moved_to={dst}\n"
        log_path.write_text(
            "status=source_only\nmessage=target_test is unavailable; generalization_drop.png was not generated.\n" + recycle_msg,
            encoding="utf-8",
        )
    print(f"[plot_exp7_generalization] figures={figure_dir}")


if __name__ == "__main__":
    main()
