#!/usr/bin/env python3
"""Plot error summary charts for E08/E04 error analysis."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-csv", default="07_error_analysis/E04_error_analysis/error_summary.csv")
    parser.add_argument("--output-dir", default="07_error_analysis/E04_error_analysis/charts")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with Path(args.summary_csv).open(newline="", encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if row["error_type"] != "TOTAL"]

    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        fallback = output_dir / "error_chart_unavailable.txt"
        fallback.write_text(f"matplotlib unavailable: {exc}\n", encoding="utf-8")
        print(fallback)
        return

    labels = [row["error_type"] for row in rows]
    counts = [int(row["primary_count"]) for row in rows]
    ratios = [float(row["primary_ratio"]) for row in rows]

    plt.figure(figsize=(9, 4.8))
    bars = plt.bar(labels, counts, color=["#d95f02", "#7570b3", "#1b9e77", "#e7298a", "#66a61e"])
    plt.ylabel("Primary error count")
    plt.xticks(rotation=25, ha="right")
    for bar, ratio in zip(bars, ratios):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{ratio:.1%}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_dir / "error_primary_count_bar.png", dpi=180)
    plt.close()

    plt.figure(figsize=(6, 6))
    plt.pie(counts, labels=labels, autopct="%1.1f%%", startangle=90)
    plt.tight_layout()
    plt.savefig(output_dir / "error_primary_ratio_pie.png", dpi=180)
    plt.close()

    print(f"charts: {output_dir}")


if __name__ == "__main__":
    main()
