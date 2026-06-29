#!/usr/bin/env python3
"""Collect experiment 0-7 result tables into paper-ready summaries."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from exp_eval_utils import save_excel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="/home/yongjian/treedeeplearning/jiajiang/experiment/experiments_crown")
    return parser.parse_args()


def read_optional(path: Path, logs: list[str]) -> pd.DataFrame:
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


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    table_dir = root / "results" / "tables"
    log_dir = root / "results" / "logs"
    table_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    logs = [f"root={root}"]

    sources = {
        "main_results": root / "results" / "tables" / "compare_summary.csv",
        "ablation": root / "results" / "tables" / "ablation_summary.csv",
        "error_analysis": root / "05_metrics" / "final_tables" / "table_4_4_error_analysis.csv",
        "generalization": root / "results" / "tables" / "generalization_summary.csv",
        "box_strategy": root / "05_metrics" / "E09_yolo_box_coverage_fix" / "E09_yolo_box_coverage_fix_summary.csv",
        "threshold_nms": root / "05_metrics" / "E10_yolo_threshold_nms_filter" / "E10_sam2_summary.csv",
        "fp_filter": root / "05_metrics" / "E11_false_positive_filter" / "E11_false_positive_filter_summary.csv",
        "small_tree": root / "05_metrics" / "E12_small_tree_recall_enhancement" / "E12_small_tree_recall_summary.csv",
        "final_combination": root / "05_metrics" / "E13_combined_best_strategy" / "E13_combined_best_strategy_summary.csv",
    }
    sheets: dict[str, pd.DataFrame] = {}
    for name, path in sources.items():
        df = read_optional(path, logs)
        if df.empty:
            continue
        sheets[name] = df
        if name in {"main_results", "ablation", "error_analysis", "generalization"}:
            out_name = {
                "main_results": "main_results_table.csv",
                "ablation": "ablation_table.csv",
                "error_analysis": "error_analysis_table.csv",
                "generalization": "generalization_table.csv",
            }[name]
            out_path = table_dir / out_name
            df.to_csv(out_path, index=False)
            logs.append(f"wrote {out_path}")

    xlsx_path = table_dir / "all_experiment_summary.xlsx"
    if sheets:
        save_excel(xlsx_path, sheets)
        logs.append(f"wrote {xlsx_path}")
    else:
        logs.append("No tables collected; workbook not written.")

    log_path = log_dir / "all_results_collect_log.txt"
    log_path.write_text("\n".join(logs) + "\n", encoding="utf-8")
    print("\n".join(logs))


if __name__ == "__main__":
    main()
