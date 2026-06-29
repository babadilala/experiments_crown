#!/usr/bin/env python3
"""Run Exp7 source/target generalization evaluation for the full method."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from exp_eval_utils import evaluate_dataset, save_excel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/exp7_generalization.yaml")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def eval_split(config: dict[str, Any], split_key: str, threshold: float) -> tuple[list[dict[str, Any]], dict[str, Any] | None, str]:
    split = config.get(split_key, {})
    image_dir_raw = str(split.get("image_dir", "") or "").strip()
    ann_dir_raw = str(split.get("ann_path", "") or "").strip()
    pred_dir_raw = str(split.get("pred_dir", "") or "").strip()
    if not image_dir_raw or not ann_dir_raw or not pred_dir_raw:
        return [], None, f"SKIP {split_key}: image_dir/ann_path/pred_dir is empty."
    image_dir = Path(image_dir_raw)
    ann_dir = Path(ann_dir_raw)
    pred_dir = Path(pred_dir_raw)
    if not image_dir.exists() or not ann_dir.exists() or not pred_dir.exists():
        return [], None, f"SKIP {split_key}: missing path image={image_dir.exists()} ann={ann_dir.exists()} pred={pred_dir.exists()}"
    rows, summary = evaluate_dataset(image_dir, ann_dir, pred_dir, threshold, split_key, split_key, split_key)
    return rows, summary, f"OK {split_key}: images={summary['images']} F1={summary['F1']:.6f} P={summary['Precision']:.6f} R={summary['Recall']:.6f}"


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    threshold = float(config.get("evaluation", {}).get("iou_threshold", 0.5))
    table_dir = Path(config["output"]["table_dir"])
    log_dir = Path(config["output"]["log_dir"])
    table_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    logs = [f"config={Path(args.config).resolve()}", f"iou_threshold={threshold}"]
    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for split_key in ["source_test", "target_test"]:
        rows, summary, message = eval_split(config, split_key, threshold)
        logs.append(message)
        all_rows.extend(rows)
        if summary is not None:
            summaries.append(summary)

    per_image_df = pd.DataFrame(all_rows)
    summary_df = pd.DataFrame(summaries)
    if len(summary_df) >= 2:
        source = summary_df[summary_df["dataset"] == "source_test"].iloc[0]
        for metric in ["Precision", "Recall", "F1", "IoU", "Dice"]:
            summary_df[f"{metric}_drop_vs_source"] = source[metric] - summary_df[metric]
    else:
        logs.append("target_test is unavailable; generalization drop cannot be computed yet.")

    per_image_path = table_dir / "generalization_per_image.csv"
    summary_path = table_dir / "generalization_summary.csv"
    xlsx_path = table_dir / "generalization_summary.xlsx"
    per_image_df.to_csv(per_image_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    save_excel(xlsx_path, {"summary": summary_df, "per_image": per_image_df})
    logs.extend([f"per_image={per_image_path}", f"summary={summary_path}", f"xlsx={xlsx_path}"])
    log_path = log_dir / "generalization_log.txt"
    log_path.write_text("\n".join(logs) + "\n", encoding="utf-8")
    print("\n".join(logs))


if __name__ == "__main__":
    main()
