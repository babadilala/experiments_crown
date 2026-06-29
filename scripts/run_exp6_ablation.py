#!/usr/bin/env python3
"""Run Exp6 ablation evaluation for baseline, box expansion, split, and full method."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from exp_eval_utils import evaluate_dataset, save_excel


METHOD_ORDER = ["baseline", "box_expand", "split", "full"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/exp6_ablation.yaml")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_existing_error_counts(root: Path, pred_dir: Path, method_name: str) -> dict[str, Any]:
    candidates = sorted((root / "05_metrics").glob("**/*.csv"))
    keys = {pred_dir.name, method_name}
    found: dict[str, Any] = {}
    for path in candidates:
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        text_cols = [c for c in ["experiment_id", "method", "modules"] if c in df.columns]
        if not text_cols:
            continue
        mask = pd.Series(False, index=df.index)
        for col in text_cols:
            values = df[col].astype(str)
            for key in keys:
                if key:
                    mask = mask | values.str.contains(key, regex=False, na=False)
        if not mask.any():
            continue
        row = df[mask].iloc[-1].to_dict()
        for src, dst in [
            ("truncation_errors", "E1_truncation"),
            ("adhesion_errors", "E2_adhesion"),
            ("E1_truncation", "E1_truncation"),
            ("E2_adhesion", "E2_adhesion"),
            ("E3_missed_small_tree", "E3_missed_small_tree"),
            ("E4_boundary_error", "E4_boundary_error"),
            ("E5_false_positive", "E5_false_positive"),
        ]:
            if src in row and pd.notna(row[src]):
                found[dst] = row[src]
        if found:
            found["error_source"] = str(path)
            return found
    return found


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)
    root = Path(config["project_root"])
    image_dir = Path(config["test_image_dir"])
    ann_dir = Path(config["test_ann_path"])
    threshold = float(config.get("evaluation", {}).get("iou_threshold", 0.5))
    table_dir = Path(config["output"]["table_dir"])
    log_dir = Path(config["output"]["log_dir"])
    table_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    logs = [f"config={config_path.resolve()}", f"iou_threshold={threshold}"]
    per_image_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []

    for key in METHOD_ORDER:
        method_cfg = config.get("methods", {}).get(key, {})
        method_name = method_cfg.get("name", key)
        pred_dir_str = method_cfg.get("pred_dir", "")
        if not pred_dir_str:
            logs.append(f"SKIP {method_name}: pred_dir is empty.")
            continue
        pred_dir = Path(pred_dir_str)
        if not pred_dir.exists():
            logs.append(f"SKIP {method_name}: missing pred_dir={pred_dir}")
            continue
        rows, summary = evaluate_dataset(image_dir, ann_dir, pred_dir, threshold, method_name, key, "benchmark_v1")
        per_image_rows.extend(rows)
        existing_errors = find_existing_error_counts(root, pred_dir, method_name)
        summary.update(existing_errors)
        summary_rows.append(summary)
        error_row = {
            "method": method_name,
            "method_key": key,
            "TP": summary["TP"],
            "FP": summary["FP"],
            "FN": summary["FN"],
            "false_positive_count": summary["FP"],
            "missed_gt_count": summary["FN"],
            "E1_truncation": existing_errors.get("E1_truncation", ""),
            "E2_adhesion": existing_errors.get("E2_adhesion", ""),
            "E3_missed_small_tree": existing_errors.get("E3_missed_small_tree", ""),
            "E4_boundary_error": existing_errors.get("E4_boundary_error", ""),
            "E5_false_positive": existing_errors.get("E5_false_positive", summary["FP"]),
            "error_source": existing_errors.get("error_source", "matched TP/FP/FN only"),
        }
        error_rows.append(error_row)
        logs.append(f"OK {method_name}: pred_dir={pred_dir}, F1={summary['F1']:.6f}, P={summary['Precision']:.6f}, R={summary['Recall']:.6f}")

    per_image_df = pd.DataFrame(per_image_rows)
    summary_df = pd.DataFrame(summary_rows)
    error_df = pd.DataFrame(error_rows)

    per_image_path = table_dir / "ablation_results_per_image.csv"
    summary_path = table_dir / "ablation_summary.csv"
    xlsx_path = table_dir / "ablation_summary.xlsx"
    error_path = table_dir / "ablation_error_counts.csv"
    per_image_df.to_csv(per_image_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    error_df.to_csv(error_path, index=False)
    save_excel(xlsx_path, {"summary": summary_df, "per_image": per_image_df, "error_counts": error_df})

    logs.extend([f"per_image={per_image_path}", f"summary={summary_path}", f"xlsx={xlsx_path}", f"error_counts={error_path}"])
    log_path = log_dir / "exp6_ablation_log.txt"
    log_path.write_text("\n".join(logs) + "\n", encoding="utf-8")
    print("\n".join(logs))


if __name__ == "__main__":
    main()
