#!/usr/bin/env python3
"""Create qualitative case figures for Exp6 ablation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image

from exp_eval_utils import gt_instance_mask, method_instance_mask, overlay_instances


ORDER = [
    ("baseline", "A0 Baseline"),
    ("box_expand", "A1 Box expand"),
    ("split", "A2 Split"),
    ("full", "A3 Full"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/exp6_ablation.yaml")
    parser.add_argument("--metrics", default="results/tables/ablation_results_per_image.csv")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def choose_cases(metrics: pd.DataFrame) -> list[tuple[str, str]]:
    if metrics.empty:
        return []
    pivot = metrics.pivot_table(index="image_id", columns="method", values="F1", aggfunc="first")
    base_col = "A0_baseline_raw_box"
    full_col = "A3_full"
    choices: list[tuple[str, str]] = []
    base_rows = metrics[metrics["method"] == full_col].drop_duplicates("image_id").set_index("image_id")
    if not base_rows.empty:
        choices.append(("normal_sample", (base_rows["gt_count"] - base_rows["gt_count"].median()).abs().sort_values().index[0]))
        choices.append(("dense_sample", base_rows["gt_count"].idxmax()))
        choices.append(("boundary_sample", base_rows.sort_values(["boundary_gt_count", "gt_count"], ascending=[False, False]).index[0]))
    if base_col in pivot.columns and full_col in pivot.columns:
        gap = pivot[full_col] - pivot[base_col]
        if not gap.dropna().empty:
            choices.append(("full_improved_sample", gap.idxmax()))
            choices.append(("full_degraded_sample", gap.idxmin()))
    seen: set[tuple[str, str]] = set()
    deduped = []
    for item in choices:
        if item not in seen:
            deduped.append(item)
            seen.add(item)
    return deduped


def save_case(config: dict[str, Any], case_name: str, image_id: str, image_path: Path, output_dir: Path) -> None:
    image = np.asarray(Image.open(image_path).convert("RGB"))
    height, width = image.shape[:2]
    gt_mask = gt_instance_mask(Path(config["test_ann_path"]) / f"{image_id}.json", height, width)
    panels: list[tuple[str, np.ndarray, bool]] = [("Original", image, True), ("GT", overlay_instances(image, gt_mask), True)]
    for key, title in ORDER:
        pred_dir = Path(config.get("methods", {}).get(key, {}).get("pred_dir", ""))
        exists = bool(str(pred_dir)) and pred_dir.exists()
        mask = method_instance_mask(pred_dir, image_id, height, width) if exists else np.zeros((height, width), dtype=np.uint16)
        panels.append((title, overlay_instances(image, mask), exists))

    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.2))
    for ax, (title, panel, exists) in zip(axes, panels):
        ax.imshow(panel)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        if not exists:
            ax.text(0.5, 0.5, "Missing", color="white", fontsize=12, ha="center", va="center", transform=ax.transAxes, bbox={"facecolor": "black", "alpha": 0.65, "edgecolor": "none"})
    fig.suptitle(case_name.replace("_", " ").title(), fontsize=13)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_dir / f"{case_name}_{image_id}.png", dpi=300)
    fig.savefig(output_dir / f"{case_name}_{image_id}.pdf", dpi=300)
    plt.close(fig)
    print(f"[make_exp6_case_figures] {case_name}: {image_id}")


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    metrics = pd.read_csv(args.metrics)
    image_map = metrics.drop_duplicates("image_id").set_index("image_id")["image_path"].to_dict()
    output_dir = Path(config["output"]["preview_dir"]) / "ablation_cases"
    for case_name, image_id in choose_cases(metrics):
        if image_id in image_map:
            save_case(config, case_name, image_id, Path(image_map[image_id]), output_dir)
    print(f"[make_exp6_case_figures] output_dir={output_dir}")


if __name__ == "__main__":
    main()
