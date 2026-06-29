#!/usr/bin/env python3
"""Create side-by-side qualitative comparison case figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image


METHODS = [
    ("unet", "U-Net"),
    ("deeplabv3plus", "DeepLabV3+"),
    ("mask_rcnn", "Mask R-CNN"),
    ("yolo_seg", "YOLO-seg"),
    ("sam2_box", "SAM2 box"),
    ("zstreeseg", "ZS-TreeSeg"),
    ("ours", "Ours"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/compare_methods.yaml")
    parser.add_argument("--metrics", default="results/tables/compare_per_image.csv")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def fill_polygon(mask: np.ndarray, polygon: list[Any], value: int) -> None:
    pts = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 3:
        return
    h, w = mask.shape
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    cv2.fillPoly(mask, [pts.astype(np.int32)], value)


def gt_instance_mask(gt_path: Path, height: int, width: int) -> np.ndarray:
    data = json.loads(gt_path.read_text(encoding="utf-8"))
    mask = np.zeros((height, width), dtype=np.uint16)
    idx = 1
    for item in data.get("instances", []):
        before = mask.copy()
        fill_polygon(mask, item.get("polygon", []), idx)
        if np.any(mask != before):
            idx += 1
    return mask


def load_method_mask(config: dict[str, Any], method_key: str, stem: str, shape: tuple[int, int]) -> tuple[np.ndarray, bool]:
    if method_key not in config.get("methods", {}):
        return np.zeros(shape, dtype=np.uint16), False
    pred_dir = Path(config["methods"][method_key]["pred_dir"])
    path = pred_dir / "instance_masks" / f"{stem}.png"
    if not path.exists() and method_key in {"sam2_box", "ours"}:
        # These two were converted from old experiment folders where the folder was named masks.
        path = pred_dir / "masks" / f"{stem}.png"
    if not path.exists():
        return np.zeros(shape, dtype=np.uint16), False
    return np.asarray(Image.open(path), dtype=np.uint16), True


def overlay_instances(image: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    out = image.copy().astype(np.float32)
    rng = np.random.default_rng(2026)
    ids = [v for v in np.unique(mask) if v != 0]
    colors = {idx: rng.integers(30, 240, size=3).astype(np.float32) for idx in ids}
    for idx in ids:
        region = mask == idx
        out[region] = (1 - alpha) * out[region] + alpha * colors[idx]
    return np.clip(out, 0, 255).astype(np.uint8)


def choose_cases(metrics: pd.DataFrame) -> list[tuple[str, str]]:
    ours = metrics[metrics["method"] == "Ours"].copy()
    base = ours.drop_duplicates("image_id").set_index("image_id")
    all_methods = metrics.pivot_table(index="image_id", columns="method", values="F1", aggfunc="first")
    second_best = all_methods.drop(columns=["Ours"], errors="ignore").max(axis=1)
    gap = all_methods.get("Ours", pd.Series(dtype=float)) - second_best

    choices: list[tuple[str, str]] = []
    if not base.empty:
        median_gt = base["gt_count"].median()
        normal = (base["gt_count"] - median_gt).abs().sort_values().index[0]
        choices.append(("normal_sample", normal))
        choices.append(("dense_adhesion_sample", base["gt_count"].idxmax()))
        choices.append(("many_small_trees_sample", base.sort_values(["avg_gt_area", "gt_count"], ascending=[True, False]).index[0]))
        choices.append(("boundary_truncation_sample", base.sort_values(["boundary_gt_count", "gt_count"], ascending=[False, False]).index[0]))
        if not gap.dropna().empty:
            choices.append(("ours_clearly_better_sample", gap.idxmax()))
            choices.append(("ours_failure_sample", all_methods.get("Ours", pd.Series(dtype=float)).idxmin()))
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
    for method_key, title in METHODS:
        mask, exists = load_method_mask(config, method_key, image_id, (height, width))
        panels.append((title, overlay_instances(image, mask), exists))

    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.2))
    for ax, (title, panel, exists) in zip(axes, panels):
        ax.imshow(panel)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        if not exists:
            ax.text(
                0.5,
                0.5,
                "Missing",
                color="white",
                fontsize=12,
                ha="center",
                va="center",
                transform=ax.transAxes,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "black", "alpha": 0.65, "edgecolor": "none"},
            )
    fig.suptitle(case_name.replace("_", " ").title(), fontsize=13)
    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    png = output_dir / f"{case_name}_{image_id}.png"
    pdf = output_dir / f"{case_name}_{image_id}.pdf"
    fig.savefig(png, dpi=300)
    fig.savefig(pdf, dpi=300)
    plt.close(fig)
    print(f"[make_compare_case_figures] {case_name}: {image_id}")


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    metrics = pd.read_csv(args.metrics)
    image_map = metrics.drop_duplicates("image_id").set_index("image_id")["image_path"].to_dict()
    output_dir = Path(config["output"]["result_dir"]) / "previews" / "compare_cases"
    for case_name, image_id in choose_cases(metrics):
        image_path = Path(image_map[image_id])
        save_case(config, case_name, image_id, image_path, output_dir)
    print(f"[make_compare_case_figures] output_dir={output_dir}")


if __name__ == "__main__":
    main()
