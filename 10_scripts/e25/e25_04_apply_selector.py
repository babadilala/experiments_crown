#!/usr/bin/env python3
"""Apply the selected IoU regressor and build E25_A plus oracle E25_D masks."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored-table", default="05_metrics/E25_iou_aware_candidate_selection/selector/candidate_table_scored.csv")
    parser.add_argument("--candidate-dir", default="04_predictions/E25_iou_aware_candidate_selection/candidate_cache")
    parser.add_argument("--image-dir", default="01_data/benchmark_v1/images")
    parser.add_argument("--output-root", default="04_predictions/E25_iou_aware_candidate_selection")
    parser.add_argument("--split", default="test")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def find_image(image_dir: Path, image_id: str) -> Path:
    for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]:
        p = image_dir / f"{image_id}{ext}"
        if p.exists(): return p
    raise FileNotFoundError(image_id)


def polygons(mask: np.ndarray) -> list[list[list[int]]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1, 2).astype(int).tolist() for c in contours if len(c) >= 3]


def save_overlay(image_path: Path, mask: np.ndarray, path: Path) -> None:
    base = Image.open(image_path).convert("RGB").convert("RGBA")
    rng = np.random.default_rng(2026)
    for idx in [int(v) for v in np.unique(mask) if int(v) != 0]:
        arr = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
        arr[mask == idx] = tuple(int(v) for v in rng.integers(30, 230, 3)) + (90,)
        base = Image.alpha_composite(base, Image.fromarray(arr))
    ImageDraw.Draw(base).text((6, 6), f"instances={int(mask.max())}", fill=(255, 255, 255, 255))
    base.convert("RGB").save(path)


def build_version(df: pd.DataFrame, args: argparse.Namespace, version: str, oracle: bool) -> None:
    out = Path(args.output_root) / version
    for sub in ["masks", "polygons", "overlays", "raw_outputs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)
    if (out / "prediction_index.csv").exists() and not args.force:
        print(f"cached: {out}")
        return
    index_rows = []
    for image_index, (image_id, image_df) in enumerate(df.groupby("image_id"), start=1):
        cache = np.load(Path(args.candidate_dir) / f"{image_id}.npz")["masks"].astype(bool)
        chosen = []
        for _, group in image_df.groupby("bbox_id"):
            row = group.loc[group["label_iou"].idxmax()] if oracle else group.loc[group["pred_iou_selected_model"].idxmax()]
            chosen.append(row)
        meta = json.loads((Path(args.candidate_dir) / f"{image_id}.json").read_text(encoding="utf-8"))
        instance_mask = np.zeros((int(meta["height"]), int(meta["width"])), dtype=np.uint16)
        instances, selection = [], []
        for new_id, row in enumerate(chosen, start=1):
            cmeta = next(c for c in meta["candidates"] if int(c["bbox_id"]) == int(row["bbox_id"]) and int(c["candidate_id"]) == int(row["candidate_id"]))
            mask = cache[int(cmeta["cache_index"])]
            instance_mask[mask] = new_id
            ys, xs = np.where(mask)
            if len(xs):
                instances.append({
                    "instance_id": new_id, "source_bbox_id": int(row["bbox_id"]),
                    "candidate_type": row["candidate_type"], "predicted_iou": float(row["pred_iou_selected_model"]),
                    "bbox": {"x1": int(xs.min()), "y1": int(ys.min()), "x2": int(xs.max()), "y2": int(ys.max()), "w": int(xs.max()-xs.min()+1), "h": int(ys.max()-ys.min()+1)},
                    "polygons": polygons(mask),
                })
            selection.append({
                "bbox_id": int(row["bbox_id"]), "candidate_id": int(row["candidate_id"]),
                "candidate_type": row["candidate_type"], "predicted_iou": float(row["pred_iou_selected_model"]),
                "true_iou_analysis_only": float(row["label_iou"]), "oracle": oracle,
            })
        image_path = find_image(Path(args.image_dir), image_id)
        mask_path, poly_path = out/"masks"/f"{image_id}.png", out/"polygons"/f"{image_id}.json"
        overlay_path, raw_path = out/"overlays"/f"{image_id}.png", out/"raw_outputs"/f"{image_id}.json"
        Image.fromarray(instance_mask).save(mask_path)
        poly_path.write_text(json.dumps({"image_id": image_id, "instances": instances}, ensure_ascii=False, indent=2), encoding="utf-8")
        raw_path.write_text(json.dumps({"image_id": image_id, "oracle_analysis_only": oracle, "selection": selection}, ensure_ascii=False, indent=2), encoding="utf-8")
        save_overlay(image_path, instance_mask, overlay_path)
        index_rows.append({"image_id": image_id, "image_path": str(image_path), "pred_mask_path": str(mask_path), "pred_polygon_path": str(poly_path), "overlay_path": str(overlay_path), "raw_output_path": str(raw_path), "num_instances": len(chosen), "elapsed_sec_total": ""})
        print(f"[{image_index}/{df['image_id'].nunique()}] {version} {image_id}: {len(chosen)}", flush=True)
    with (out / "prediction_index.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["image_id", "image_path", "pred_mask_path", "pred_polygon_path", "overlay_path", "raw_output_path", "num_instances", "elapsed_sec_total"]
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(index_rows)


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.scored_table)
    df = df[df["split"] == args.split]
    build_version(df, args, "E25_A_candidate_selection_only", oracle=False)
    build_version(df, args, "E25_D_oracle_upper_bound", oracle=True)


if __name__ == "__main__":
    main()
