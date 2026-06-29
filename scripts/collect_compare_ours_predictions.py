#!/usr/bin/env python3
"""Collect the final Ours predictions into the comparison prediction folder."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image


CATEGORY = {"id": 1, "name": "eucalyptus", "supercategory": "tree_crown"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/compare_methods.yaml")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_source(config: dict[str, Any]) -> Path:
    source = Path(str(config.get("ours_source", "") or ""))
    if source.name in {"masks", "polygons", "overlays", "raw_outputs"}:
        source = source.parent
    if not source.exists():
        raise FileNotFoundError(f"Ours source path does not exist: {source}")
    return source


def read_images(config: dict[str, Any], source: Path) -> list[Path]:
    index_path = source / "prediction_index.csv"
    if index_path.exists():
        rows = list(csv.DictReader(index_path.open(encoding="utf-8")))
        paths = [Path(row["image_path"]) for row in rows if row.get("image_path")]
        if paths:
            return paths
    list_path = Path(config["output"]["dataset_dir"]) / "compare_yolo_seg" / "test.txt"
    return [Path(line.strip()) for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def flatten_polygon(poly: list[Any]) -> list[float]:
    flat: list[float] = []
    for point in poly:
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            flat.extend([round(float(point[0]), 3), round(float(point[1]), 3)])
    return flat


def mask_to_polygons(mask: np.ndarray) -> list[list[float]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[float]] = []
    for contour in contours:
        if len(contour) < 3:
            continue
        flat: list[float] = []
        for x, y in contour.reshape(-1, 2).astype(float):
            flat.extend([round(float(x), 3), round(float(y), 3)])
        if len(flat) >= 6:
            polygons.append(flat)
    return polygons


def bbox_from_mask(mask: np.ndarray) -> list[float]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    return [float(x1), float(y1), float(x2 - x1 + 1), float(y2 - y1 + 1)]


def bbox_from_record(record: dict[str, Any], mask: np.ndarray | None) -> list[float]:
    bbox = record.get("bbox", {})
    if isinstance(bbox, dict) and {"x1", "y1", "w", "h"} <= set(bbox.keys()):
        return [float(bbox["x1"]), float(bbox["y1"]), float(bbox["w"]), float(bbox["h"])]
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        return [float(v) for v in bbox[:4]]
    return bbox_from_mask(mask) if mask is not None else [0.0, 0.0, 0.0, 0.0]


def copy_if_needed(src: Path, dst: Path, overwrite: bool) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not overwrite:
        return
    shutil.copy2(src, dst)


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    source = resolve_source(config)
    pred_dir = Path(config["methods"]["ours"]["pred_dir"])
    pred_json = pred_dir / "predictions.json"
    if pred_json.exists() and not args.overwrite:
        raise SystemExit(f"Prediction JSON exists and will not be overwritten: {pred_json}\nUse --overwrite to regenerate.")

    mask_dir = pred_dir / "instance_masks"
    binary_dir = pred_dir / "binary_masks"
    polygon_dir = pred_dir / "polygons"
    overlay_dir = pred_dir / "overlays"
    raw_dir = pred_dir / "raw_outputs"
    for directory in [pred_dir, mask_dir, binary_dir, polygon_dir, overlay_dir, raw_dir, Path(config["output"]["result_dir"]) / "logs"]:
        directory.mkdir(parents=True, exist_ok=True)

    images = read_images(config, source)
    coco = {"images": [], "annotations": [], "categories": [CATEGORY]}
    ann_id = 1
    for image_idx, image_path in enumerate(images, start=1):
        with Image.open(image_path) as im:
            width, height = im.size
        stem = image_path.stem
        src_mask = source / "masks" / f"{stem}.png"
        src_polygon = source / "polygons" / f"{stem}.json"
        src_overlay = source / "overlays" / f"{stem}.png"
        src_raw = source / "raw_outputs" / f"{stem}.json"
        instance_mask = np.asarray(Image.open(src_mask), dtype=np.uint16) if src_mask.exists() else np.zeros((height, width), dtype=np.uint16)
        copy_if_needed(src_mask, mask_dir / f"{stem}.png", args.overwrite)
        Image.fromarray((instance_mask > 0).astype(np.uint8) * 255).save(binary_dir / f"{stem}.png")
        copy_if_needed(src_polygon, polygon_dir / f"{stem}.json", args.overwrite)
        copy_if_needed(src_overlay, overlay_dir / f"{stem}.png", args.overwrite)
        copy_if_needed(src_raw, raw_dir / f"{stem}.json", args.overwrite)

        data = json.loads(src_polygon.read_text(encoding="utf-8")) if src_polygon.exists() else {"instances": []}
        instances = data.get("instances", []) if isinstance(data, dict) else []
        for inst in instances:
            instance_id = int(inst.get("instance_id", 0) or 0)
            inst_mask = (instance_mask == instance_id) if instance_id > 0 else None
            polygons = [flat for poly in inst.get("polygons", []) if len(flat := flatten_polygon(poly)) >= 6]
            if not polygons and inst_mask is not None:
                polygons = mask_to_polygons(inst_mask)
            if not polygons:
                continue
            area = int(inst_mask.sum()) if inst_mask is not None else 0
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": image_idx,
                    "category_id": 1,
                    "segmentation": polygons,
                    "area": area,
                    "bbox": [round(v, 3) for v in bbox_from_record(inst, inst_mask if inst_mask is not None else None)],
                    "score": round(float(inst.get("yolo_conf", inst.get("score", 1.0)) or 1.0), 6),
                    "instance_id": instance_id,
                }
            )
            ann_id += 1
        coco["images"].append({"id": image_idx, "file_name": image_path.name, "width": width, "height": height, "source_path": str(image_path)})
        print(f"[{image_idx}/{len(images)}] {stem}: instances={len(instances)}")

    pred_json.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    source_log = Path(config["output"]["result_dir"]) / "logs" / "ours_source.txt"
    source_log.write_text(f"ours_source={source.resolve()}\npredictions_json={pred_json.resolve()}\n", encoding="utf-8")
    print(f"[collect_compare_ours_predictions] source={source}")
    print(f"[collect_compare_ours_predictions] predictions_json={pred_json}")
    print(f"[collect_compare_ours_predictions] source_log={source_log}")


if __name__ == "__main__":
    main()
