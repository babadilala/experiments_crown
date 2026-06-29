#!/usr/bin/env python3
"""Prepare datasets for comparison methods.

Outputs:
- U-Net binary semantic masks.
- Mask R-CNN COCO instance segmentation annotations.
- YOLO-seg polygon labels.
- Dataset statistics table.

The script never modifies source images or annotations. Existing converted
outputs are skipped by default; use --overwrite to regenerate them.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageDraw


IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]
CATEGORY = {"id": 1, "name": "eucalyptus", "supercategory": "tree_crown"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/compare_methods.yaml", help="Path to compare_methods.yaml.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate outputs even if they already exist.")
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[prepare_compare_datasets] {message}", flush=True)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def find_images(image_dir: Path) -> list[Path]:
    if not image_dir.exists():
        return []
    return sorted(p for ext in IMAGE_EXTS for p in image_dir.glob(f"*{ext}"))


def image_id_from_path(path: Path) -> str:
    return path.stem


def find_image_by_id(image_dir: Path, image_id: str) -> Path | None:
    for ext in IMAGE_EXTS:
        candidate = image_dir / f"{image_id}{ext}"
        if candidate.exists():
            return candidate
    return None


def clean_label(label: str) -> str:
    low = str(label).strip().lower()
    if low.startswith("eucalyptus"):
        return "eucalyptus"
    return low or "eucalyptus"


def resolve_polygon_dir(config: dict[str, Any]) -> Path:
    # train_ann_path/val_ann_path may be empty because no split COCO/polygon
    # annotations were found. For conversion, use benchmark polygon GT and keep
    # split membership from image directories.
    for key in ("test_ann_path", "train_ann_path", "val_ann_path"):
        value = str(config.get(key, "") or "")
        if value:
            path = Path(value)
            if path.exists() and path.is_dir():
                return path
    raise FileNotFoundError("No polygon annotation directory found in config.")


def load_polygon_annotation(polygon_dir: Path, image_id: str) -> dict[str, Any] | None:
    path = polygon_dir / f"{image_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_points(points: list[Any], width: int, height: int) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        x = min(max(float(point[0]), 0.0), float(width - 1))
        y = min(max(float(point[1]), 0.0), float(height - 1))
        out.append((x, y))
    return out


def iter_instances(data: dict[str, Any], width: int, height: int) -> list[dict[str, Any]]:
    instances = []
    if "instances" in data:
        for item in data.get("instances", []):
            points = item.get("polygon") or item.get("points") or []
            points = normalize_points(points, width, height)
            if len(points) < 3:
                continue
            instances.append(
                {
                    "label": clean_label(item.get("label", item.get("normalized_label", "eucalyptus"))),
                    "points": points,
                    "is_truncated": bool(item.get("is_truncated", False)),
                    "is_uncertain": bool(item.get("is_uncertain", False)),
                }
            )
    elif "shapes" in data:
        for item in data.get("shapes", []):
            points = normalize_points(item.get("points", []), width, height)
            if len(points) < 3:
                continue
            label = item.get("label", "eucalyptus")
            low = str(label).lower()
            instances.append(
                {
                    "label": clean_label(label),
                    "points": points,
                    "is_truncated": "truncated" in low,
                    "is_uncertain": "uncertain" in low,
                }
            )
    return instances


def polygon_area(points: list[tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    area = 0.0
    for i, (x1, y1) in enumerate(points):
        x2, y2 = points[(i + 1) % len(points)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def polygon_bbox(points: list[tuple[float, float]]) -> list[float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    return [round(x1, 3), round(y1, 3), round(x2 - x1, 3), round(y2 - y1, 3)]


def flatten_points(points: list[tuple[float, float]]) -> list[float]:
    flat: list[float] = []
    for x, y in points:
        flat.extend([round(float(x), 3), round(float(y), 3)])
    return flat


def write_binary_mask(mask_path: Path, width: int, height: int, instances: list[dict[str, Any]], overwrite: bool) -> bool:
    if mask_path.exists() and not overwrite:
        return False
    ensure_dir(mask_path.parent)
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for inst in instances:
        draw.polygon([(int(round(x)), int(round(y))) for x, y in inst["points"]], fill=255)
    mask.save(mask_path)
    return True


def write_yolo_seg_label(label_path: Path, width: int, height: int, instances: list[dict[str, Any]], overwrite: bool) -> bool:
    if label_path.exists() and not overwrite:
        return False
    ensure_dir(label_path.parent)
    lines = []
    for inst in instances:
        coords = []
        for x, y in inst["points"]:
            coords.append(f"{x / width:.8f}")
            coords.append(f"{y / height:.8f}")
        if len(coords) >= 6:
            lines.append("0 " + " ".join(coords))
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return True


def write_split_list(path: Path, image_paths: list[Path], overwrite: bool) -> bool:
    if path.exists() and not overwrite:
        return False
    ensure_dir(path.parent)
    path.write_text("\n".join(str(p) for p in image_paths) + ("\n" if image_paths else ""), encoding="utf-8")
    return True


def build_coco(
    split: str,
    image_paths: list[Path],
    polygon_dir: Path,
    output_path: Path,
    overwrite: bool,
) -> tuple[bool, dict[str, int]]:
    if output_path.exists() and not overwrite:
        return False, {"images": 0, "annotations": 0, "missing_annotations": 0}
    ensure_dir(output_path.parent)
    coco = {
        "info": {
            "description": "Eucalyptus crown comparison dataset",
            "split": split,
            "source_polygon_dir": str(polygon_dir),
        },
        "licenses": [],
        "categories": [CATEGORY],
        "images": [],
        "annotations": [],
    }
    ann_id = 1
    missing = 0
    for image_idx, image_path in enumerate(image_paths, start=1):
        try:
            width, height = Image.open(image_path).size
        except Exception:
            log(f"WARNING cannot open image: {image_path}")
            continue
        image_id = image_id_from_path(image_path)
        coco["images"].append(
            {
                "id": image_idx,
                "file_name": image_path.name,
                "width": width,
                "height": height,
                "source_path": str(image_path),
            }
        )
        ann = load_polygon_annotation(polygon_dir, image_id)
        if ann is None:
            missing += 1
            continue
        for inst in iter_instances(ann, width, height):
            area = polygon_area(inst["points"])
            if area <= 0:
                continue
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": image_idx,
                    "category_id": 1,
                    "segmentation": [flatten_points(inst["points"])],
                    "area": round(area, 3),
                    "bbox": polygon_bbox(inst["points"]),
                    "iscrowd": 0,
                    "is_truncated": bool(inst.get("is_truncated", False)),
                    "is_uncertain": bool(inst.get("is_uncertain", False)),
                }
            )
            ann_id += 1
    output_path.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    return True, {"images": len(coco["images"]), "annotations": len(coco["annotations"]), "missing_annotations": missing}


def prepare_split(
    split: str,
    image_paths: list[Path],
    polygon_dir: Path,
    dataset_dir: Path,
    overwrite: bool,
) -> dict[str, Any]:
    log(f"Preparing split={split}, images={len(image_paths)}")
    stats = {
        "split": split,
        "image_count": len(image_paths),
        "annotated_images": 0,
        "missing_annotations": 0,
        "instance_count": 0,
        "unet_mask_files": 0,
        "yolo_seg_label_files": 0,
        "coco_images": 0,
        "coco_annotations": 0,
    }

    unet_mask_dir = dataset_dir / "compare_unet" / "masks" / split
    yolo_label_dir = dataset_dir / "compare_yolo_seg" / "labels" / split
    yolo_image_list = dataset_dir / "compare_yolo_seg" / f"{split}.txt"
    unet_image_list = dataset_dir / "compare_unet" / f"{split}.txt"

    for image_path in image_paths:
        try:
            width, height = Image.open(image_path).size
        except Exception:
            log(f"WARNING cannot open image: {image_path}")
            continue
        image_id = image_id_from_path(image_path)
        ann = load_polygon_annotation(polygon_dir, image_id)
        if ann is None:
            stats["missing_annotations"] += 1
            instances: list[dict[str, Any]] = []
        else:
            instances = iter_instances(ann, width, height)
            stats["annotated_images"] += 1
        stats["instance_count"] += len(instances)

        if write_binary_mask(unet_mask_dir / f"{image_id}.png", width, height, instances, overwrite):
            stats["unet_mask_files"] += 1
        elif (unet_mask_dir / f"{image_id}.png").exists():
            stats["unet_mask_files"] += 1

        if write_yolo_seg_label(yolo_label_dir / f"{image_id}.txt", width, height, instances, overwrite):
            stats["yolo_seg_label_files"] += 1
        elif (yolo_label_dir / f"{image_id}.txt").exists():
            stats["yolo_seg_label_files"] += 1

    write_split_list(yolo_image_list, image_paths, overwrite)
    write_split_list(unet_image_list, image_paths, overwrite)

    coco_path = dataset_dir / "compare_mask_rcnn" / "annotations" / f"instances_{split}.json"
    _, coco_stats = build_coco(split, image_paths, polygon_dir, coco_path, overwrite)
    if coco_path.exists() and not overwrite and coco_stats["images"] == 0:
        existing = json.loads(coco_path.read_text(encoding="utf-8"))
        coco_stats = {
            "images": len(existing.get("images", [])),
            "annotations": len(existing.get("annotations", [])),
            "missing_annotations": stats["missing_annotations"],
        }
    stats["coco_images"] = coco_stats["images"]
    stats["coco_annotations"] = coco_stats["annotations"]
    return stats


def write_stats(path: Path, rows: list[dict[str, Any]], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        log(f"Stats table exists, skip: {path}")
        return
    ensure_dir(path.parent)
    fields = [
        "split",
        "image_count",
        "annotated_images",
        "missing_annotations",
        "instance_count",
        "unet_mask_files",
        "yolo_seg_label_files",
        "coco_images",
        "coco_annotations",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    log(f"Wrote stats table: {path}")


def append_report_note(project_root: Path, message: str) -> None:
    report = project_root / "results/logs/path_check_report.txt"
    if not report.exists():
        return
    text = report.read_text(encoding="utf-8")
    if message in text:
        return
    with report.open("a", encoding="utf-8") as f:
        f.write("\n## 数据格式准备补充说明\n")
        f.write(f"- {message}\n")


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = load_yaml(config_path)
    project_root = Path(config["project_root"]).resolve()
    dataset_dir = Path(config["output"]["dataset_dir"]).resolve()
    result_dir = Path(config["output"]["result_dir"]).resolve()
    polygon_dir = resolve_polygon_dir(config).resolve()

    log(f"Config: {config_path}")
    log(f"Project root: {project_root}")
    log(f"Polygon annotation source: {polygon_dir}")
    log(f"Dataset output: {dataset_dir}")
    log(f"Overwrite: {args.overwrite}")

    split_image_dirs = {
        "train": Path(config["train_image_dir"]).resolve(),
        "val": Path(config["val_image_dir"]).resolve(),
        "test": Path(config["test_image_dir"]).resolve(),
    }
    split_images = {split: find_images(path) for split, path in split_image_dirs.items()}
    for split, images in split_images.items():
        log(f"Found {len(images)} images for {split}: {split_image_dirs[split]}")

    rows = []
    for split in ("train", "val", "test"):
        rows.append(prepare_split(split, split_images[split], polygon_dir, dataset_dir, args.overwrite))

    stats_path = result_dir / "tables" / "dataset_compare_stats.csv"
    write_stats(stats_path, rows, args.overwrite)

    if not config.get("train_ann_path") or not config.get("val_ann_path"):
        append_report_note(
            project_root,
            "prepare_compare_datasets.py 使用 benchmark_v1/gt_polygons 按同名 image_id 为 train/val/test 生成实例标注；原始标注未被修改。",
        )

    log("Done.")


if __name__ == "__main__":
    main()
