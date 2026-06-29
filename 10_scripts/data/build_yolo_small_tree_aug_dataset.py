#!/usr/bin/env python3
"""Build a small-tree enhanced YOLO detection dataset.

The script does not touch the source dataset. It creates a new YOLO dataset in
which train images containing many small crowns are oversampled with label-safe
full-image transforms. Validation and test splits are copied unchanged to keep
evaluation comparable with earlier region-blocked experiments.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageEnhance


IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dataset", default="01_data/yolo_detection_v2_single_class")
    p.add_argument("--output-dataset", default="01_data/yolo_detection_v3_small_tree_aug")
    p.add_argument("--area-threshold", type=float, default=2860.0)
    p.add_argument("--high-small-ratio", type=float, default=0.45)
    p.add_argument("--medium-small-ratio", type=float, default=0.25)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--stats-out", default="05_metrics/E29_yolo_small_tree_data_enhancement/E29_dataset_aug_stats.csv")
    p.add_argument("--manifest-out", default="05_metrics/E29_yolo_small_tree_data_enhancement/E29_aug_manifest.csv")
    return p.parse_args()


def find_image(image_dir: Path, image_id: str) -> Path:
    for ext in IMAGE_EXTS:
        path = image_dir / f"{image_id}{ext}"
        if path.exists():
            return path
    raise FileNotFoundError(f"Image not found: {image_id} in {image_dir}")


def read_split_ids(source: Path, split: str) -> list[str]:
    split_file = source / f"{split}.txt"
    if split_file.exists():
        return [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    image_dir = source / "images" / split
    return sorted(path.stem for ext in IMAGE_EXTS for path in image_dir.glob(f"*{ext}"))


def read_labels(label_path: Path) -> list[list[float]]:
    rows: list[list[float]] = []
    if not label_path.exists():
        return rows
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        rows.append([float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])])
    return rows


def write_labels(label_path: Path, rows: Iterable[Iterable[float]]) -> None:
    lines = []
    for cls, cx, cy, w, h in rows:
        cx = min(max(float(cx), 0.0), 1.0)
        cy = min(max(float(cy), 0.0), 1.0)
        w = min(max(float(w), 0.0), 1.0)
        h = min(max(float(h), 0.0), 1.0)
        lines.append(f"{int(cls)} {cx:.8f} {cy:.8f} {w:.8f} {h:.8f}")
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def box_area_pixels(row: list[float], image_width: int, image_height: int) -> float:
    return float(row[3]) * image_width * float(row[4]) * image_height


def transform_labels(rows: list[list[float]], transform: str) -> list[list[float]]:
    out = [list(r) for r in rows]
    if transform == "hflip":
        for r in out:
            r[1] = 1.0 - r[1]
    elif transform == "vflip":
        for r in out:
            r[2] = 1.0 - r[2]
    # Brightness/contrast transforms do not change labels.
    return out


def transform_image(image: Image.Image, transform: str) -> Image.Image:
    if transform == "hflip":
        return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if transform == "vflip":
        return image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if transform == "brightness_up":
        img = ImageEnhance.Brightness(image).enhance(1.18)
        return ImageEnhance.Contrast(img).enhance(1.08)
    if transform == "brightness_down":
        img = ImageEnhance.Brightness(image).enhance(0.84)
        return ImageEnhance.Contrast(img).enhance(1.05)
    if transform == "mild_blur":
        arr = np.asarray(image)
        return Image.fromarray(cv2.GaussianBlur(arr, (3, 3), 0))
    raise ValueError(f"Unknown transform: {transform}")


def choose_transforms(small_ratio: float, high: float, medium: float) -> list[str]:
    if small_ratio >= high:
        return ["hflip", "vflip", "brightness_up", "brightness_down"]
    if small_ratio >= medium:
        return ["hflip", "brightness_up"]
    if small_ratio > 0:
        return ["hflip"]
    return []


def copy_split_unchanged(source: Path, output: Path, split: str) -> list[dict[str, object]]:
    rows = []
    ids = read_split_ids(source, split)
    for image_id in ids:
        src_img = find_image(source / "images" / split, image_id)
        src_lab = source / "labels" / split / f"{image_id}.txt"
        dst_img = output / "images" / split / src_img.name
        dst_lab = output / "labels" / split / f"{image_id}.txt"
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        dst_lab.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_img, dst_img)
        shutil.copy2(src_lab, dst_lab)
        rows.append({"split": split, "source_id": image_id, "output_id": image_id, "transform": "copy", "small_count": "", "total_count": "", "small_ratio": ""})
    return rows


def build_train(source: Path, output: Path, args: argparse.Namespace) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    manifest: list[dict[str, object]] = []
    stats: list[dict[str, object]] = []
    ids = read_split_ids(source, "train")
    for image_id in ids:
        src_img = find_image(source / "images" / "train", image_id)
        src_lab = source / "labels" / "train" / f"{image_id}.txt"
        image = Image.open(src_img).convert("RGB")
        width, height = image.size
        labels = read_labels(src_lab)
        areas = [box_area_pixels(row, width, height) for row in labels]
        small_count = sum(area <= args.area_threshold for area in areas)
        total = len(labels)
        small_ratio = small_count / total if total else 0.0
        transforms = ["copy"] + choose_transforms(small_ratio, args.high_small_ratio, args.medium_small_ratio)
        stats.append(
            {
                "split": "train",
                "image_id": image_id,
                "width": width,
                "height": height,
                "total_boxes": total,
                "small_boxes": small_count,
                "small_ratio": round(small_ratio, 6),
                "mean_box_area": round(float(np.mean(areas)) if areas else 0.0, 3),
                "augmented_versions": len(transforms),
                "transforms": "|".join(transforms),
            }
        )
        for transform in transforms:
            out_id = image_id if transform == "copy" else f"{image_id}__aug_{transform}"
            dst_img = output / "images" / "train" / f"{out_id}{src_img.suffix.lower()}"
            dst_lab = output / "labels" / "train" / f"{out_id}.txt"
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            dst_lab.parent.mkdir(parents=True, exist_ok=True)
            if transform == "copy":
                shutil.copy2(src_img, dst_img)
                shutil.copy2(src_lab, dst_lab)
            else:
                transform_image(image, transform).save(dst_img)
                write_labels(dst_lab, transform_labels(labels, transform))
            manifest.append(
                {
                    "split": "train",
                    "source_id": image_id,
                    "output_id": out_id,
                    "transform": transform,
                    "small_count": small_count,
                    "total_count": total,
                    "small_ratio": round(small_ratio, 6),
                }
            )
    return manifest, stats


def write_split_files(output: Path) -> None:
    for split in ["train", "val", "test"]:
        ids = sorted(path.stem for ext in IMAGE_EXTS for path in (output / "images" / split).glob(f"*{ext}"))
        (output / f"{split}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")


def write_dataset_yaml(output: Path) -> None:
    text = f"""path: {output.resolve()}
train: images/train
val: images/val
test: images/test
names:
  0: eucalyptus
"""
    (output / "dataset.yaml").write_text(text, encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({k for row in rows for k in row.keys()}) if rows else ["empty"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    source = Path(args.source_dataset)
    output = Path(args.output_dataset)
    if output.exists():
        if not args.overwrite:
            raise SystemExit(f"Output dataset already exists: {output}. Use --overwrite to rebuild.")
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    manifest, stats = build_train(source, output, args)
    manifest.extend(copy_split_unchanged(source, output, "val"))
    manifest.extend(copy_split_unchanged(source, output, "test"))
    write_split_files(output)
    write_dataset_yaml(output)
    write_csv(Path(args.manifest_out), manifest)
    write_csv(Path(args.stats_out), stats)

    summary = {
        "source_dataset": str(source),
        "output_dataset": str(output),
        "area_threshold": args.area_threshold,
        "source_train_images": len(read_split_ids(source, "train")),
        "aug_train_images": len(read_split_ids(output, "train")),
        "val_images": len(read_split_ids(output, "val")),
        "test_images": len(read_split_ids(output, "test")),
        "manifest": args.manifest_out,
        "stats": args.stats_out,
    }
    (output / "build_metadata.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "README.md").write_text(
        "# YOLO detection v3 small-tree augmentation\n\n"
        "This dataset is derived from yolo_detection_v2_single_class. Train images with many small boxes are oversampled with label-safe transforms. Validation and test splits are copied unchanged.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
