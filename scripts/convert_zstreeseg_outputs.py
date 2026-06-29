#!/usr/bin/env python3
"""Convert common ZS-TreeSeg output formats to the shared COCO prediction JSON."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image


IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]
CATEGORY = {"id": 1, "name": "eucalyptus", "supercategory": "tree_crown"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/compare_methods.yaml")
    parser.add_argument("--input", default="predictions/compare_zstreeseg")
    parser.add_argument("--output", default="predictions/compare_zstreeseg/predictions.json")
    parser.add_argument("--min_area", type=int, default=20)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_test_images(config: dict[str, Any]) -> list[Path]:
    list_path = Path(config["output"]["dataset_dir"]) / "compare_yolo_seg" / "test.txt"
    if list_path.exists():
        return [Path(line.strip()) for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    image_dir = Path(config["test_image_dir"])
    return sorted(p for ext in IMAGE_EXTS for p in image_dir.glob(f"*{ext}"))


def init_coco(images: list[Path]) -> tuple[dict[str, Any], dict[str, int], dict[str, tuple[int, int]]]:
    coco = {"images": [], "annotations": [], "categories": [CATEGORY]}
    stem_to_id: dict[str, int] = {}
    sizes: dict[str, tuple[int, int]] = {}
    for idx, image_path in enumerate(images, start=1):
        with Image.open(image_path) as im:
            width, height = im.size
        stem = image_path.stem
        stem_to_id[stem] = idx
        sizes[stem] = (width, height)
        coco["images"].append({"id": idx, "file_name": image_path.name, "width": width, "height": height, "source_path": str(image_path)})
    return coco, stem_to_id, sizes


def mask_to_polygons(mask: np.ndarray) -> list[list[float]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[float]] = []
    for contour in contours:
        if len(contour) < 3:
            continue
        pts = contour.reshape(-1, 2).astype(float)
        flat: list[float] = []
        for x, y in pts:
            flat.extend([round(float(x), 3), round(float(y), 3)])
        if len(flat) >= 6:
            polygons.append(flat)
    return polygons


def bbox_from_mask(mask: np.ndarray) -> list[float]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return [0, 0, 0, 0]
    x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
    return [float(x1), float(y1), float(x2 - x1 + 1), float(y2 - y1 + 1)]


def normalize_stem(path: Path, known_stems: set[str]) -> str | None:
    stem = path.stem
    if stem in known_stems:
        return stem
    for suffix in ["_mask", "_masks", "_instance", "_instances", "_pred", "_prediction", "_seg"]:
        if stem.endswith(suffix) and stem[: -len(suffix)] in known_stems:
            return stem[: -len(suffix)]
    for known in known_stems:
        if stem.startswith(known):
            return known
    return None


def labels_from_array(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 3 and arr.shape[2] >= 3:
        flat = arr[:, :, :3].reshape(-1, 3)
        colors, inverse = np.unique(flat, axis=0, return_inverse=True)
        labels = inverse.reshape(arr.shape[:2]).astype(np.int32)
        bg_idx = None
        for idx, color in enumerate(colors):
            if np.all(color == 0) or np.all(color == 255):
                bg_idx = idx
                break
        if bg_idx is not None:
            labels[labels == bg_idx] = 0
            next_id = 1
            remapped = np.zeros_like(labels, dtype=np.int32)
            for value in sorted(v for v in np.unique(labels) if v != 0):
                remapped[labels == value] = next_id
                next_id += 1
            return remapped
        return labels.astype(np.int32)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.dtype == bool or set(np.unique(arr).tolist()).issubset({0, 1, 255}):
        binary = (arr > 0).astype(np.uint8)
        num, labels = cv2.connectedComponents(binary, connectivity=8)
        return labels.astype(np.int32) if num > 1 else np.zeros_like(binary, dtype=np.int32)
    return arr.astype(np.int32)


def add_mask_annotations(
    coco: dict[str, Any],
    image_id: int,
    labels: np.ndarray,
    ann_id: int,
    min_area: int,
    score: float = 1.0,
) -> int:
    for inst_id in [int(v) for v in np.unique(labels) if int(v) != 0]:
        mask = labels == inst_id
        area = int(mask.sum())
        if area < min_area:
            continue
        polygons = mask_to_polygons(mask)
        if not polygons:
            continue
        coco["annotations"].append(
            {
                "id": ann_id,
                "image_id": image_id,
                "category_id": 1,
                "segmentation": polygons,
                "area": area,
                "bbox": bbox_from_mask(mask),
                "score": float(score),
                "instance_id": inst_id,
            }
        )
        ann_id += 1
    return ann_id


def convert_polygon_json(data: Any, coco: dict[str, Any], stem_to_id: dict[str, int], ann_id: int) -> int:
    if isinstance(data, dict) and "images" in data and "annotations" in data:
        return ann_id
    records = data.get("instances", data.get("annotations", data if isinstance(data, list) else [])) if isinstance(data, dict) else data
    if not isinstance(records, list):
        return ann_id
    for record in records:
        if not isinstance(record, dict):
            continue
        stem = Path(str(record.get("image_id") or record.get("file_name") or record.get("image") or "")).stem
        if stem not in stem_to_id:
            continue
        polygons = record.get("segmentation") or record.get("polygons") or record.get("polygon")
        if polygons is None:
            continue
        if polygons and isinstance(polygons[0], (int, float)):
            polygons = [polygons]
        coco["annotations"].append(
            {
                "id": ann_id,
                "image_id": stem_to_id[stem],
                "category_id": 1,
                "segmentation": polygons,
                "area": float(record.get("area", 0.0)),
                "bbox": record.get("bbox", [0, 0, 0, 0]),
                "score": float(record.get("score", 1.0)),
            }
        )
        ann_id += 1
    return ann_id


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    input_dir = Path(args.input)
    output_path = Path(args.output)
    result_dir = Path(config["output"]["result_dir"])
    log_path = result_dir / "logs" / "zstreeseg_convert_log.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not args.overwrite:
        log_path.write_text(f"status=exists\npredictions_json={output_path}\nmessage=Existing output kept.\n", encoding="utf-8")
        print(f"[convert_zstreeseg_outputs] existing output kept: {output_path}")
        return

    images = read_test_images(config)
    coco, stem_to_id, _ = init_coco(images)
    known_stems = set(stem_to_id)
    logs = [f"input={input_dir}", f"output={output_path}", f"test_images={len(images)}"]

    if input_dir.is_file() and input_dir.suffix.lower() == ".json":
        data = json.loads(input_dir.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "images" in data and "annotations" in data:
            shutil.copy2(input_dir, output_path)
            logs.append("status=copied_coco_json")
            log_path.write_text("\n".join(logs) + "\n", encoding="utf-8")
            print("\n".join(logs))
            return
        ann_id = convert_polygon_json(data, coco, stem_to_id, 1)
        logs.append(f"converted_polygon_json_annotations={ann_id - 1}")
    elif input_dir.exists():
        ann_id = 1
        files = sorted(p for p in input_dir.rglob("*") if p.is_file() and p.name != output_path.name)
        for path in files:
            suffix = path.suffix.lower()
            stem = normalize_stem(path, known_stems)
            if stem is None:
                continue
            if suffix in {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"}:
                arr = np.asarray(Image.open(path))
                labels = labels_from_array(arr)
                ann_id = add_mask_annotations(coco, stem_to_id[stem], labels, ann_id, args.min_area)
                logs.append(f"mask={path} stem={stem} annotations_so_far={ann_id - 1}")
            elif suffix == ".npy":
                arr = np.load(path)
                labels = labels_from_array(arr)
                ann_id = add_mask_annotations(coco, stem_to_id[stem], labels, ann_id, args.min_area)
                logs.append(f"npy={path} stem={stem} annotations_so_far={ann_id - 1}")
            elif suffix == ".json":
                data = json.loads(path.read_text(encoding="utf-8"))
                before = ann_id
                ann_id = convert_polygon_json(data, coco, stem_to_id, ann_id)
                if ann_id != before:
                    logs.append(f"polygon_json={path} annotations_added={ann_id - before}")
        logs.append(f"status=converted")
        logs.append(f"annotations={len(coco['annotations'])}")
    else:
        logs.append("status=missing_input")
        logs.append("message=Input path does not exist; wrote empty prediction JSON.")

    output_path.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    logs.append(f"predictions_json={output_path}")
    log_path.write_text("\n".join(logs) + "\n", encoding="utf-8")
    print("\n".join(logs))


if __name__ == "__main__":
    main()
