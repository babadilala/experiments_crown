#!/usr/bin/env python3
"""Build the SAM2-box comparison baseline from YOLO box prompts."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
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
    parser.add_argument("--sam2_cfg", default="", help="SAM2 config path, only needed when --force-infer is used.")
    parser.add_argument("--sam2_ckpt", default="", help="SAM2 checkpoint path, only needed when --force-infer is used.")
    parser.add_argument("--sam2-config", dest="sam2_cfg_alias", default="", help=argparse.SUPPRESS)
    parser.add_argument("--sam2-checkpoint", dest="sam2_ckpt_alias", default="", help=argparse.SUPPRESS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force-infer", action="store_true", help="Ignore existing SAM2 outputs and rerun SAM2 box inference.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting compare_sam2_box predictions.")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def source_root_from_config(config: dict[str, Any]) -> Path | None:
    source = str(config.get("sam2_box_source", "") or "").strip()
    if not source:
        return None
    path = Path(source)
    if path.name in {"masks", "polygons", "overlays", "raw_outputs"}:
        path = path.parent
    return path if path.exists() else None


def read_test_images(config: dict[str, Any], source_root: Path | None = None) -> list[Path]:
    if source_root is not None and (source_root / "prediction_index.csv").exists():
        rows = list(csv.DictReader((source_root / "prediction_index.csv").open(encoding="utf-8")))
        paths = [Path(row["image_path"]) for row in rows if row.get("image_path")]
        if paths:
            return paths
    dataset_dir = Path(config["output"]["dataset_dir"])
    list_path = dataset_dir / "compare_yolo_seg" / "test.txt"
    if list_path.exists():
        return [Path(line.strip()) for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    image_dir = Path(config["test_image_dir"])
    return sorted(p for ext in IMAGE_EXTS for p in image_dir.glob(f"*{ext}"))


def flatten_polygon(poly: list[Any]) -> list[float]:
    flat: list[float] = []
    for point in poly:
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            flat.extend([round(float(point[0]), 3), round(float(point[1]), 3)])
    return flat


def polygons_from_mask(mask: np.ndarray) -> list[list[float]]:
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


def bbox_from_record(record: dict[str, Any], fallback_mask: np.ndarray | None = None) -> list[float]:
    bbox = record.get("bbox", {})
    if isinstance(bbox, dict) and {"x1", "y1", "w", "h"} <= set(bbox.keys()):
        return [float(bbox["x1"]), float(bbox["y1"]), float(bbox["w"]), float(bbox["h"])]
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        return [float(v) for v in bbox[:4]]
    if fallback_mask is not None:
        return bbox_from_mask(fallback_mask)
    return [0.0, 0.0, 0.0, 0.0]


def load_instance_mask(path: Path, height: int, width: int) -> np.ndarray:
    if not path.exists():
        return np.zeros((height, width), dtype=np.uint16)
    return np.asarray(Image.open(path), dtype=np.uint16)


def write_binary_mask(instance_mask: np.ndarray, path: Path) -> None:
    binary = (instance_mask > 0).astype(np.uint8) * 255
    Image.fromarray(binary).save(path)


def copy_if_needed(src: Path, dst: Path, overwrite: bool) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not overwrite:
        return
    shutil.copy2(src, dst)


def convert_existing_outputs(config: dict[str, Any], source_root: Path, pred_dir: Path, overwrite: bool) -> Path:
    pred_json = pred_dir / "predictions.json"
    if pred_json.exists() and not overwrite:
        raise SystemExit(f"Prediction JSON exists and will not be overwritten: {pred_json}\nUse --overwrite to regenerate.")

    mask_dir = pred_dir / "instance_masks"
    binary_dir = pred_dir / "binary_masks"
    polygon_dir = pred_dir / "polygons"
    overlay_dir = pred_dir / "overlays"
    raw_dir = pred_dir / "raw_outputs"
    for directory in [pred_dir, mask_dir, binary_dir, polygon_dir, overlay_dir, raw_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    images = read_test_images(config, source_root)
    coco = {"images": [], "annotations": [], "categories": [CATEGORY]}
    ann_id = 1
    for image_idx, image_path in enumerate(images, start=1):
        with Image.open(image_path) as im:
            width, height = im.size
        stem = image_path.stem
        src_mask = source_root / "masks" / f"{stem}.png"
        src_polygon = source_root / "polygons" / f"{stem}.json"
        src_overlay = source_root / "overlays" / f"{stem}.png"
        src_raw = source_root / "raw_outputs" / f"{stem}.json"

        instance_mask = load_instance_mask(src_mask, height, width)
        copy_if_needed(src_mask, mask_dir / f"{stem}.png", overwrite)
        write_binary_mask(instance_mask, binary_dir / f"{stem}.png")
        copy_if_needed(src_polygon, polygon_dir / f"{stem}.json", overwrite)
        copy_if_needed(src_overlay, overlay_dir / f"{stem}.png", overwrite)
        copy_if_needed(src_raw, raw_dir / f"{stem}.json", overwrite)

        instances: list[dict[str, Any]] = []
        if src_polygon.exists():
            data = json.loads(src_polygon.read_text(encoding="utf-8"))
            instances = data.get("instances", []) if isinstance(data, dict) else []
        for inst in instances:
            instance_id = int(inst.get("instance_id", 0) or 0)
            inst_mask = (instance_mask == instance_id) if instance_id > 0 else None
            polygons = []
            for poly in inst.get("polygons", []):
                flat = flatten_polygon(poly)
                if len(flat) >= 6:
                    polygons.append(flat)
            if not polygons and inst_mask is not None:
                polygons = polygons_from_mask(inst_mask)
            if not polygons:
                continue
            area = int(inst_mask.sum()) if inst_mask is not None else int(sum(abs(cv2.contourArea(np.asarray(p).reshape(-1, 2).astype(np.float32))) for p in polygons))
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": image_idx,
                    "category_id": 1,
                    "segmentation": polygons,
                    "area": area,
                    "bbox": [round(v, 3) for v in bbox_from_record(inst, inst_mask if inst_mask is not None else None)],
                    "score": round(float(inst.get("score", 1.0) or 1.0), 6),
                    "instance_id": instance_id,
                }
            )
            ann_id += 1
        coco["images"].append({"id": image_idx, "file_name": image_path.name, "width": width, "height": height, "source_path": str(image_path)})
        print(f"[{image_idx}/{len(images)}] {stem}: instances={len(instances)}")

    pred_json.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    return pred_json


def run_sam2_inference(args: argparse.Namespace, config: dict[str, Any], raw_output_dir: Path) -> Path:
    sam2_cfg = args.sam2_cfg or args.sam2_cfg_alias
    sam2_ckpt = args.sam2_ckpt or args.sam2_ckpt_alias
    if not sam2_cfg or not sam2_ckpt:
        raise SystemExit("No reusable SAM2 box outputs found. Please provide --sam2_cfg and --sam2_ckpt, or remove --force-infer.")
    bbox_dir = Path(config.get("yolo_box_path", ""))
    if not bbox_dir.exists():
        raise FileNotFoundError(f"YOLO box path does not exist: {bbox_dir}")
    test_list = Path("01_data/benchmark_v1/test_image_list.txt")
    cmd = [
        sys.executable,
        "10_scripts/inference/run_sam2_with_boxes.py",
        "--experiment-id",
        "compare_sam2_box",
        "--image-dir",
        str(Path(config["test_image_dir"])),
        "--bbox-dir",
        str(bbox_dir),
        "--test-list",
        str(test_list),
        "--output-dir",
        str(raw_output_dir),
        "--sam2-config",
        sam2_cfg,
        "--sam2-checkpoint",
        sam2_ckpt,
        "--mode",
        "box",
        "--box-expand-ratio",
        "0.0",
        "--device",
        args.device,
    ]
    print("[infer_compare_sam2_box] running SAM2 box inference:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    return raw_output_dir


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    pred_dir = Path(config["methods"]["sam2_box"]["pred_dir"])
    source_root = source_root_from_config(config)
    if args.force_infer or source_root is None:
        source_root = run_sam2_inference(args, config, pred_dir / "_sam2_raw_box_outputs")
    else:
        print(f"[infer_compare_sam2_box] Reusing existing SAM2 box outputs: {source_root}")
    pred_json = convert_existing_outputs(config, source_root, pred_dir, args.overwrite)
    print(f"[infer_compare_sam2_box] predictions_json={pred_json}")


if __name__ == "__main__":
    main()
