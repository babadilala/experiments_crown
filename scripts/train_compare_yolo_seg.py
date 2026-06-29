#!/usr/bin/env python3
"""Train an Ultralytics YOLO segmentation comparison baseline."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

import yaml

try:
    from ultralytics import YOLO
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit(
        "Ultralytics is required. Please use the crown-cuda environment: "
        "/home/yongjian/anaconda3/envs/crown-cuda/bin/python"
    ) from exc


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/compare_methods.yaml")
    parser.add_argument("--model", default="yolo11n-seg.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=-1, help="Ultralytics batch size. -1 enables auto batch.")
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting models/yolo_seg/best.pt.")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_list(path: Path) -> list[Path]:
    if not path.exists():
        raise FileNotFoundError(f"Missing image list: {path}")
    return [Path(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def link_or_copy_image(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        dst.symlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def prepare_yolo_seg_dataset(dataset_root: Path) -> Path:
    """Create an Ultralytics-friendly image tree without modifying original data."""
    source_root = dataset_root / "compare_yolo_seg"
    for split in ["train", "val", "test"]:
        list_path = source_root / f"{split}.txt"
        label_dir = source_root / "labels" / split
        image_dir = source_root / "images" / split
        image_paths = read_list(list_path)
        missing_labels = []
        for image_path in image_paths:
            if image_path.suffix.lower() not in IMAGE_EXTS:
                continue
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                missing_labels.append(str(label_path))
            link_or_copy_image(image_path, image_dir / image_path.name)
        if missing_labels:
            raise FileNotFoundError(
                f"{split} has {len(missing_labels)} images without YOLO-seg polygon labels. "
                f"First missing label: {missing_labels[0]}"
            )

    data_yaml = source_root / "dataset.yaml"
    data = {
        "path": str(source_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "eucalyptus"},
    }
    data_yaml.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return data_yaml


def normalize_model_name(model_name: str) -> str:
    # Some notes use "yolo8n"; Ultralytics names the official file "yolov8n".
    if model_name == "yolo8n-seg.pt":
        return "yolov8n-seg.pt"
    return model_name


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    dataset_root = Path(config["output"]["dataset_dir"])
    model_dir = Path(config["methods"]["yolo_seg"]["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    best_dst = model_dir / "best.pt"
    if best_dst.exists() and not args.overwrite:
        raise SystemExit(f"YOLO-seg best model already exists: {best_dst}\nUse --overwrite to retrain and replace it.")

    data_yaml = prepare_yolo_seg_dataset(dataset_root)
    model_name = normalize_model_name(args.model)
    print(f"[train_compare_yolo_seg] config={Path(args.config).resolve()}")
    print(f"[train_compare_yolo_seg] data_yaml={data_yaml}")
    print(f"[train_compare_yolo_seg] model={model_name}")
    print(f"[train_compare_yolo_seg] output_dir={model_dir}")

    try:
        model = YOLO(model_name)
    except Exception as exc:
        fallback = "yolov8n-seg.pt"
        print(f"[train_compare_yolo_seg] Failed to load {model_name}: {exc}")
        print(f"[train_compare_yolo_seg] Falling back to {fallback}")
        model = YOLO(fallback)

    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        project=str(model_dir),
        name="ultralytics_train",
        exist_ok=args.overwrite,
        seed=args.seed,
        task="segment",
    )
    save_dir = Path(getattr(results, "save_dir", model.trainer.save_dir))
    best_src = save_dir / "weights" / "best.pt"
    if not best_src.exists():
        raise FileNotFoundError(f"Ultralytics training finished but best.pt was not found: {best_src}")
    shutil.copy2(best_src, best_dst)
    print(f"[train_compare_yolo_seg] best_src={best_src}")
    print(f"[train_compare_yolo_seg] best_dst={best_dst}")


if __name__ == "__main__":
    main()
