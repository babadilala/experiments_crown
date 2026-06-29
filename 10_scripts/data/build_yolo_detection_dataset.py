#!/usr/bin/env python3
"""Build a YOLO detection dataset from benchmark_v1 labels."""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path


IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", default="01_data/benchmark_v1")
    parser.add_argument("--label-dir", default="01_data/benchmark_v1/yolo_det_labels_truncated_cls")
    parser.add_argument("--output-dir", default="01_data/yolo_detection_v1")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy-mode", choices=["copy", "symlink"], default="copy")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def image_stem(path: Path) -> str:
    return path.stem


def find_image(image_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTS:
        candidate = image_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def read_split(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_splits(benchmark_dir: Path, stems: list[str], train_ratio: float, val_ratio: float, seed: int) -> dict[str, list[str]]:
    train = read_split(benchmark_dir / "split_train.txt")
    val = read_split(benchmark_dir / "split_val.txt")
    test = read_split(benchmark_dir / "split_test.txt") or read_split(benchmark_dir / "test_image_list.txt")
    if train and val and test:
        return {"train": train, "val": val, "test": test}

    shuffled = stems[:]
    random.Random(seed).shuffle(shuffled)
    n_total = len(shuffled)
    n_train = int(round(n_total * train_ratio))
    n_val = int(round(n_total * val_ratio))
    train = sorted(shuffled[:n_train])
    val = sorted(shuffled[n_train : n_train + n_val])
    test = sorted(shuffled[n_train + n_val :])
    return {"train": train, "val": val, "test": test}


def ensure_clean_dir(path: Path, overwrite: bool) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for child in path.iterdir():
            if child.is_file() or child.is_symlink():
                child.unlink()


def place_file(src: Path, dst: Path, mode: str, overwrite: bool) -> None:
    if dst.exists() or dst.is_symlink():
        if not overwrite:
            return
        dst.unlink()
    if mode == "symlink":
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def main() -> None:
    args = parse_args()
    benchmark_dir = Path(args.benchmark_dir)
    image_dir = benchmark_dir / "images"
    label_dir = Path(args.label_dir)
    output_dir = Path(args.output_dir)

    image_paths = sorted(path for ext in IMAGE_EXTS for path in image_dir.glob(f"*{ext}"))
    stems = sorted(image_stem(path) for path in image_paths)
    splits = make_splits(benchmark_dir, stems, args.train_ratio, args.val_ratio, args.seed)

    rows: list[dict[str, str | int]] = []
    missing: list[str] = []
    for split, split_stems in splits.items():
        split_image_dir = output_dir / "images" / split
        split_label_dir = output_dir / "labels" / split
        ensure_clean_dir(split_image_dir, args.overwrite)
        ensure_clean_dir(split_label_dir, args.overwrite)
        for stem in split_stems:
            img = find_image(image_dir, stem)
            label = label_dir / f"{stem}.txt"
            if img is None or not label.exists():
                missing.append(stem)
                rows.append({"split": split, "image_id": stem, "image_path": "", "label_path": "", "status": "missing"})
                continue
            dst_img = split_image_dir / img.name
            dst_label = split_label_dir / label.name
            place_file(img, dst_img, args.copy_mode, args.overwrite)
            place_file(label, dst_label, args.copy_mode, args.overwrite)
            rows.append({"split": split, "image_id": stem, "image_path": str(dst_img), "label_path": str(dst_label), "status": "ok"})

    yaml_path = output_dir / "dataset.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {output_dir.resolve()}",
                "train: images/train",
                "val: images/val",
                "test: images/test",
                "names:",
                "  0: eucalyptus",
                "  1: eucalyptus_truncated",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    for split, split_stems in splits.items():
        (output_dir / f"{split}.txt").write_text("\n".join(split_stems) + "\n", encoding="utf-8")

    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "image_id", "image_path", "label_path", "status"])
        writer.writeheader()
        writer.writerows(rows)

    report_path = output_dir / "README.md"
    report_path.write_text(
        "\n".join(
            [
                "# YOLO Detection Dataset v1",
                "",
                "Built from `benchmark_v1/images` and `benchmark_v1/yolo_det_labels_truncated_cls`.",
                "",
                "Classes:",
                "",
                "- `0`: eucalyptus",
                "- `1`: eucalyptus_truncated",
                "",
                f"Train images: {len(splits['train'])}",
                f"Val images: {len(splits['val'])}",
                f"Test images: {len(splits['test'])}",
                f"Missing image/label pairs: {len(missing)}",
                "",
                "If benchmark split files are empty, the split is deterministic with seed 42.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"dataset_yaml: {yaml_path}")
    print(f"train: {len(splits['train'])}")
    print(f"val: {len(splits['val'])}")
    print(f"test: {len(splits['test'])}")
    print(f"missing: {len(missing)}")


if __name__ == "__main__":
    main()
