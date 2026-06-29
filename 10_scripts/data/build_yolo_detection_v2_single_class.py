#!/usr/bin/env python3
"""Build a single-class, region-blocked YOLO detection dataset.

This script is intentionally conservative:
- it never modifies benchmark_v1 or yolo_detection_v1;
- it converts all YOLO classes to class 0 (`eucalyptus`);
- it uses row-band splits inside each source image group to reduce spatial
  leakage between train and test;
- it writes a manifest and metadata so the split can be audited.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path


IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]
GRID_RE = re.compile(r"^(?P<source>.+)_r(?P<row>\d+)_c(?P<col>\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", default="01_data/benchmark_v1")
    parser.add_argument("--source-label-dir", default="01_data/benchmark_v1/yolo_det_labels_truncated_cls")
    parser.add_argument("--output-dir", default="01_data/yolo_detection_v2_single_class")
    parser.add_argument("--copy-mode", choices=["copy", "symlink"], default="symlink")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def parse_grid(stem: str) -> tuple[str, int, int]:
    m = GRID_RE.match(stem)
    if not m:
        return stem, -1, -1
    return m.group("source"), int(m.group("row")), int(m.group("col"))


def find_image(image_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTS:
        p = image_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def place_file(src: Path, dst: Path, mode: str, overwrite: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if not overwrite:
            return
        dst.unlink()
    if mode == "symlink":
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def convert_label_to_single_class(src: Path, dst: Path, overwrite: bool) -> tuple[int, Counter]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not overwrite:
        old_lines = [line for line in dst.read_text(encoding="utf-8").splitlines() if line.strip()]
        return len(old_lines), Counter()

    converted = []
    original_classes: Counter = Counter()
    if src.exists():
        for line in src.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            original_classes[parts[0]] += 1
            converted.append(" ".join(["0", *parts[1:]]))
    dst.write_text("\n".join(converted) + ("\n" if converted else ""), encoding="utf-8")
    return len(converted), original_classes


def split_by_source_row_band(stems: list[str]) -> dict[str, str]:
    """Assign split using row bands per source.

    For each source:
    - lower ~65% rows -> train
    - next row(s) -> val buffer
    - upper rows -> test

    This keeps train and test separated by at least the val band whenever the
    source has enough rows.
    """
    by_source: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    for stem in stems:
        source, row, col = parse_grid(stem)
        by_source[source].append((stem, row, col))

    split_map: dict[str, str] = {}
    for source, items in by_source.items():
        rows = sorted({row for _, row, _ in items if row >= 0})
        if len(rows) < 3:
            sorted_items = sorted(items)
            n = len(sorted_items)
            for idx, (stem, _, _) in enumerate(sorted_items):
                split_map[stem] = "train" if idx < int(n * 0.7) else ("val" if idx < int(n * 0.85) else "test")
            continue

        train_end_idx = max(0, int(len(rows) * 0.65) - 1)
        val_idx = min(len(rows) - 2, train_end_idx + 1)
        train_rows = set(rows[: val_idx])
        val_rows = {rows[val_idx]}
        test_rows = set(rows[val_idx + 1 :])

        for stem, row, _ in items:
            if row in train_rows:
                split_map[stem] = "train"
            elif row in val_rows:
                split_map[stem] = "val"
            elif row in test_rows:
                split_map[stem] = "test"
            else:
                split_map[stem] = "train"
    return split_map


def main() -> None:
    args = parse_args()
    benchmark_dir = Path(args.benchmark_dir)
    image_dir = benchmark_dir / "images"
    source_label_dir = Path(args.source_label_dir)
    output_dir = Path(args.output_dir)

    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"Output exists and is not empty: {output_dir}. Use --overwrite to rebuild.")

    image_paths = sorted(p for ext in IMAGE_EXTS for p in image_dir.glob(f"*{ext}"))
    stems = [p.stem for p in image_paths]
    split_map = split_by_source_row_band(stems)

    rows = []
    split_counts = Counter()
    box_counts = Counter()
    original_class_counts = Counter()
    missing_labels = []

    for stem in stems:
        split = split_map[stem]
        image_path = find_image(image_dir, stem)
        label_path = source_label_dir / f"{stem}.txt"
        if image_path is None or not label_path.exists():
            missing_labels.append(stem)
            continue

        source, row, col = parse_grid(stem)
        dst_image = output_dir / "images" / split / image_path.name
        dst_label = output_dir / "labels" / split / f"{stem}.txt"
        place_file(image_path, dst_image, args.copy_mode, args.overwrite)
        box_count, cls_counts = convert_label_to_single_class(label_path, dst_label, args.overwrite)

        split_counts[split] += 1
        box_counts[split] += box_count
        original_class_counts.update(cls_counts)
        rows.append(
            {
                "split": split,
                "image_id": stem,
                "source": source,
                "row": row,
                "col": col,
                "image_path": str(dst_image),
                "label_path": str(dst_label),
                "box_count": box_count,
                "status": "ok",
            }
        )

    (output_dir / "dataset.yaml").write_text(
        "\n".join(
            [
                f"path: {output_dir.resolve()}",
                "train: images/train",
                "val: images/val",
                "test: images/test",
                "names:",
                "  0: eucalyptus",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    for split in ("train", "val", "test"):
        split_stems = [r["image_id"] for r in rows if r["split"] == split]
        (output_dir / f"{split}.txt").write_text("\n".join(split_stems) + "\n", encoding="utf-8")

    with (output_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["split", "image_id", "source", "row", "col", "image_path", "label_path", "box_count", "status"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "source_dataset": str(benchmark_dir),
        "source_label_dir": str(source_label_dir),
        "output_dataset": str(output_dir),
        "copy_mode": args.copy_mode,
        "class_policy": "single_class_all_tree_crowns_as_eucalyptus",
        "names": {"0": "eucalyptus"},
        "truncated_uncertain_policy": "kept only in benchmark metadata/error analysis, not YOLO classes",
        "split_policy": "source row-band region-blocked split with val row as train-test buffer",
        "split_image_counts": dict(split_counts),
        "split_box_counts": dict(box_counts),
        "original_class_counts_before_merge": dict(original_class_counts),
        "missing_pairs": missing_labels,
    }
    (output_dir / "build_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    (output_dir / "README.md").write_text(
        "\n".join(
            [
                "# YOLO Detection Dataset v2 Single Class",
                "",
                "Built from `benchmark_v1/images` and `benchmark_v1/yolo_det_labels_truncated_cls`.",
                "",
                "Class policy:",
                "",
                "- `0`: eucalyptus",
                "- truncated/uncertain are not YOLO classes; they remain metadata for error analysis.",
                "",
                "Split policy:",
                "",
                "- source/row-band region-blocked split",
                "- val row acts as a buffer between train and test where possible",
                "",
                f"Train images: {split_counts['train']}, boxes: {box_counts['train']}",
                f"Val images: {split_counts['val']}, boxes: {box_counts['val']}",
                f"Test images: {split_counts['test']}, boxes: {box_counts['test']}",
                f"Missing image/label pairs: {len(missing_labels)}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"dataset_yaml: {output_dir / 'dataset.yaml'}")
    print(f"train images: {split_counts['train']} boxes: {box_counts['train']}")
    print(f"val images: {split_counts['val']} boxes: {box_counts['val']}")
    print(f"test images: {split_counts['test']} boxes: {box_counts['test']}")
    print(f"missing pairs: {len(missing_labels)}")


if __name__ == "__main__":
    main()
