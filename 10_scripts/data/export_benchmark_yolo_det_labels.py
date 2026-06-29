#!/usr/bin/env python3
"""Export benchmark_v1 bbox JSON files to YOLO detection labels."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path


CLASS_NAMES = {
    0: "eucalyptus",
    1: "eucalyptus_truncated",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", default="01_data/benchmark_v1")
    parser.add_argument("--output-label-dir", default="01_data/benchmark_v1/yolo_det_labels_truncated_cls")
    parser.add_argument("--metrics-dir", default="05_metrics/E00_export_yolo_det_labels")
    parser.add_argument("--report-path", default="00_docs/yolo_det_label_export_report.md")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def yolo_line(bbox: dict, width: int, height: int, class_id: int) -> str:
    x1, y1, x2, y2 = [float(bbox[key]) for key in ("x1", "y1", "x2", "y2")]
    # benchmark boxes are inclusive pixel coordinates; YOLO wants normalized center/size.
    bw = max(1.0, x2 - x1 + 1.0)
    bh = max(1.0, y2 - y1 + 1.0)
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    return f"{class_id} {cx / width:.6f} {cy / height:.6f} {bw / width:.6f} {bh / height:.6f}"


def class_id_for_box(box_item: dict) -> int:
    label = str(box_item.get("label", "")).lower()
    is_truncated = bool(box_item.get("is_truncated")) or "truncated" in label
    return 1 if is_truncated else 0


def main() -> None:
    args = parse_args()
    benchmark_dir = Path(args.benchmark_dir)
    bbox_dir = benchmark_dir / "bboxes"
    image_dir = benchmark_dir / "images"
    output_label_dir = Path(args.output_label_dir)
    metrics_dir = Path(args.metrics_dir)
    report_path = Path(args.report_path)
    output_label_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    if args.overwrite:
        for path in output_label_dir.glob("*.txt"):
            path.unlink()

    bbox_files = sorted(bbox_dir.glob("*.json"))
    rows = []
    class_counter: Counter[int] = Counter()
    uncertain_count = 0
    missing_images = []

    for bbox_path in bbox_files:
        data = json.loads(bbox_path.read_text(encoding="utf-8"))
        image_id = data["image_id"]
        width, height = int(data["width"]), int(data["height"])
        image_exists = any((image_dir / f"{image_id}{ext}").exists() for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"])
        if not image_exists:
            missing_images.append(image_id)

        lines = []
        image_class_counter: Counter[int] = Counter()
        image_uncertain = 0
        for item in data.get("boxes", []):
            class_id = class_id_for_box(item)
            lines.append(yolo_line(item["bbox"], width, height, class_id))
            class_counter[class_id] += 1
            image_class_counter[class_id] += 1
            if bool(item.get("is_uncertain")) or "uncertain" in str(item.get("label", "")).lower():
                uncertain_count += 1
                image_uncertain += 1

        (output_label_dir / f"{image_id}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        rows.append(
            {
                "image_id": image_id,
                "image_exists": int(image_exists),
                "num_boxes": len(lines),
                "num_eucalyptus": image_class_counter[0],
                "num_eucalyptus_truncated": image_class_counter[1],
                "num_uncertain_attribute": image_uncertain,
                "label_path": str(output_label_dir / f"{image_id}.txt"),
            }
        )

    summary_path = metrics_dir / "yolo_det_label_export_summary.csv"
    per_image_path = metrics_dir / "yolo_det_label_export_per_image.csv"
    mapping_path = benchmark_dir / "yolo_class_mapping_truncated_cls.json"
    yaml_path = benchmark_dir / "yolo_dataset_truncated_cls.yaml"

    with per_image_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["image_id", "image_exists", "num_boxes", "num_eucalyptus", "num_eucalyptus_truncated", "num_uncertain_attribute", "label_path"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = [
        {"item": "bbox_file_count", "value": len(bbox_files)},
        {"item": "exported_label_file_count", "value": len(list(output_label_dir.glob("*.txt")))},
        {"item": "total_boxes", "value": sum(class_counter.values())},
        {"item": "class_0_eucalyptus", "value": class_counter[0]},
        {"item": "class_1_eucalyptus_truncated", "value": class_counter[1]},
        {"item": "uncertain_attribute_count_not_class", "value": uncertain_count},
        {"item": "missing_images", "value": len(missing_images)},
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["item", "value"])
        writer.writeheader()
        writer.writerows(summary_rows)

    mapping_path.write_text(
        json.dumps(
            {
                "0": "eucalyptus",
                "1": "eucalyptus_truncated",
                "rules": {
                    "Eucalyptus/eucalyptus": "0",
                    "Eucalyptus_truncated/eucalyptus_truncated": "1",
                    "Eucalyptus_uncertain/eucalyptus_uncertain": "0 unless also marked truncated; uncertain is retained only as analysis attribute",
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {benchmark_dir.resolve()}",
                "train: images",
                "val: images",
                "test: images",
                f"labels: {output_label_dir.resolve()}",
                "names:",
                "  0: eucalyptus",
                "  1: eucalyptus_truncated",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    report = [
        "# YOLO Detection Label Export Report",
        "",
        f"Export time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Class Mapping",
        "",
        "- `0`: eucalyptus",
        "- `1`: eucalyptus_truncated",
        "- `uncertain`: not a YOLO class; retained only as an analysis attribute.",
        "",
        "## Export Summary",
        "",
        f"- bbox files: {len(bbox_files)}",
        f"- exported label files: {len(list(output_label_dir.glob('*.txt')))}",
        f"- total boxes: {sum(class_counter.values())}",
        f"- class 0 eucalyptus: {class_counter[0]}",
        f"- class 1 eucalyptus_truncated: {class_counter[1]}",
        f"- uncertain attribute count: {uncertain_count}",
        f"- missing images: {len(missing_images)}",
        "",
        "## Outputs",
        "",
        f"- labels: `{output_label_dir}`",
        f"- class mapping: `{mapping_path}`",
        f"- dataset yaml: `{yaml_path}`",
        f"- per-image stats: `{per_image_path}`",
        f"- summary: `{summary_path}`",
    ]
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")

    print(f"exported_label_files: {len(list(output_label_dir.glob('*.txt')))}")
    print(f"total_boxes: {sum(class_counter.values())}")
    print(f"class_0_eucalyptus: {class_counter[0]}")
    print(f"class_1_eucalyptus_truncated: {class_counter[1]}")
    print(f"uncertain_attribute_count_not_class: {uncertain_count}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
