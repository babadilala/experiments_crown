#!/usr/bin/env python3
"""Build benchmark_v1 from raw LabelMe polygon annotations."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


LOG_FIELDS = [
    "experiment_id",
    "experiment_name",
    "stage",
    "purpose",
    "dataset_version",
    "config_path",
    "work_dir",
    "checkpoint_path",
    "prediction_dir",
    "metrics_path",
    "visualization_dir",
    "box_strategy",
    "model_name",
    "main_variable",
    "IoU",
    "Dice",
    "Precision",
    "Recall",
    "F1",
    "match_rate",
    "truncation_errors",
    "adhesion_errors",
    "status",
    "conclusion",
    "next_action",
    "date",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-image-dir", default="01_data/raw/images")
    parser.add_argument("--raw-ann-dir", default="01_data/raw/annotations")
    parser.add_argument("--output-dir", default="01_data/benchmark_v1")
    parser.add_argument("--log-path", default="experiment_log.csv")
    parser.add_argument("--record-path", default="experiment_records.md")
    parser.add_argument("--run-dir", default="03_runs/E00_data_preparation")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def bbox_from_points(points: list[list[float]], width: int, height: int) -> dict[str, int]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x1 = max(0, int(np.floor(min(xs))))
    y1 = max(0, int(np.floor(min(ys))))
    x2 = min(width - 1, int(np.ceil(max(xs))))
    y2 = min(height - 1, int(np.ceil(max(ys))))
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "w": x2 - x1 + 1, "h": y2 - y1 + 1}


def polygon_area(points: list[list[float]]) -> float:
    if len(points) < 3:
        return 0.0
    x = np.array([p[0] for p in points], dtype=np.float64)
    y = np.array([p[1] for p in points], dtype=np.float64)
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def normalize_label(label: str) -> str:
    return (label or "").strip().lower()


def image_files_by_stem(image_dir: Path) -> dict[str, Path]:
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
    return {p.stem: p for p in sorted(image_dir.iterdir()) if p.is_file() and p.suffix.lower() in exts}


def ensure_dirs(output_dir: Path, overwrite: bool) -> dict[str, Path]:
    dirs = {
        "images": output_dir / "images",
        "gt_polygons": output_dir / "gt_polygons",
        "gt_masks": output_dir / "gt_masks",
        "bboxes": output_dir / "bboxes",
    }
    for path in dirs.values():
        if overwrite and path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def append_experiment_log(path: Path, row: dict[str, object]) -> None:
    has_content = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if not has_content:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in LOG_FIELDS})


def append_markdown_record(path: Path, lines: list[str]) -> None:
    if not path.exists():
        path.write_text("# Experiment Records\n\n", encoding="utf-8")
    with path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")


def write_run_record(run_dir: Path, command: str, notes: str) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "command.txt").write_text(command.rstrip() + "\n", encoding="utf-8")
    (run_dir / "notes.md").write_text(notes.rstrip() + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    raw_image_dir = Path(args.raw_image_dir)
    raw_ann_dir = Path(args.raw_ann_dir)
    output_dir = Path(args.output_dir)
    dirs = ensure_dirs(output_dir, args.overwrite)

    images = image_files_by_stem(raw_image_dir)
    annotations = {p.stem: p for p in sorted(raw_ann_dir.glob("*.json"))}
    paired_ids = sorted(set(images) & set(annotations))
    missing_annotations = sorted(set(images) - set(annotations))
    missing_images = sorted(set(annotations) - set(images))

    dataset_rows: list[dict[str, object]] = []
    manifest_rows: list[dict[str, object]] = []
    total_instances = 0

    for image_id in paired_ids:
        image_path = images[image_id]
        ann_path = annotations[image_id]
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        ann = json.loads(ann_path.read_text(encoding="utf-8"))

        instances = []
        mask = Image.new("I", (width, height), 0)
        draw = ImageDraw.Draw(mask)

        for idx, shape in enumerate(ann.get("shapes", []), start=1):
            if shape.get("shape_type") != "polygon":
                continue
            points = shape.get("points") or []
            if len(points) < 3:
                continue
            label = shape.get("label", "")
            bbox = bbox_from_points(points, width, height)
            area = polygon_area(points)
            draw.polygon([tuple(p) for p in points], fill=idx)
            instances.append(
                {
                    "instance_id": idx,
                    "label": label,
                    "normalized_label": normalize_label(label),
                    "bbox": bbox,
                    "polygon": points,
                    "area": round(area, 3),
                    "is_truncated": "truncated" in normalize_label(label),
                    "is_uncertain": "uncertain" in normalize_label(label),
                }
            )

        out_image = dirs["images"] / image_path.name
        out_polygon = dirs["gt_polygons"] / f"{image_id}.json"
        out_bbox = dirs["bboxes"] / f"{image_id}.json"
        out_mask = dirs["gt_masks"] / f"{image_id}.png"

        shutil.copy2(image_path, out_image)
        out_polygon.write_text(
            json.dumps(
                {
                    "image_id": image_id,
                    "image_path": str(out_image),
                    "width": width,
                    "height": height,
                    "source_annotation": str(ann_path),
                    "instances": instances,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        out_bbox.write_text(
            json.dumps(
                {
                    "image_id": image_id,
                    "image_path": str(out_image),
                    "width": width,
                    "height": height,
                    "boxes": [
                        {
                            "instance_id": item["instance_id"],
                            "label": item["label"],
                            "bbox": item["bbox"],
                            "is_truncated": item["is_truncated"],
                            "is_uncertain": item["is_uncertain"],
                        }
                        for item in instances
                    ],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        mask.save(out_mask)

        num_trees = len(instances)
        total_instances += num_trees
        mean_w = float(np.mean([item["bbox"]["w"] for item in instances])) if instances else 0.0
        mean_h = float(np.mean([item["bbox"]["h"] for item in instances])) if instances else 0.0
        truncated = sum(1 for item in instances if item["is_truncated"])
        uncertain = sum(1 for item in instances if item["is_uncertain"])
        density = num_trees / ((width * height) / 1_000_000.0) if width and height else 0.0
        dense_level = "high" if density >= 80 else "medium" if density >= 40 else "low"

        dataset_rows.append(
            {
                "image_id": image_id,
                "image_path": str(out_image),
                "num_trees": num_trees,
                "mean_bbox_w": round(mean_w, 2),
                "mean_bbox_h": round(mean_h, 2),
                "dense_level": dense_level,
                "has_truncation": int(truncated > 0),
                "has_adhesion": "",
                "has_small_tree": "",
                "note": f"truncated={truncated}; uncertain={uncertain}; density_per_mpix={density:.2f}",
            }
        )
        manifest_rows.append(
            {
                "image_id": image_id,
                "image_path": str(out_image),
                "polygon_path": str(out_polygon),
                "mask_path": str(out_mask),
                "bbox_path": str(out_bbox),
                "num_instances": num_trees,
            }
        )

    write_csv(
        output_dir / "dataset_stats.csv",
        dataset_rows,
        [
            "image_id",
            "image_path",
            "num_trees",
            "mean_bbox_w",
            "mean_bbox_h",
            "dense_level",
            "has_truncation",
            "has_adhesion",
            "has_small_tree",
            "note",
        ],
    )
    write_csv(
        output_dir / "manifest.csv",
        manifest_rows,
        ["image_id", "image_path", "polygon_path", "mask_path", "bbox_path", "num_instances"],
    )
    (output_dir / "test_image_list.txt").write_text("\n".join(paired_ids) + "\n", encoding="utf-8")
    (output_dir / "split_test.txt").write_text("\n".join(paired_ids) + "\n", encoding="utf-8")
    (output_dir / "split_train.txt").write_text("", encoding="utf-8")
    (output_dir / "split_val.txt").write_text("", encoding="utf-8")
    (output_dir / "missing_pairs.json").write_text(
        json.dumps(
            {
                "images_without_annotations": missing_annotations,
                "annotations_without_images": missing_images,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "README.md").write_text(
        "\n".join(
            [
                "# benchmark_v1",
                "",
                "Built from `01_data/raw/images` and `01_data/raw/annotations`.",
                "",
                "- `images/`: copied raw RGB images with matching annotations.",
                "- `gt_polygons/`: per-instance polygon JSON files.",
                "- `gt_masks/`: 16-bit instance mask PNG files; pixel value 0 is background.",
                "- `bboxes/`: per-instance bounding boxes generated from polygons.",
                "- `dataset_stats.csv`: per-image dataset statistics.",
                "- `manifest.csv`: paths for each benchmark sample.",
                "- `missing_pairs.json`: raw files excluded because image/annotation pairing is incomplete.",
                "",
                "Current split policy: all paired annotated samples are used as the fixed test benchmark.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    run_dir = Path(args.run_dir)
    command = "python3 " + " ".join(sys.argv)
    notes = "\n".join(
        [
            "# E00 数据准备与评测集构建",
            "",
            "- 实验目的：建立统一、公平、可重复的单木树冠实例分割评测基础。",
            "- 唯一变量：无模型变量；本实验只固定数据版本 benchmark_v1。",
            "- 运行状态：finished",
            f"- 输出数据集：`{output_dir}`",
            f"- 匹配图像/标注：{len(paired_ids)} 张",
            f"- 实例总数：{total_instances}",
            f"- 缺少标注的图像：{len(missing_annotations)} 张",
            f"- 缺少图像的标注：{len(missing_images)} 个",
            "- 主要结果：已生成 image、polygon、instance mask、bbox、manifest 和 dataset_stats。",
            "- 失败现象：无；缺失配对文件已记录到 missing_pairs.json。",
            "- 下一步：运行 E01 框引导必要性验证。",
        ]
    )
    write_run_record(run_dir, command, notes)
    append_experiment_log(
        Path(args.log_path),
        {
            "experiment_id": "E00",
            "experiment_name": "数据准备与评测集构建",
            "stage": "data_preparation",
            "purpose": "建立统一、公平、可重复的单木树冠实例分割评测基础",
            "dataset_version": "benchmark_v1",
            "work_dir": str(run_dir),
            "metrics_path": str(output_dir / "dataset_stats.csv"),
            "status": "finished",
            "conclusion": f"构建benchmark_v1：{len(paired_ids)}张图像，{total_instances}个实例；排除缺少标注图像{len(missing_annotations)}张。",
            "next_action": "运行E01框引导必要性基线：全图分割、原始框分割、扩展框分割。",
            "date": now,
        },
    )
    append_markdown_record(
        Path(args.record_path),
        [
            f"## {now} - E00 数据准备与评测集构建",
            "",
            f"- 输出数据集：`{output_dir}`",
            f"- 匹配图像/标注：{len(paired_ids)} 张",
            f"- 实例总数：{total_instances}",
            f"- 缺少标注的图像：{len(missing_annotations)} 张",
            f"- 缺少图像的标注：{len(missing_images)} 个",
            "- 处理结果：生成 `images/`、`gt_polygons/`、`gt_masks/`、`bboxes/`、`manifest.csv`、`dataset_stats.csv`、`test_image_list.txt`。",
            "- 下一步：运行 E01 框引导必要性基线实验。",
            "",
        ],
    )

    print(f"benchmark_v1 samples: {len(paired_ids)}")
    print(f"instances: {total_instances}")
    print(f"images without annotations: {len(missing_annotations)}")
    print(f"annotations without images: {len(missing_images)}")


if __name__ == "__main__":
    main()
