#!/usr/bin/env python3
"""Check benchmark_v1 completeness, compute dataset stats, and draw previews."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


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


STATS_FIELDS = [
    "image_id",
    "image_path",
    "width",
    "height",
    "num_trees",
    "bbox_count",
    "polygon_count",
    "mask_instance_count",
    "mean_bbox_w",
    "mean_bbox_h",
    "mean_bbox_area",
    "median_bbox_area",
    "min_bbox_area",
    "max_bbox_area",
    "mean_bbox_aspect_ratio",
    "truncated_count",
    "adhesion_count",
    "small_tree_count",
    "uncertain_count",
    "has_truncation",
    "has_adhesion",
    "has_small_tree",
    "in_test_image_list",
    "is_complete",
    "note",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", default="01_data/benchmark_v1")
    parser.add_argument("--visualization-dir", default="06_visualizations/E00_dataset_check")
    parser.add_argument("--final-table-path", default="05_metrics/final_tables/table_4_1_dataset_stats.csv")
    parser.add_argument("--run-dir", default="03_runs/crown_E00_dataset_check")
    parser.add_argument("--log-path", default="experiment_log.csv")
    parser.add_argument("--record-path", default="experiment_records.md")
    parser.add_argument("--preview-count", type=int, default=20)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument(
        "--small-tree-area-threshold",
        type=float,
        default=2500.0,
        help="BBox area threshold used only as a supplementary small-tree flag.",
    )
    return parser.parse_args()


def image_files_by_stem(image_dir: Path) -> dict[str, Path]:
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
    if not image_dir.exists():
        return {}
    return {p.stem: p for p in sorted(image_dir.iterdir()) if p.is_file() and p.suffix.lower() in exts}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_test_list(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def safe_mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def safe_median(values: list[float]) -> float:
    return float(np.median(values)) if values else 0.0


def label_has(item: dict, keyword: str) -> bool:
    label = str(item.get("label", item.get("normalized_label", ""))).lower()
    normalized = str(item.get("normalized_label", "")).lower()
    return keyword in label or keyword in normalized


def bbox_area(box: dict) -> float:
    bbox = box.get("bbox", box)
    w = float(bbox.get("w", max(0.0, float(bbox.get("x2", 0)) - float(bbox.get("x1", 0)) + 1)))
    h = float(bbox.get("h", max(0.0, float(bbox.get("y2", 0)) - float(bbox.get("y1", 0)) + 1)))
    return w * h


def bbox_wh(box: dict) -> tuple[float, float]:
    bbox = box.get("bbox", box)
    w = float(bbox.get("w", max(0.0, float(bbox.get("x2", 0)) - float(bbox.get("x1", 0)) + 1)))
    h = float(bbox.get("h", max(0.0, float(bbox.get("y2", 0)) - float(bbox.get("y1", 0)) + 1)))
    return w, h


def mask_instance_count(path: Path) -> int:
    if not path.exists():
        return 0
    arr = np.array(Image.open(path))
    return int(np.count_nonzero(np.unique(arr)))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def update_experiment_log(path: Path, row: dict[str, object]) -> None:
    rows: list[dict[str, str]] = []
    if path.exists() and path.stat().st_size > 0:
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for existing in reader:
                rows.append(existing)
    filtered = [item for item in rows if item.get("experiment_id") != row["experiment_id"]]
    filtered.append({field: str(row.get(field, "")) for field in LOG_FIELDS})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows(filtered)


def append_record(path: Path, lines: list[str]) -> None:
    if not path.exists():
        path.write_text("# Experiment Records\n\n", encoding="utf-8")
    with path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")


def get_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def draw_preview(
    image_path: Path,
    bbox_path: Path,
    polygon_path: Path,
    mask_path: Path,
    out_path: Path,
) -> None:
    image = Image.open(image_path).convert("RGB")
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay, "RGBA")

    boxes = []
    if bbox_path.exists():
        boxes = load_json(bbox_path).get("boxes", [])
        for item in boxes:
            bbox = item.get("bbox", {})
            draw.rectangle(
                [bbox.get("x1", 0), bbox.get("y1", 0), bbox.get("x2", 0), bbox.get("y2", 0)],
                outline=(255, 40, 40, 255),
                width=2,
            )

    polygons = []
    if polygon_path.exists():
        polygons = load_json(polygon_path).get("instances", [])
        for item in polygons:
            pts = [tuple(point) for point in item.get("polygon", [])]
            if len(pts) >= 3:
                draw.polygon(pts, fill=(30, 200, 80, 45), outline=(30, 200, 80, 220))

    mask_count = mask_instance_count(mask_path)
    combined = Image.blend(image, overlay, alpha=0.75)
    pad_top = 54
    canvas = Image.new("RGB", (combined.width, combined.height + pad_top), (255, 255, 255))
    canvas.paste(combined, (0, pad_top))
    header = ImageDraw.Draw(canvas)
    font = get_font(16)
    small = get_font(13)
    image_id = image_path.stem
    header.text((8, 6), image_id, fill=(20, 20, 20), font=font)
    header.text(
        (8, 30),
        f"bbox={len(boxes)}  polygon={len(polygons)}  mask_instances={mask_count}",
        fill=(40, 40, 40),
        font=small,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def write_run_files(run_dir: Path, command: str, notes: str) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "command.txt").write_text(command.rstrip() + "\n", encoding="utf-8")
    (run_dir / "notes.md").write_text(notes.rstrip() + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    benchmark_dir = Path(args.benchmark_dir)
    image_dir = benchmark_dir / "images"
    bbox_dir = benchmark_dir / "bboxes"
    polygon_dir = benchmark_dir / "gt_polygons"
    mask_dir = benchmark_dir / "gt_masks"
    test_list_path = benchmark_dir / "test_image_list.txt"
    stats_path = benchmark_dir / "dataset_stats.csv"
    missing_report_path = benchmark_dir / "missing_files_report.txt"
    visualization_dir = Path(args.visualization_dir)
    final_table_path = Path(args.final_table_path)
    run_dir = Path(args.run_dir)

    required_dirs = [image_dir, bbox_dir, polygon_dir, mask_dir]
    missing_dirs = [str(path) for path in required_dirs if not path.exists()]
    test_ids = read_test_list(test_list_path)
    test_id_set = set(test_ids)
    images = image_files_by_stem(image_dir)

    bbox_ids = {p.stem for p in bbox_dir.glob("*.json")} if bbox_dir.exists() else set()
    polygon_ids = {p.stem for p in polygon_dir.glob("*.json")} if polygon_dir.exists() else set()
    mask_ids = {p.stem for p in mask_dir.glob("*.png")} if mask_dir.exists() else set()
    all_ids = sorted(set(images) | bbox_ids | polygon_ids | mask_ids | test_id_set)

    rows: list[dict[str, object]] = []
    missing_lines: list[str] = []
    complete_ids: list[str] = []
    total_bbox = 0
    total_polygon = 0
    total_mask_instances = 0
    total_truncated = 0
    total_adhesion = 0
    total_small = 0

    for image_id in all_ids:
        image_path = images.get(image_id, image_dir / f"{image_id}.png")
        bbox_path = bbox_dir / f"{image_id}.json"
        polygon_path = polygon_dir / f"{image_id}.json"
        mask_path = mask_dir / f"{image_id}.png"
        missing = []
        if image_id not in images:
            missing.append("image")
        if not bbox_path.exists():
            missing.append("bbox")
        if not polygon_path.exists():
            missing.append("gt_polygon")
        if not mask_path.exists():
            missing.append("gt_mask")
        if missing:
            missing_lines.append(f"{image_id}: missing {', '.join(missing)}")

        width = height = 0
        if image_id in images:
            with Image.open(image_path) as img:
                width, height = img.size

        boxes = load_json(bbox_path).get("boxes", []) if bbox_path.exists() else []
        polygons = load_json(polygon_path).get("instances", []) if polygon_path.exists() else []
        mask_count = mask_instance_count(mask_path)
        areas = [bbox_area(item) for item in boxes]
        widths_heights = [bbox_wh(item) for item in boxes]
        widths = [item[0] for item in widths_heights]
        heights = [item[1] for item in widths_heights]
        ratios = [w / h for w, h in widths_heights if h > 0]

        truncated_count = sum(
            1 for item in boxes if item.get("is_truncated") or label_has(item, "truncated")
        )
        adhesion_count = sum(1 for item in boxes if label_has(item, "adhesion"))
        uncertain_count = sum(
            1 for item in boxes if item.get("is_uncertain") or label_has(item, "uncertain")
        )
        small_label_count = sum(1 for item in boxes if label_has(item, "small"))
        small_area_count = sum(1 for area in areas if area <= args.small_tree_area_threshold)
        small_tree_count = max(small_label_count, small_area_count)

        total_bbox += len(boxes)
        total_polygon += len(polygons)
        total_mask_instances += mask_count
        total_truncated += truncated_count
        total_adhesion += adhesion_count
        total_small += small_tree_count
        is_complete = not missing
        if is_complete:
            complete_ids.append(image_id)

        notes = []
        if missing:
            notes.append("missing=" + "|".join(missing))
        if len(boxes) != len(polygons):
            notes.append(f"bbox_polygon_count_mismatch={len(boxes)}:{len(polygons)}")
        if mask_count != len(polygons):
            notes.append(f"mask_polygon_count_mismatch={mask_count}:{len(polygons)}")
        if small_area_count > 0 and small_label_count == 0:
            notes.append(f"small_tree_by_bbox_area_threshold<={args.small_tree_area_threshold:g}")

        rows.append(
            {
                "image_id": image_id,
                "image_path": str(image_path) if image_id in images else "",
                "width": width,
                "height": height,
                "num_trees": len(polygons),
                "bbox_count": len(boxes),
                "polygon_count": len(polygons),
                "mask_instance_count": mask_count,
                "mean_bbox_w": round(safe_mean(widths), 2),
                "mean_bbox_h": round(safe_mean(heights), 2),
                "mean_bbox_area": round(safe_mean(areas), 2),
                "median_bbox_area": round(safe_median(areas), 2),
                "min_bbox_area": round(min(areas), 2) if areas else 0,
                "max_bbox_area": round(max(areas), 2) if areas else 0,
                "mean_bbox_aspect_ratio": round(safe_mean(ratios), 4),
                "truncated_count": truncated_count,
                "adhesion_count": adhesion_count,
                "small_tree_count": small_tree_count,
                "uncertain_count": uncertain_count,
                "has_truncation": int(truncated_count > 0),
                "has_adhesion": int(adhesion_count > 0),
                "has_small_tree": int(small_tree_count > 0),
                "in_test_image_list": int(image_id in test_id_set),
                "is_complete": int(is_complete),
                "note": "; ".join(notes),
            }
        )

    write_csv(stats_path, rows, STATS_FIELDS)
    shutil.copy2(stats_path, final_table_path)

    random.seed(args.random_seed)
    preview_ids = random.sample(complete_ids, min(args.preview_count, len(complete_ids)))
    for image_id in preview_ids:
        draw_preview(
            images[image_id],
            bbox_dir / f"{image_id}.json",
            polygon_dir / f"{image_id}.json",
            mask_dir / f"{image_id}.png",
            visualization_dir / f"{image_id}_dataset_check.png",
        )

    fixed_test_missing = sorted(test_id_set - set(images))
    missing_report = [
        "benchmark_v1 missing files report",
        f"generated_at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        f"missing_required_dirs: {missing_dirs if missing_dirs else 'none'}",
        f"test_image_list_exists: {test_list_path.exists()}",
        f"test_image_list_count: {len(test_ids)}",
        f"image_count: {len(images)}",
        f"bbox_file_count: {len(bbox_ids)}",
        f"polygon_file_count: {len(polygon_ids)}",
        f"mask_file_count: {len(mask_ids)}",
        f"complete_sample_count: {len(complete_ids)}",
        f"test_ids_missing_images: {fixed_test_missing if fixed_test_missing else 'none'}",
        "",
        "per_sample_missing:",
    ]
    missing_report.extend(missing_lines if missing_lines else ["none"])
    missing_report_path.write_text("\n".join(missing_report) + "\n", encoding="utf-8")

    status = "failed" if missing_dirs or missing_lines or fixed_test_missing else "finished"
    conclusion = (
        f"benchmark_v1完整，可用于后续E01-E06实验；图像{len(images)}张，固定测试集{len(test_ids)}张，"
        f"bbox总数{total_bbox}，polygon总数{total_polygon}，mask实例总数{total_mask_instances}。"
        if status == "finished"
        else f"benchmark_v1存在缺失项，请先查看{missing_report_path}后再进入E01。"
    )
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    command = "python3 " + " ".join(sys.argv)
    notes = "\n".join(
        [
            "# E00_dataset_check benchmark_v1 数据集统计与固定测试集检查",
            "",
            "- 实验目的：检查 benchmark_v1 是否可作为 E01-E06 的固定评测集。",
            "- 唯一变量：无模型变量；仅统计和检查 benchmark_v1。",
            f"- 运行状态：{status}",
            f"- 图像数量：{len(images)}",
            f"- 固定测试集数量：{len(test_ids)}",
            f"- bbox 总数：{total_bbox}",
            f"- polygon 总数：{total_polygon}",
            f"- mask 实例总数：{total_mask_instances}",
            f"- 截断实例数：{total_truncated}",
            f"- 粘连备注实例数：{total_adhesion}",
            f"- 小树实例数：{total_small}（包含 bbox 面积阈值辅助标记）",
            f"- 缺失样本记录：`{missing_report_path}`",
            f"- 统计表：`{stats_path}`",
            f"- 预览图目录：`{visualization_dir}`",
            "- 失败现象：无。" if status == "finished" else "- 失败现象：存在缺失目录或缺失样本文件。",
            "- 下一步：进入 E01 框引导必要性验证。" if status == "finished" else "- 下一步：补齐缺失文件后重新运行本检查。",
        ]
    )
    write_run_files(run_dir, command, notes)
    update_experiment_log(
        Path(args.log_path),
        {
            "experiment_id": "E00_dataset_check",
            "experiment_name": "benchmark_v1数据集统计与固定测试集检查",
            "stage": "E00",
            "purpose": "检查benchmark_v1完整性并生成数据统计与随机标注预览图",
            "dataset_version": "benchmark_v1",
            "work_dir": str(run_dir),
            "metrics_path": str(stats_path),
            "visualization_dir": str(visualization_dir),
            "main_variable": "dataset_completeness_check",
            "status": status,
            "conclusion": conclusion,
            "next_action": "进入E01框引导必要性验证" if status == "finished" else "补齐缺失文件后重新运行E00_dataset_check",
            "date": now,
        },
    )
    append_record(
        Path(args.record_path),
        [
            f"## {now} - E00_dataset_check benchmark_v1 数据集统计与固定测试集检查",
            "",
            f"- 状态：{status}",
            f"- 图像数量：{len(images)}",
            f"- 固定测试集数量：{len(test_ids)}",
            f"- bbox 总数：{total_bbox}",
            f"- polygon 总数：{total_polygon}",
            f"- mask 实例总数：{total_mask_instances}",
            f"- 缺失文件报告：`{missing_report_path}`",
            f"- 预览图目录：`{visualization_dir}`",
            f"- 结论：{conclusion}",
            "",
        ],
    )

    print(f"status: {status}")
    print(f"images: {len(images)}")
    print(f"fixed_test_images: {len(test_ids)}")
    print(f"total_bbox: {total_bbox}")
    print(f"total_polygons: {total_polygon}")
    print(f"total_mask_instances: {total_mask_instances}")
    print(f"missing_report: {missing_report_path}")
    print(f"preview_dir: {visualization_dir}")


if __name__ == "__main__":
    main()
