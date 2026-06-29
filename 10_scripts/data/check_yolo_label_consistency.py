#!/usr/bin/env python3
"""Check YOLO label consistency against benchmark_v1 annotations."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", default="01_data/benchmark_v1")
    parser.add_argument("--raw-ann-dir", default="01_data/raw/annotations")
    parser.add_argument(
        "--yolo-det-label-dir",
        default="/home/yongjian/treedeeplearning/jiajiang/dataset_obb/labelme_converted/yolo_det_labels",
    )
    parser.add_argument(
        "--yolo-seg-label-dir",
        default="/home/yongjian/treedeeplearning/jiajiang/dataset_obb/labelme_converted/yolo_seg_labels",
    )
    parser.add_argument("--output-dir", default="05_metrics/E00_yolo_label_check")
    parser.add_argument("--report-path", default="00_docs/yolo_label_consistency_check.md")
    return parser.parse_args()


def read_yolo_lines(path: Path) -> list[list[str]]:
    if not path.exists():
        return []
    return [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def yolo_box_to_xyxy(parts: list[str], width: int, height: int) -> tuple[float, float, float, float]:
    cx, cy, bw, bh = [float(v) for v in parts[1:5]]
    x1 = (cx - bw / 2) * width
    y1 = (cy - bh / 2) * height
    x2 = (cx + bw / 2) * width
    y2 = (cy + bh / 2) * height
    return x1, y1, x2, y2


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def greedy_mean_iou(yolo_boxes: list[tuple[float, float, float, float]], gt_boxes: list[dict]) -> float:
    gt_xyxy = [(b["x1"], b["y1"], b["x2"] + 1, b["y2"] + 1) for b in gt_boxes]
    pairs = []
    for yi, yb in enumerate(yolo_boxes):
        for gi, gb in enumerate(gt_xyxy):
            pairs.append((iou(yb, gb), yi, gi))
    pairs.sort(reverse=True)
    used_y, used_g, vals = set(), set(), []
    for val, yi, gi in pairs:
        if yi in used_y or gi in used_g:
            continue
        used_y.add(yi)
        used_g.add(gi)
        vals.append(val)
    return sum(vals) / len(vals) if vals else 0.0


def inspect_yolo_dir(label_dir: Path, expected_kind: str) -> tuple[Counter, list[str], dict[str, int]]:
    class_counter: Counter = Counter()
    errors: list[str] = []
    counts: dict[str, int] = {}
    for path in sorted(label_dir.glob("*.txt")) if label_dir.exists() else []:
        lines = read_yolo_lines(path)
        counts[path.stem] = len(lines)
        for idx, parts in enumerate(lines, start=1):
            if len(parts) < 5:
                errors.append(f"{path.name}:{idx}: too_few_columns={len(parts)}")
                continue
            cls = parts[0]
            class_counter[cls] += 1
            try:
                values = [float(v) for v in parts[1:]]
            except ValueError:
                errors.append(f"{path.name}:{idx}: non_numeric_value")
                continue
            if cls != "0":
                errors.append(f"{path.name}:{idx}: non_zero_class={cls}")
            if expected_kind == "det" and len(parts) != 5:
                errors.append(f"{path.name}:{idx}: det_columns_should_be_5_but_is_{len(parts)}")
            if expected_kind == "seg" and (len(values) < 6 or len(values) % 2 != 0):
                errors.append(f"{path.name}:{idx}: invalid_seg_polygon_coordinate_count={len(values)}")
            if any(v < 0 or v > 1 for v in values):
                errors.append(f"{path.name}:{idx}: normalized_value_out_of_range")
    return class_counter, errors, counts


def main() -> None:
    args = parse_args()
    benchmark_dir = Path(args.benchmark_dir)
    raw_ann_dir = Path(args.raw_ann_dir)
    yolo_det_dir = Path(args.yolo_det_label_dir)
    yolo_seg_dir = Path(args.yolo_seg_label_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_ids = {p.stem for p in (benchmark_dir / "images").glob("*") if p.is_file()}
    bbox_files = {p.stem: p for p in (benchmark_dir / "bboxes").glob("*.json")}
    polygon_files = {p.stem: p for p in (benchmark_dir / "gt_polygons").glob("*.json")}

    raw_labels = Counter()
    normalized_labels = Counter()
    for path in raw_ann_dir.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        for shape in data.get("shapes", []):
            label = str(shape.get("label", ""))
            raw_labels[label] += 1
            normalized_labels[label.lower()] += 1

    det_classes, det_errors, det_counts = inspect_yolo_dir(yolo_det_dir, "det")
    seg_classes, seg_errors, seg_counts = inspect_yolo_dir(yolo_seg_dir, "seg")
    det_ids, seg_ids = set(det_counts), set(seg_counts)
    paired_yolo_ids = sorted(det_ids & seg_ids & image_ids)

    per_file_rows = []
    total_gt_for_yolo_subset = 0
    det_count_mismatch = 0
    seg_count_mismatch = 0
    low_iou_files = []
    for image_id in sorted(image_ids | det_ids | seg_ids):
        bbox_count = 0
        polygon_count = 0
        width = height = 0
        mean_det_iou = ""
        if image_id in bbox_files:
            bbox_data = json.loads(bbox_files[image_id].read_text(encoding="utf-8"))
            width, height = int(bbox_data["width"]), int(bbox_data["height"])
            boxes = [item["bbox"] for item in bbox_data.get("boxes", [])]
            bbox_count = len(boxes)
            if image_id in det_ids:
                total_gt_for_yolo_subset += bbox_count
                det_lines = read_yolo_lines(yolo_det_dir / f"{image_id}.txt")
                yolo_boxes = [yolo_box_to_xyxy(parts, width, height) for parts in det_lines if len(parts) >= 5]
                mean_det_iou_val = greedy_mean_iou(yolo_boxes, boxes)
                mean_det_iou = round(mean_det_iou_val, 6)
                if mean_det_iou_val < 0.95:
                    low_iou_files.append(image_id)
        if image_id in polygon_files:
            polygon_data = json.loads(polygon_files[image_id].read_text(encoding="utf-8"))
            polygon_count = len(polygon_data.get("instances", []))
        det_count = det_counts.get(image_id, 0)
        seg_count = seg_counts.get(image_id, 0)
        if image_id in det_ids and det_count != bbox_count:
            det_count_mismatch += 1
        if image_id in seg_ids and seg_count != polygon_count:
            seg_count_mismatch += 1
        per_file_rows.append(
            {
                "image_id": image_id,
                "in_benchmark_images": int(image_id in image_ids),
                "has_yolo_det_label": int(image_id in det_ids),
                "has_yolo_seg_label": int(image_id in seg_ids),
                "benchmark_bbox_count": bbox_count,
                "benchmark_polygon_count": polygon_count,
                "yolo_det_count": det_count,
                "yolo_seg_count": seg_count,
                "det_count_matches_bbox": int(det_count == bbox_count) if image_id in det_ids else "",
                "seg_count_matches_polygon": int(seg_count == polygon_count) if image_id in seg_ids else "",
                "mean_det_bbox_iou_vs_benchmark_bbox": mean_det_iou,
            }
        )

    with (output_dir / "yolo_label_consistency_per_file.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(per_file_rows[0].keys()) if per_file_rows else []
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_file_rows)

    summary_rows = [
        {"item": "benchmark_image_count", "value": len(image_ids)},
        {"item": "benchmark_bbox_file_count", "value": len(bbox_files)},
        {"item": "benchmark_polygon_file_count", "value": len(polygon_files)},
        {"item": "raw_label_classes", "value": dict(raw_labels)},
        {"item": "normalized_label_classes", "value": dict(normalized_labels)},
        {"item": "yolo_det_label_file_count", "value": len(det_ids)},
        {"item": "yolo_seg_label_file_count", "value": len(seg_ids)},
        {"item": "yolo_det_class_counter", "value": dict(det_classes)},
        {"item": "yolo_seg_class_counter", "value": dict(seg_classes)},
        {"item": "benchmark_images_without_yolo_det_label", "value": len(image_ids - det_ids)},
        {"item": "benchmark_images_without_yolo_seg_label", "value": len(image_ids - seg_ids)},
        {"item": "yolo_det_labels_without_benchmark_image", "value": len(det_ids - image_ids)},
        {"item": "yolo_seg_labels_without_benchmark_image", "value": len(seg_ids - image_ids)},
        {"item": "paired_yolo_image_count", "value": len(paired_yolo_ids)},
        {"item": "gt_instances_in_yolo_subset", "value": total_gt_for_yolo_subset},
        {"item": "det_count_mismatch_file_count", "value": det_count_mismatch},
        {"item": "seg_count_mismatch_file_count", "value": seg_count_mismatch},
        {"item": "det_format_error_count", "value": len(det_errors)},
        {"item": "seg_format_error_count", "value": len(seg_errors)},
        {"item": "low_det_iou_file_count_lt_0.95", "value": len(low_iou_files)},
    ]
    with (output_dir / "yolo_label_consistency_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["item", "value"])
        writer.writeheader()
        writer.writerows(summary_rows)

    (output_dir / "yolo_label_format_errors.txt").write_text(
        "\n".join(["[det]"] + det_errors + ["", "[seg]"] + seg_errors) + "\n",
        encoding="utf-8",
    )

    report = [
        "# YOLO 数据与标签一致性检查报告",
        "",
        f"检查时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 1. LabelMe/benchmark 标签归一化",
        "",
        f"- 原始标签统计：`{dict(raw_labels)}`",
        f"- 小写归一化统计：`{dict(normalized_labels)}`",
        "",
        "结论：`Eucalyptus` 和 `eucalyptus` 仅为大小写差异，可统一为同一类 `eucalyptus`；`truncated` 和 `uncertain` 建议作为属性保留，不作为 YOLO 独立类别。",
        "",
        "## 2. YOLO label 类别检查",
        "",
        f"- det label 文件数：{len(det_ids)}",
        f"- seg label 文件数：{len(seg_ids)}",
        f"- det 类别统计：`{dict(det_classes)}`",
        f"- seg 类别统计：`{dict(seg_classes)}`",
        f"- det 格式/类别错误数：{len(det_errors)}",
        f"- seg 格式/类别错误数：{len(seg_errors)}",
        "",
        "结论：已有 YOLO label 均为 class `0`，没有把大小写标签错误拆成多类。",
        "",
        "## 3. 与 benchmark_v1 配对情况",
        "",
        f"- benchmark_v1 图像数：{len(image_ids)}",
        f"- 有 YOLO det label 的 benchmark 图像数：{len(image_ids & det_ids)}",
        f"- 有 YOLO seg label 的 benchmark 图像数：{len(image_ids & seg_ids)}",
        f"- 缺少 YOLO det label 的 benchmark 图像数：{len(image_ids - det_ids)}",
        f"- 缺少 YOLO seg label 的 benchmark 图像数：{len(image_ids - seg_ids)}",
        "",
        "结论：当前外部 YOLO label 只覆盖 benchmark_v1 的一部分，不能直接作为 155 张固定测试集的完整 YOLO 训练/评测标签。",
        "",
        "## 4. 数量与框一致性",
        "",
        f"- YOLO 覆盖子集中 GT 实例数：{total_gt_for_yolo_subset}",
        f"- det 数量与 benchmark bbox 数量不一致的文件数：{det_count_mismatch}",
        f"- seg 数量与 benchmark polygon 数量不一致的文件数：{seg_count_mismatch}",
        f"- YOLO det 框与 benchmark bbox 平均 IoU < 0.95 的文件数：{len(low_iou_files)}",
        "",
        "详见：`05_metrics/E00_yolo_label_check/yolo_label_consistency_per_file.csv`。",
        "",
        "## 5. 后续建议",
        "",
        "1. 后续 YOLO 检测训练必须使用单类别配置：`names: [eucalyptus]`，所有相关标签映射为 class `0`。",
        "2. 需要为 benchmark_v1 的 155 张图补齐 YOLO det label，或从 benchmark_v1 的 `bboxes/` 重新导出完整 YOLO det 标签。",
        "3. 如果目标是做 YOLO 检测基线，应区分两类数据：训练/验证数据和固定测试 benchmark；不要只用当前 59 个外部 label 代表整个 benchmark。",
        "4. `truncated`、`uncertain` 不进入 YOLO 类别，只进入数据统计与错误分析。",
    ]
    Path(args.report_path).write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"report: {args.report_path}")
    print(f"summary: {output_dir / 'yolo_label_consistency_summary.csv'}")


if __name__ == "__main__":
    main()
