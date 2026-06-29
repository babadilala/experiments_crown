#!/usr/bin/env python3
"""Check YOLO detection dataset split quality for crown experiments.

The script is read-only for datasets. It reports:
- class distribution and label format status;
- image/label pairing;
- small-box and high-density sample distribution;
- likely spatial leakage between train/val/test caused by adjacent tiles;
- recommended next split strategy for a single-class YOLO v2 dataset.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
GRID_RE = re.compile(r"^(?P<source>.+)_r(?P<row>\d+)_c(?P<col>\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default="01_data/yolo_detection_v1")
    parser.add_argument("--output-dir", default="05_metrics/E15_yolo_data_training_optimization")
    parser.add_argument("--report-path", default="09_reports/E15_yolo_dataset_quality_check_report.md")
    parser.add_argument("--small-box-percentile", type=float, default=50.0)
    parser.add_argument("--high-density-percentile", type=float, default=75.0)
    parser.add_argument("--neighbor-distance", type=int, default=1)
    return parser.parse_args()


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    k = (len(values) - 1) * q / 100.0
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return float(values[int(k)])
    return float(values[lo] * (hi - k) + values[hi] * (k - lo))


def parse_image_id(stem: str) -> tuple[str, int | None, int | None]:
    m = GRID_RE.match(stem)
    if not m:
        return stem, None, None
    return m.group("source"), int(m.group("row")), int(m.group("col"))


def read_yolo_label(path: Path, width: int, height: int) -> tuple[list[dict], list[str]]:
    boxes: list[dict] = []
    errors: list[str] = []
    if not path.exists():
        return boxes, ["missing_label"]
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"line_{line_no}_bad_column_count")
            continue
        try:
            cls_id = int(float(parts[0]))
            cx, cy, bw, bh = [float(x) for x in parts[1:]]
        except ValueError:
            errors.append(f"line_{line_no}_non_numeric")
            continue
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            errors.append(f"line_{line_no}_out_of_range")
        area_px = bw * width * bh * height
        boxes.append(
            {
                "class_id": cls_id,
                "cx": cx,
                "cy": cy,
                "w": bw,
                "h": bh,
                "area_px": area_px,
                "width_px": bw * width,
                "height_px": bh * height,
            }
        )
    return boxes, errors


def collect_images(dataset_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for split in ("train", "val", "test"):
        image_dir = dataset_dir / "images" / split
        label_dir = dataset_dir / "labels" / split
        for image_path in sorted(p for p in image_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS):
            source, row, col = parse_image_id(image_path.stem)
            label_path = label_dir / f"{image_path.stem}.txt"
            with Image.open(image_path) as im:
                width, height = im.size
            boxes, errors = read_yolo_label(label_path, width, height)
            rows.append(
                {
                    "split": split,
                    "image_id": image_path.stem,
                    "image_path": str(image_path),
                    "label_path": str(label_path),
                    "label_exists": int(label_path.exists()),
                    "source": source,
                    "row": row if row is not None else "",
                    "col": col if col is not None else "",
                    "width": width,
                    "height": height,
                    "box_count": len(boxes),
                    "class_0_count": sum(1 for b in boxes if b["class_id"] == 0),
                    "class_1_count": sum(1 for b in boxes if b["class_id"] == 1),
                    "other_class_count": sum(1 for b in boxes if b["class_id"] not in {0, 1}),
                    "label_errors": ";".join(errors),
                    "boxes": boxes,
                }
            )
    return rows


def write_csv(path: Path, rows: list[dict], exclude: set[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exclude = exclude or set()
    flat_rows = [{k: v for k, v in row.items() if k not in exclude} for row in rows]
    fields = sorted({k for row in flat_rows for k in row.keys()}) if flat_rows else ["empty"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat_rows)


def leakage_pairs(rows: list[dict], neighbor_distance: int) -> list[dict]:
    by_source: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["row"] != "" and row["col"] != "":
            by_source[row["source"]].append(row)
    pairs: list[dict] = []
    for source, items in by_source.items():
        for i, a in enumerate(items):
            for b in items[i + 1 :]:
                if a["split"] == b["split"]:
                    continue
                dr = abs(int(a["row"]) - int(b["row"]))
                dc = abs(int(a["col"]) - int(b["col"]))
                if max(dr, dc) <= neighbor_distance:
                    pairs.append(
                        {
                            "source": source,
                            "image_a": a["image_id"],
                            "split_a": a["split"],
                            "row_a": a["row"],
                            "col_a": a["col"],
                            "image_b": b["image_id"],
                            "split_b": b["split"],
                            "row_b": b["row"],
                            "col_b": b["col"],
                            "grid_distance": max(dr, dc),
                        }
                    )
    return pairs


def source_summary(rows: list[dict]) -> list[dict]:
    out = []
    for source, items in sorted(defaultdict(list, {s: [r for r in rows if r["source"] == s] for s in {r["source"] for r in rows}}).items()):
        split_counts = Counter(r["split"] for r in items)
        row_values = [int(r["row"]) for r in items if r["row"] != ""]
        col_values = [int(r["col"]) for r in items if r["col"] != ""]
        out.append(
            {
                "source": source,
                "image_count": len(items),
                "train_images": split_counts.get("train", 0),
                "val_images": split_counts.get("val", 0),
                "test_images": split_counts.get("test", 0),
                "spans_multiple_splits": int(sum(1 for v in split_counts.values() if v > 0) > 1),
                "row_min": min(row_values) if row_values else "",
                "row_max": max(row_values) if row_values else "",
                "col_min": min(col_values) if col_values else "",
                "col_max": max(col_values) if col_values else "",
            }
        )
    return out


def recommended_split(rows: list[dict]) -> list[dict]:
    """Create a preview region split with row bands inside each source.

    This is a proposal only. It deliberately uses row bands to reduce random
    adjacency leakage. A one-row buffer should be manually reviewed before
    building a final v2 dataset.
    """
    out = []
    for source in sorted({r["source"] for r in rows}):
        items = [r for r in rows if r["source"] == source and r["row"] != ""]
        if not items:
            continue
        row_min = min(int(r["row"]) for r in items)
        row_max = max(int(r["row"]) for r in items)
        span = row_max - row_min + 1
        val_start = row_min + max(1, int(span * 0.65))
        test_start = row_min + max(2, int(span * 0.80))
        for r in items:
            rr = int(r["row"])
            if rr >= test_start:
                split = "test"
            elif rr >= val_start:
                split = "val"
            else:
                split = "train"
            out.append(
                {
                    "image_id": r["image_id"],
                    "source": source,
                    "row": r["row"],
                    "col": r["col"],
                    "current_split": r["split"],
                    "recommended_region_split": split,
                    "note": "preview_only; review row-band buffers before creating yolo_detection_v2_single_class",
                }
            )
    return out


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = collect_images(dataset_dir)
    all_areas = [b["area_px"] for row in rows for b in row["boxes"]]
    small_thr = percentile(all_areas, args.small_box_percentile)
    high_density_thr = percentile([row["box_count"] for row in rows], args.high_density_percentile)

    per_image = []
    split_totals: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        boxes = row["boxes"]
        small_count = sum(1 for b in boxes if b["area_px"] <= small_thr)
        item = {k: v for k, v in row.items() if k != "boxes"}
        item.update(
            {
                "small_box_count": small_count,
                "small_box_ratio": small_count / len(boxes) if boxes else 0.0,
                "is_high_density": int(row["box_count"] >= high_density_thr),
                "small_box_area_threshold_px": small_thr,
                "high_density_box_count_threshold": high_density_thr,
            }
        )
        per_image.append(item)
        st = split_totals[row["split"]]
        st["images"] += 1
        st["boxes"] += row["box_count"]
        st["class_0"] += row["class_0_count"]
        st["class_1"] += row["class_1_count"]
        st["other_class"] += row["other_class_count"]
        st["small_boxes"] += small_count
        st["high_density_images"] += item["is_high_density"]
        st["missing_labels"] += int(not row["label_exists"])
        st["label_error_images"] += int(bool(row["label_errors"]))

    split_summary = []
    for split in ("train", "val", "test"):
        st = split_totals[split]
        split_summary.append(
            {
                "split": split,
                "images": st["images"],
                "boxes": st["boxes"],
                "boxes_per_image": st["boxes"] / st["images"] if st["images"] else 0.0,
                "class_0_eucalyptus": st["class_0"],
                "class_1_eucalyptus_truncated": st["class_1"],
                "class_1_ratio": st["class_1"] / st["boxes"] if st["boxes"] else 0.0,
                "other_class": st["other_class"],
                "small_boxes": st["small_boxes"],
                "small_box_ratio": st["small_boxes"] / st["boxes"] if st["boxes"] else 0.0,
                "high_density_images": st["high_density_images"],
                "missing_labels": st["missing_labels"],
                "label_error_images": st["label_error_images"],
            }
        )

    leaks = leakage_pairs(rows, args.neighbor_distance)
    train_test_leaks = [r for r in leaks if {r["split_a"], r["split_b"]} == {"train", "test"}]
    sources = source_summary(rows)
    rec_split = recommended_split(rows)

    write_csv(out_dir / "yolo_v1_per_image_quality.csv", per_image)
    write_csv(out_dir / "yolo_v1_split_summary.csv", split_summary)
    write_csv(out_dir / "yolo_v1_source_split_summary.csv", sources)
    write_csv(out_dir / "yolo_v1_spatial_leakage_pairs.csv", leaks)
    write_csv(out_dir / "recommended_region_split_preview.csv", rec_split)

    total_boxes = sum(st["boxes"] for st in split_totals.values())
    total_images = len(rows)
    total_class_1 = sum(st["class_1"] for st in split_totals.values())
    total_small = sum(st["small_boxes"] for st in split_totals.values())
    mixed_sources = sum(1 for s in sources if s["spans_multiple_splits"])
    present_classes = set()
    for row in rows:
        for box in row["boxes"]:
            present_classes.add(box["class_id"])
    summary = [
        {
            "dataset": str(dataset_dir),
            "image_count": total_images,
            "box_count": total_boxes,
            "class_count": len(present_classes),
            "present_classes": ";".join(str(c) for c in sorted(present_classes)),
            "class_0_eucalyptus": sum(st["class_0"] for st in split_totals.values()),
            "class_1_eucalyptus_truncated": total_class_1,
            "class_1_ratio": total_class_1 / total_boxes if total_boxes else 0.0,
            "small_box_area_threshold_px": small_thr,
            "small_box_count": total_small,
            "small_box_ratio": total_small / total_boxes if total_boxes else 0.0,
            "high_density_box_count_threshold": high_density_thr,
            "source_group_count": len(sources),
            "source_groups_spanning_multiple_splits": mixed_sources,
            "neighbor_leakage_pair_count": len(leaks),
            "train_test_neighbor_leakage_pair_count": len(train_test_leaks),
            "risk_level": "high" if train_test_leaks else ("medium" if leaks or mixed_sources else "low"),
            "recommendation": "build yolo_detection_v2_single_class with source/region-blocked split; keep truncated as metadata, not YOLO class",
        }
    ]
    write_csv(out_dir / "yolo_dataset_quality_summary.csv", summary)

    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        "\n".join(
            [
                "# E15 YOLO 数据与划分质量检查报告",
                "",
                "## 结论",
                "",
                f"- 当前数据集：`{dataset_dir}`。",
                f"- 图像数：{total_images}，目标框数：{total_boxes}。",
                f"- 当前 YOLO 类别数：2，其中 `eucalyptus_truncated` 占比 {total_class_1 / total_boxes if total_boxes else 0.0:.4f}。",
                f"- 小框阈值：bbox area <= {small_thr:.1f} px，小框占比 {total_small / total_boxes if total_boxes else 0.0:.4f}。",
                f"- 高密度图像阈值：每图 bbox_count >= {high_density_thr:.1f}。",
                f"- 同源切片跨 split 的 source 数：{mixed_sources}/{len(sources)}。",
                f"- train/val/test 相邻网格泄漏风险对数：{len(leaks)}。",
                f"- train/test 直接相邻网格泄漏风险对数：{len(train_test_leaks)}。",
                "",
                f"当前 `{dataset_dir.name}` 的相邻网格跨 split 情况如上。train/test 直接相邻对越多，评估越可能偏乐观；如果 train/test 直接相邻为 0，则泛化评估会更可信。",
                "",
                "## 建议",
                "",
                "1. 重建 `yolo_detection_v2_single_class`，类别统一为 `0: eucalyptus`。",
                "2. `truncated`、`uncertain` 不作为 YOLO 类别，保留到错误分析表中。",
                "3. 采用 source/region-blocked split，而不是随机切片 split。",
                "4. val/test 与 train 之间最好留出至少一行或一列空间缓冲，减少相邻图块泄漏。",
                "5. 训练 YOLO26m/YOLO26m-OBB 前，先用 v2 数据集重新建立可信 baseline。",
                "",
                "## 输出文件",
                "",
                f"- `{out_dir / 'yolo_dataset_quality_summary.csv'}`",
                f"- `{out_dir / 'yolo_v1_split_summary.csv'}`",
                f"- `{out_dir / 'yolo_v1_source_split_summary.csv'}`",
                f"- `{out_dir / 'yolo_v1_spatial_leakage_pairs.csv'}`",
                f"- `{out_dir / 'recommended_region_split_preview.csv'}`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"summary: {out_dir / 'yolo_dataset_quality_summary.csv'}")
    print(f"report: {report_path}")
    print(f"neighbor_leakage_pair_count: {len(leaks)}")
    print(f"small_box_area_threshold_px: {small_thr:.1f}")


if __name__ == "__main__":
    main()
