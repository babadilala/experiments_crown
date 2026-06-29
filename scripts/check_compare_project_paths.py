#!/usr/bin/env python3
"""Scan paths needed for journal comparison experiments.

The script is read-only except for writing one path report. It recognizes the
existing experiments_crown layout and the newly requested comparison layout.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
ANNOT_EXTS = {".json", ".geojson"}


@dataclass
class PathHit:
    path: Path
    count: int
    note: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default="/home/yongjian/treedeeplearning/jiajiang/experiment/experiments_crown",
        help="Project root directory.",
    )
    parser.add_argument(
        "--report",
        default="results/logs/path_check_report.txt",
        help="Output report path. Relative paths are resolved under --root.",
    )
    parser.add_argument("--max-list", type=int, default=20, help="Maximum entries to list per section.")
    return parser.parse_args()


def count_files(path: Path, suffixes: set[str] | None = None) -> int:
    if not path.exists() or not path.is_dir():
        return 0
    if suffixes is None:
        return sum(1 for p in path.iterdir() if p.is_file())
    return sum(1 for p in path.iterdir() if p.is_file() and p.suffix.lower() in suffixes)


def has_files(path: Path, suffixes: set[str] | None = None) -> bool:
    return count_files(path, suffixes) > 0


def rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def hit(path: Path, suffixes: set[str] | None = None, note: str = "") -> PathHit | None:
    count = count_files(path, suffixes)
    if count <= 0:
        return None
    return PathHit(path=path, count=count, note=note)


def collect_existing(root: Path, candidates: list[tuple[str, set[str] | None, str]]) -> list[PathHit]:
    hits: list[PathHit] = []
    for item, suffixes, note in candidates:
        path = root / item
        one = hit(path, suffixes, note)
        if one:
            hits.append(one)
    return hits


def collect_recursive(
    root: Path,
    name_keywords: tuple[str, ...],
    suffixes: set[str] | None,
    required_child: str | None = None,
    max_depth_hint: int = 5,
) -> list[PathHit]:
    hits: list[PathHit] = []
    root_depth = len(root.resolve().parts)
    for path in root.rglob("*"):
        if not path.is_dir():
            continue
        if len(path.resolve().parts) - root_depth > max_depth_hint:
            continue
        low = str(path).lower()
        if not any(keyword.lower() in low for keyword in name_keywords):
            continue
        target = path / required_child if required_child else path
        one = hit(target, suffixes)
        if one:
            hits.append(one)
    return dedupe_hits(hits)


def dedupe_hits(hits: list[PathHit]) -> list[PathHit]:
    seen: set[Path] = set()
    out: list[PathHit] = []
    for item in sorted(hits, key=lambda x: str(x.path)):
        key = item.path.resolve()
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def split_files(root: Path) -> dict[str, list[Path]]:
    patterns = {
        "train": ["split_train.txt", "*train*.txt"],
        "val": ["split_val.txt", "*val*.txt", "*valid*.txt"],
        "test": ["split_test.txt", "test_image_list.txt", "*test*.txt"],
    }
    found: dict[str, list[Path]] = {k: [] for k in patterns}
    search_roots = [root / "01_data", root / "datasets"]
    for split, pats in patterns.items():
        for base in search_roots:
            if not base.exists():
                continue
            for pat in pats:
                for path in base.rglob(pat):
                    if path.is_file():
                        found[split].append(path)
        found[split] = sorted(set(found[split]))
    return found


def read_split_count(path: Path) -> int:
    try:
        return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    except UnicodeDecodeError:
        return sum(1 for line in path.read_text(errors="ignore").splitlines() if line.strip())


def section(title: str, lines: list[str]) -> str:
    body = "\n".join(lines) if lines else "- 未找到"
    return f"\n## {title}\n{body}\n"


def format_hits(hits: list[PathHit], root: Path, max_list: int) -> list[str]:
    if not hits:
        return []
    lines = []
    for item in hits[:max_list]:
        suffix = f" | {item.note}" if item.note else ""
        lines.append(f"- {rel(item.path, root)} | files={item.count}{suffix}")
    if len(hits) > max_list:
        lines.append(f"- ... 另有 {len(hits) - max_list} 个候选路径")
    return lines


def main() -> None:
    args = parse_args()
    root = Path(args.root).expanduser().resolve()
    report_path = Path(args.report)
    if not report_path.is_absolute():
        report_path = root / report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)

    if not root.exists():
        raise FileNotFoundError(f"Project root does not exist: {root}")

    train_image_hits = collect_existing(
        root,
        [
            ("01_data/yolo_detection_v2_single_class/images/train", IMAGE_EXTS, "YOLO v2 single-class train images"),
            ("01_data/yolo_detection_v1/images/train", IMAGE_EXTS, "YOLO v1 train images"),
            ("datasets/images/train", IMAGE_EXTS, "comparison train images"),
        ],
    )
    val_image_hits = collect_existing(
        root,
        [
            ("01_data/yolo_detection_v2_single_class/images/val", IMAGE_EXTS, "YOLO v2 single-class val images"),
            ("01_data/yolo_detection_v1/images/val", IMAGE_EXTS, "YOLO v1 val images"),
            ("datasets/images/val", IMAGE_EXTS, "comparison val images"),
        ],
    )
    test_image_hits = collect_existing(
        root,
        [
            ("01_data/yolo_detection_v2_single_class/images/test", IMAGE_EXTS, "YOLO v2 single-class test images"),
            ("01_data/yolo_detection_v1/images/test", IMAGE_EXTS, "YOLO v1 test images"),
            ("01_data/benchmark_v1/images", IMAGE_EXTS, "fixed benchmark_v1 test/evaluation images"),
            ("datasets/images/test", IMAGE_EXTS, "comparison test images"),
        ],
    )

    gt_hits = collect_existing(
        root,
        [
            ("01_data/benchmark_v1/gt_polygons", ANNOT_EXTS, "benchmark_v1 polygon GT"),
            ("01_data/benchmark_v1/gt_masks", {".png", ".tif", ".tiff"}, "benchmark_v1 instance mask GT"),
            ("01_data/raw/annotations", ANNOT_EXTS, "raw Labelme annotations"),
            ("datasets/annotations", ANNOT_EXTS, "comparison annotations"),
        ],
    )
    gt_hits.extend(collect_recursive(root, ("coco", "annotation", "annotations"), ANNOT_EXTS, max_depth_hint=4))
    gt_hits = dedupe_hits(gt_hits)

    yolo_box_hits = collect_existing(
        root,
        [
            ("04_predictions/E10_B_conf020_iou070_yolo/bboxes", ANNOT_EXTS, "E10 best YOLO boxes"),
            ("04_predictions/E10_C_conf015_iou070_yolo/bboxes", ANNOT_EXTS, "E10 low-conf YOLO boxes"),
            ("04_predictions/E16_yolo26m_single_class_training/E16_B_yolo26m_single_class_512_pretrained/bboxes", ANNOT_EXTS, "E16_B YOLO26m boxes"),
            ("04_predictions/E17_e16_yolo26m_final_pipeline/E17_A_e16_yolo26m_conf020_yolo/bboxes", ANNOT_EXTS, "E17 E16_B conf020 boxes"),
            ("predictions/yolo_boxes/bboxes", ANNOT_EXTS, "comparison YOLO boxes"),
        ],
    )
    yolo_box_hits.extend(collect_recursive(root / "04_predictions", ("yolo",), ANNOT_EXTS, required_child="bboxes", max_depth_hint=4) if (root / "04_predictions").exists() else [])
    yolo_box_hits = dedupe_hits(yolo_box_hits)

    sam2_hits = collect_existing(
        root,
        [
            ("04_predictions/E10_B_conf020_iou070/masks", {".png", ".tif", ".tiff"}, "E10_B YOLO raw box + SAM2 masks"),
            ("04_predictions/E13_combined_best_strategy/E13_A_best_E10_only", None, "E13_A source/reuse record"),
            ("04_predictions/E17_e16_yolo26m_final_pipeline/E17_A_e16_yolo26m_conf020_sam2/masks", {".png", ".tif", ".tiff"}, "E17_A E16_B + SAM2 masks"),
            ("predictions/sam2_box/masks", {".png", ".tif", ".tiff"}, "comparison SAM2 box masks"),
        ],
    )
    sam2_hits.extend(collect_recursive(root / "04_predictions", ("sam2", "conf020", "raw_box"), {".png", ".tif", ".tiff"}, required_child="masks", max_depth_hint=4) if (root / "04_predictions").exists() else [])
    sam2_hits = dedupe_hits(sam2_hits)

    ours_hits = collect_existing(
        root,
        [
            ("04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12/masks", {".png", ".tif", ".tiff"}, "current best Ours E13_D masks"),
            ("04_predictions/E17_e16_yolo26m_final_pipeline/E17_C_e16_yolo26m_plus_E12_E11_sam2/masks", {".png", ".tif", ".tiff"}, "E17 high-recall detector final chain masks"),
            ("predictions/ours/masks", {".png", ".tif", ".tiff"}, "comparison Ours masks"),
        ],
    )

    splits = split_files(root)
    split_lines = []
    for split, paths in splits.items():
        if not paths:
            split_lines.append(f"- {split}: 未找到")
        else:
            for path in paths[: args.max_list]:
                split_lines.append(f"- {split}: {rel(path, root)} | entries={read_split_count(path)}")
            if len(paths) > args.max_list:
                split_lines.append(f"- {split}: ... 另有 {len(paths) - args.max_list} 个文件")

    required_checks = {
        "训练图像": bool(train_image_hits),
        "验证图像": bool(val_image_hits),
        "测试图像": bool(test_image_hits),
        "GT polygon/mask": bool(gt_hits),
        "YOLO 检测框结果": bool(yolo_box_hits),
        "SAM2 box 结果": bool(sam2_hits),
        "Ours/Full 方法结果": bool(ours_hits),
        "train/val/test 划分": all(bool(splits[k]) for k in ("train", "val", "test")),
    }
    missing = [name for name, ok in required_checks.items() if not ok]

    preferred_yolo_boxes = root / "04_predictions/E10_B_conf020_iou070_yolo/bboxes"
    preferred_sam2_masks = root / "04_predictions/E10_B_conf020_iou070/masks"
    preferred_ours_masks = root / "04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12/masks"

    recommended = {
        "project_root": root,
        "benchmark_images": root / "01_data/benchmark_v1/images",
        "gt_polygons": root / "01_data/benchmark_v1/gt_polygons",
        "gt_masks": root / "01_data/benchmark_v1/gt_masks",
        "test_list": root / "01_data/benchmark_v1/test_image_list.txt",
        "train_images": train_image_hits[0].path if train_image_hits else root / "datasets/images/train",
        "val_images": val_image_hits[0].path if val_image_hits else root / "datasets/images/val",
        "test_images": root / "01_data/benchmark_v1/images",
        "yolo_boxes": preferred_yolo_boxes if has_files(preferred_yolo_boxes, ANNOT_EXTS) else (yolo_box_hits[0].path if yolo_box_hits else root / "predictions/yolo_boxes/bboxes"),
        "sam2_box_masks": preferred_sam2_masks if has_files(preferred_sam2_masks, {".png", ".tif", ".tiff"}) else (sam2_hits[0].path if sam2_hits else root / "predictions/sam2_box/masks"),
        "ours_masks": preferred_ours_masks if has_files(preferred_ours_masks, {".png", ".tif", ".tiff"}) else (ours_hits[0].path if ours_hits else root / "predictions/ours/masks"),
        "compare_scripts": root / "scripts",
        "compare_configs": root / "configs",
        "compare_predictions": root / "predictions",
        "compare_results": root / "results",
    }
    recommended_lines = [f"- {key}: {rel(value, root)}" for key, value in recommended.items()]

    lines: list[str] = []
    lines.append("# 对比实验路径检查报告")
    lines.append("")
    lines.append(f"- project_root: {root}")
    lines.append(f"- report_path: {report_path}")
    lines.append("- note: 本脚本只扫描路径并写入本报告，不移动、不删除、不覆盖已有实验结果。")
    lines.append(section("1. 找到的训练图像路径", format_hits(train_image_hits, root, args.max_list)))
    lines.append(section("2. 找到的验证图像路径", format_hits(val_image_hits, root, args.max_list)))
    lines.append(section("3. 找到的测试图像路径", format_hits(test_image_hits, root, args.max_list)))
    lines.append(section("4. 找到的GT标注路径", format_hits(gt_hits, root, args.max_list)))
    lines.append(section("5. 找到的YOLO框路径", format_hits(yolo_box_hits, root, args.max_list)))
    lines.append(section("6. 找到的SAM2结果路径", format_hits(sam2_hits, root, args.max_list)))
    lines.append(section("7. 找到的Ours结果路径", format_hits(ours_hits, root, args.max_list)))
    lines.append(section("8. 找到的train/val/test划分", split_lines))
    lines.append(section("9. 缺失的必要文件", [f"- {name}" for name in missing] if missing else ["- 无明显缺失，已具备启动对比实验的基础路径。"]))
    lines.append(section("10. 推荐写入配置文件的路径", recommended_lines))

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] path report saved: {report_path}")
    if missing:
        print("[WARN] missing required items:")
        for name in missing:
            print(f"  - {name}")
    else:
        print("[OK] all required comparison path groups found.")


if __name__ == "__main__":
    main()
