#!/usr/bin/env python3
"""Postprocess SAM2 crown masks with eucalyptus-specific priors.

The script keeps the existing prediction directory contract used by the
experiments: masks/, polygons/, overlays/, raw_outputs/ and prediction_index.csv.
It does not modify the input prediction directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--input-pred", required=True)
    parser.add_argument("--output-pred", required=True)
    parser.add_argument("--image-dir", default="01_data/benchmark_v1/images")
    parser.add_argument("--mode", required=True, choices=[
        "morphology",
        "vegetation",
        "small_tree_classifier",
        "boundary_refine",
        "combined_morph_veg",
    ])
    parser.add_argument("--feature-log", required=True)
    parser.add_argument("--min-area", type=float, default=20.0)
    parser.add_argument("--max-aspect-ratio", type=float, default=5.0)
    parser.add_argument("--min-solidity", type=float, default=0.20)
    parser.add_argument("--min-circularity", type=float, default=0.05)
    parser.add_argument("--min-extent", type=float, default=0.10)
    parser.add_argument("--min-green-ratio", type=float, default=0.32)
    parser.add_argument("--min-exg-mean", type=float, default=-8.0)
    parser.add_argument("--max-shadow-ratio", type=float, default=0.86)
    parser.add_argument("--small-mask-area", type=float, default=1978.0)
    parser.add_argument("--small-box-area", type=float, default=2860.0)
    parser.add_argument("--density-radius", type=float, default=96.0)
    parser.add_argument("--closing-radius", type=int, default=3)
    parser.add_argument("--opening-radius", type=int, default=2)
    return parser.parse_args()


def read_index(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def find_image(image_dir: Path, image_id: str) -> Path | None:
    for ext in IMAGE_EXTS:
        path = image_dir / f"{image_id}{ext}"
        if path.exists():
            return path
    return None


def instance_ids(mask: np.ndarray) -> list[int]:
    return [int(v) for v in np.unique(mask) if int(v) != 0]


def mask_to_polygons(mask: np.ndarray) -> list[list[list[int]]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[list[int]]] = []
    for contour in contours:
        if len(contour) >= 3:
            approx = cv2.approxPolyDP(contour, epsilon=1.0, closed=True)
            if len(approx) >= 3:
                polygons.append(approx.reshape(-1, 2).astype(int).tolist())
    return polygons


def disk(radius: int) -> np.ndarray:
    radius = max(1, int(radius))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))


def geometry_features(instance: np.ndarray) -> dict[str, float]:
    ys, xs = np.where(instance)
    if len(xs) == 0:
        return {
            "mask_area": 0.0,
            "bbox_area": 0.0,
            "width": 0.0,
            "height": 0.0,
            "cx": math.nan,
            "cy": math.nan,
            "aspect_ratio": 0.0,
            "extent": 0.0,
            "perimeter": 0.0,
            "circularity": 0.0,
            "solidity": 0.0,
        }
    area = float(len(xs))
    width = float(xs.max() - xs.min() + 1)
    height = float(ys.max() - ys.min() + 1)
    bbox_area = width * height
    contours, _ = cv2.findContours(instance.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = sum(float(cv2.arcLength(c, True)) for c in contours)
    circularity = 4.0 * math.pi * area / (perimeter * perimeter) if perimeter > 0 else 0.0
    hull_area = 0.0
    if contours:
        points = np.vstack(contours)
        if len(points) >= 3:
            hull_area = float(cv2.contourArea(cv2.convexHull(points)))
    solidity = area / hull_area if hull_area > 0 else 1.0
    return {
        "mask_area": area,
        "bbox_area": bbox_area,
        "width": width,
        "height": height,
        "cx": float(xs.mean()),
        "cy": float(ys.mean()),
        "aspect_ratio": max(width / height, height / width) if width > 0 and height > 0 else 0.0,
        "extent": area / bbox_area if bbox_area > 0 else 0.0,
        "perimeter": perimeter,
        "circularity": circularity,
        "solidity": solidity,
    }


def vegetation_features(image: np.ndarray | None, instance: np.ndarray) -> dict[str, float]:
    if image is None or not instance.any():
        return {
            "r_mean": math.nan,
            "g_mean": math.nan,
            "b_mean": math.nan,
            "exg_mean": math.nan,
            "vari_mean": math.nan,
            "green_ratio": math.nan,
            "shadow_ratio": math.nan,
            "rgb_std": math.nan,
        }
    pixels = image[instance].astype(np.float32)
    r = pixels[:, 0]
    g = pixels[:, 1]
    b = pixels[:, 2]
    exg = 2.0 * g - r - b
    vari = (g - r) / np.maximum(g + r - b, 1.0)
    brightness = pixels.mean(axis=1)
    green_ratio = float(np.mean((g > r) & (g > b)))
    shadow_ratio = float(np.mean(brightness < 45.0))
    return {
        "r_mean": float(r.mean()),
        "g_mean": float(g.mean()),
        "b_mean": float(b.mean()),
        "exg_mean": float(exg.mean()),
        "vari_mean": float(np.clip(vari, -2, 2).mean()),
        "green_ratio": green_ratio,
        "shadow_ratio": shadow_ratio,
        "rgb_std": float(pixels.std()),
    }


def local_density(features: list[dict[str, float]], radius: float) -> list[int]:
    centers = np.array([[f["cx"], f["cy"]] for f in features], dtype=np.float32)
    if len(centers) == 0:
        return []
    densities = []
    for center in centers:
        d = np.sqrt(((centers - center) ** 2).sum(axis=1))
        densities.append(int(np.sum((d <= radius) & (d > 0))))
    return densities


def morphology_reasons(f: dict[str, float], args: argparse.Namespace) -> list[str]:
    reasons = []
    if f["mask_area"] < args.min_area:
        reasons.append("morph_area_too_small")
    if f["aspect_ratio"] > args.max_aspect_ratio:
        reasons.append("morph_aspect_ratio_too_high")
    if f["solidity"] < args.min_solidity:
        reasons.append("morph_solidity_too_low")
    if f["circularity"] < args.min_circularity and f["mask_area"] < args.small_mask_area:
        reasons.append("morph_small_low_circularity")
    if f["extent"] < args.min_extent:
        reasons.append("morph_extent_too_low")
    return reasons


def vegetation_reasons(f: dict[str, float], args: argparse.Namespace) -> list[str]:
    reasons = []
    exg = f.get("exg_mean", math.nan)
    green = f.get("green_ratio", math.nan)
    shadow = f.get("shadow_ratio", math.nan)
    area = f.get("mask_area", 0.0)
    if not math.isnan(exg) and not math.isnan(green):
        if exg < args.min_exg_mean and green < args.min_green_ratio:
            reasons.append("veg_low_exg_and_green_ratio")
    if not math.isnan(shadow) and shadow > args.max_shadow_ratio and area < args.small_mask_area:
        reasons.append("veg_small_shadow_dominated")
    return reasons


def small_tree_reasons(f: dict[str, float], args: argparse.Namespace) -> list[str]:
    is_small = f["mask_area"] <= args.small_mask_area or f["bbox_area"] <= args.small_box_area
    if not is_small:
        return []
    reasons = []
    exg = f.get("exg_mean", math.nan)
    green = f.get("green_ratio", math.nan)
    density = int(f.get("local_density", 0))
    weak_veg = (not math.isnan(exg) and exg < args.min_exg_mean) or (not math.isnan(green) and green < args.min_green_ratio)
    weak_shape = f["solidity"] < max(args.min_solidity, 0.28) or f["extent"] < max(args.min_extent, 0.16)
    very_tiny_bad = f["mask_area"] < 60 and (f["circularity"] < 0.12 or weak_veg)
    isolated_bad = density == 0 and weak_veg and weak_shape
    if very_tiny_bad:
        reasons.append("small_tree_tiny_bad_shape_or_veg")
    if isolated_bad:
        reasons.append("small_tree_isolated_weak_shape_veg")
    return reasons


def refine_instance(instance: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    refined = cv2.morphologyEx(instance.astype(np.uint8), cv2.MORPH_CLOSE, disk(args.closing_radius))
    refined = cv2.morphologyEx(refined, cv2.MORPH_OPEN, disk(args.opening_radius))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(refined, connectivity=8)
    if num <= 1:
        return refined.astype(bool)
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == keep


def save_overlay(image_path: Path | None, mask: np.ndarray, out_path: Path) -> None:
    if image_path and image_path.exists():
        base = Image.open(image_path).convert("RGB").convert("RGBA")
    else:
        base = Image.new("RGBA", (mask.shape[1], mask.shape[0]), (0, 0, 0, 255))
    rng = np.random.default_rng(20260616)
    for idx in instance_ids(mask):
        color = tuple(int(v) for v in rng.integers(40, 230, size=3)) + (95,)
        arr = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
        arr[mask == idx] = color
        base = Image.alpha_composite(base, Image.fromarray(arr))
    draw = ImageDraw.Draw(base, "RGBA")
    draw.text((6, 6), f"instances={len(instance_ids(mask))}", fill=(255, 255, 255, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base.convert("RGB").save(out_path)


def write_index(rows: list[dict[str, object]], output_pred: Path) -> None:
    fields = [
        "image_id",
        "image_path",
        "pred_mask_path",
        "pred_polygon_path",
        "overlay_path",
        "raw_output_path",
        "num_instances",
        "elapsed_sec_total",
    ]
    with (output_pred / "prediction_index.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    input_pred = Path(args.input_pred)
    output_pred = Path(args.output_pred)
    image_dir = Path(args.image_dir)
    for sub in ["masks", "polygons", "overlays", "raw_outputs"]:
        (output_pred / sub).mkdir(parents=True, exist_ok=True)

    rows = read_index(input_pred / "prediction_index.csv")
    feature_rows: list[dict[str, object]] = []
    index_rows: list[dict[str, object]] = []
    kept_total = 0
    removed_total = 0

    for row in rows:
        image_id = row["image_id"]
        pred_mask_path = Path(row["pred_mask_path"])
        if not pred_mask_path.exists():
            pred_mask_path = input_pred / "masks" / f"{image_id}.png"
        old_mask = np.array(Image.open(pred_mask_path))
        image_path = find_image(image_dir, image_id)
        rgb = None
        if image_path is not None:
            rgb = np.array(Image.open(image_path).convert("RGB"))

        ids = instance_ids(old_mask)
        per_instance = []
        for instance_id in ids:
            inst = old_mask == instance_id
            f = geometry_features(inst)
            f.update(vegetation_features(rgb, inst))
            f["instance_id"] = instance_id
            per_instance.append(f)
        for f, density in zip(per_instance, local_density(per_instance, args.density_radius)):
            f["local_density"] = density

        new_mask = np.zeros_like(old_mask, dtype=np.uint16)
        instances = []
        raw_items = []
        next_id = 1

        for f in per_instance:
            instance_id = int(f["instance_id"])
            inst = old_mask == instance_id
            reasons: list[str] = []
            refined = inst
            if args.mode in {"morphology", "combined_morph_veg"}:
                reasons.extend(morphology_reasons(f, args))
            if args.mode in {"vegetation", "combined_morph_veg"}:
                reasons.extend(vegetation_reasons(f, args))
            if args.mode == "small_tree_classifier":
                reasons.extend(small_tree_reasons(f, args))
            if args.mode == "boundary_refine":
                refined = refine_instance(inst, args)
                if refined.sum() < args.min_area:
                    reasons.append("refined_area_too_small")

            keep = len(reasons) == 0
            feature_row = {"experiment_id": args.experiment_id, "image_id": image_id, **f}
            feature_row["keep_or_remove"] = "keep" if keep else "remove"
            feature_row["remove_reason"] = ";".join(reasons)
            feature_rows.append(feature_row)
            raw_items.append({
                "old_instance_id": instance_id,
                "new_instance_id": next_id if keep else "",
                "keep": keep,
                "remove_reason": ";".join(reasons),
            })

            if keep:
                new_mask[refined] = next_id
                ys, xs = np.where(refined)
                if len(xs) > 0:
                    instances.append({
                        "instance_id": next_id,
                        "source_instance_id": instance_id,
                        "bbox": {
                            "x1": int(xs.min()),
                            "y1": int(ys.min()),
                            "x2": int(xs.max()),
                            "y2": int(ys.max()),
                            "w": int(xs.max() - xs.min() + 1),
                            "h": int(ys.max() - ys.min() + 1),
                        },
                        "polygons": mask_to_polygons(refined),
                    })
                    next_id += 1
                    kept_total += 1
                else:
                    removed_total += 1
            else:
                removed_total += 1

        mask_out = output_pred / "masks" / f"{image_id}.png"
        poly_out = output_pred / "polygons" / f"{image_id}.json"
        raw_out = output_pred / "raw_outputs" / f"{image_id}.json"
        overlay_out = output_pred / "overlays" / f"{image_id}.png"
        Image.fromarray(new_mask).save(mask_out)
        poly_out.write_text(json.dumps({"image_id": image_id, "instances": instances}, ensure_ascii=False, indent=2), encoding="utf-8")
        raw_out.write_text(
            json.dumps(
                {
                    "image_id": image_id,
                    "source_prediction_dir": str(input_pred),
                    "mode": args.mode,
                    "num_instances": len(instances),
                    "postprocess_info": raw_items,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        save_overlay(image_path, new_mask, overlay_out)
        index_rows.append({
            "image_id": image_id,
            "image_path": row.get("image_path", ""),
            "pred_mask_path": str(mask_out),
            "pred_polygon_path": str(poly_out),
            "overlay_path": str(overlay_out),
            "raw_output_path": str(raw_out),
            "num_instances": len(instances),
            "elapsed_sec_total": row.get("elapsed_sec_total", ""),
        })

    write_index(index_rows, output_pred)
    feature_path = Path(args.feature_log)
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    if feature_rows:
        fields = list(feature_rows[0].keys())
        with feature_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(feature_rows)
    print(json.dumps({
        "experiment_id": args.experiment_id,
        "mode": args.mode,
        "output_pred": str(output_pred),
        "kept": kept_total,
        "removed": removed_total,
        "feature_log": str(feature_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
