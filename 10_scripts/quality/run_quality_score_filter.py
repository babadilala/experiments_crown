#!/usr/bin/env python3
"""Train and apply a cross-fitted lightweight crown quality scorer.

This script is designed for E24. It uses image-level folds so every output
instance is scored by a model that was not trained on the same image.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]
FEATURE_COLUMNS = [
    "mask_area",
    "bbox_area",
    "width",
    "height",
    "aspect_ratio",
    "extent",
    "perimeter",
    "circularity",
    "solidity",
    "perimeter_area_ratio",
    "r_mean",
    "g_mean",
    "b_mean",
    "brightness_mean",
    "brightness_std",
    "rgb_std",
    "exg_mean",
    "exg_std",
    "vari_mean",
    "green_ratio",
    "shadow_ratio",
    "gray_std",
    "laplacian_mean",
    "edge_density",
    "local_density_64",
    "local_density_96",
    "local_density_128",
    "nearest_neighbor_dist",
    "border_distance",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", default="E24_quality_score_filter")
    parser.add_argument("--input-pred", default="04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12")
    parser.add_argument("--image-dir", default="01_data/benchmark_v1/images")
    parser.add_argument("--gt-mask-dir", default="01_data/benchmark_v1/gt_masks")
    parser.add_argument("--test-list", default="01_data/benchmark_v1/test_image_list.txt")
    parser.add_argument("--output-root", default="04_predictions/E24_quality_score_filter")
    parser.add_argument("--metrics-dir", default="05_metrics/E24_quality_score_filter")
    parser.add_argument("--weights-dir", default="08_weights/checkpoints/E24_quality_score_filter")
    parser.add_argument("--model", choices=["random_forest", "logistic"], default="random_forest")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--positive-iou", type=float, default=0.5)
    parser.add_argument("--negative-iou", type=float, default=0.1)
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.30, 0.40, 0.50, 0.60, 0.70])
    parser.add_argument("--random-state", type=int, default=2026)
    return parser.parse_args()


def read_ids(path: Path) -> list[str]:
    return [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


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


def pair_max_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[int, float]:
    pred_ids = instance_ids(pred_mask)
    gt_ids = instance_ids(gt_mask)
    if not pred_ids:
        return {}
    pred_area = {pid: int((pred_mask == pid).sum()) for pid in pred_ids}
    gt_area = {gid: int((gt_mask == gid).sum()) for gid in gt_ids}
    max_iou = {pid: 0.0 for pid in pred_ids}
    both = np.logical_and(pred_mask > 0, gt_mask > 0)
    if both.any() and gt_ids:
        pred_vals = pred_mask[both].astype(np.int64)
        gt_vals = gt_mask[both].astype(np.int64)
        base = int(max(gt_ids)) + 1
        keys, counts = np.unique(pred_vals * base + gt_vals, return_counts=True)
        for key, inter in zip(keys, counts):
            pid = int(key // base)
            gid = int(key % base)
            union = pred_area[pid] + gt_area[gid] - int(inter)
            iou = float(inter / union) if union else 0.0
            if iou > max_iou[pid]:
                max_iou[pid] = iou
    return max_iou


def geometry_features(instance: np.ndarray, image_shape: tuple[int, int]) -> dict[str, float]:
    h_img, w_img = image_shape
    ys, xs = np.where(instance)
    if len(xs) == 0:
        return {name: 0.0 for name in ["mask_area", "bbox_area", "width", "height", "aspect_ratio", "extent", "perimeter", "circularity", "solidity", "perimeter_area_ratio", "cx", "cy", "border_distance"]}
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
    cx = float(xs.mean())
    cy = float(ys.mean())
    border_distance = float(min(xs.min(), ys.min(), w_img - 1 - xs.max(), h_img - 1 - ys.max()))
    return {
        "mask_area": area,
        "bbox_area": bbox_area,
        "width": width,
        "height": height,
        "aspect_ratio": max(width / height, height / width) if width > 0 and height > 0 else 0.0,
        "extent": area / bbox_area if bbox_area > 0 else 0.0,
        "perimeter": perimeter,
        "circularity": circularity,
        "solidity": solidity,
        "perimeter_area_ratio": perimeter / area if area > 0 else 0.0,
        "cx": cx,
        "cy": cy,
        "border_distance": border_distance,
    }


def rgb_texture_features(image: np.ndarray, instance: np.ndarray) -> dict[str, float]:
    if not instance.any():
        return {name: 0.0 for name in ["r_mean", "g_mean", "b_mean", "brightness_mean", "brightness_std", "rgb_std", "exg_mean", "exg_std", "vari_mean", "green_ratio", "shadow_ratio", "gray_std", "laplacian_mean", "edge_density"]}
    pixels = image[instance].astype(np.float32)
    r, g, b = pixels[:, 0], pixels[:, 1], pixels[:, 2]
    brightness = pixels.mean(axis=1)
    exg = 2.0 * g - r - b
    vari = (g - r) / np.maximum(g + r - b, 1.0)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    edges = cv2.Canny(gray, 60, 140)
    return {
        "r_mean": float(r.mean()),
        "g_mean": float(g.mean()),
        "b_mean": float(b.mean()),
        "brightness_mean": float(brightness.mean()),
        "brightness_std": float(brightness.std()),
        "rgb_std": float(pixels.std()),
        "exg_mean": float(exg.mean()),
        "exg_std": float(exg.std()),
        "vari_mean": float(np.clip(vari, -2, 2).mean()),
        "green_ratio": float(np.mean((g > r) & (g > b))),
        "shadow_ratio": float(np.mean(brightness < 45.0)),
        "gray_std": float(gray[instance].std()),
        "laplacian_mean": float(lap[instance].mean()),
        "edge_density": float(np.mean(edges[instance] > 0)),
    }


def spatial_features(rows: list[dict[str, float]]) -> None:
    if not rows:
        return
    centers = np.array([[row["cx"], row["cy"]] for row in rows], dtype=np.float32)
    for idx, row in enumerate(rows):
        d = np.sqrt(((centers - centers[idx]) ** 2).sum(axis=1))
        d_nonself = d[d > 0]
        row["nearest_neighbor_dist"] = float(d_nonself.min()) if len(d_nonself) else 9999.0
        for radius in [64, 96, 128]:
            row[f"local_density_{radius}"] = int(np.sum((d <= radius) & (d > 0)))


def mask_to_polygons(mask: np.ndarray) -> list[list[list[int]]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[list[int]]] = []
    for contour in contours:
        if len(contour) >= 3:
            approx = cv2.approxPolyDP(contour, 1.0, True)
            if len(approx) >= 3:
                polygons.append(approx.reshape(-1, 2).astype(int).tolist())
    return polygons


def save_overlay(image_path: Path | None, instance_mask: np.ndarray, out_path: Path) -> None:
    if image_path and image_path.exists():
        overlay = Image.open(image_path).convert("RGB").convert("RGBA")
    else:
        overlay = Image.new("RGBA", (instance_mask.shape[1], instance_mask.shape[0]), (0, 0, 0, 255))
    rng = np.random.default_rng(2026)
    for idx in instance_ids(instance_mask):
        color = tuple(int(v) for v in rng.integers(40, 230, size=3)) + (95,)
        arr = np.zeros((instance_mask.shape[0], instance_mask.shape[1], 4), dtype=np.uint8)
        arr[instance_mask == idx] = color
        overlay = Image.alpha_composite(overlay, Image.fromarray(arr))
    draw = ImageDraw.Draw(overlay, "RGBA")
    draw.text((6, 6), f"kept={len(instance_ids(instance_mask))}", fill=(255, 255, 255, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    overlay.convert("RGB").save(out_path)


def build_feature_table(args: argparse.Namespace) -> pd.DataFrame:
    input_pred = Path(args.input_pred)
    image_dir = Path(args.image_dir)
    gt_dir = Path(args.gt_mask_dir)
    index_by_id = {row["image_id"]: row for row in read_index(input_pred / "prediction_index.csv")}
    test_ids = read_ids(Path(args.test_list))
    all_rows: list[dict[str, float | str | int]] = []
    for image_id in test_ids:
        row = index_by_id.get(image_id)
        if row is None:
            continue
        pred_path = Path(row["pred_mask_path"])
        if not pred_path.exists():
            pred_path = input_pred / "masks" / f"{image_id}.png"
        gt_path = gt_dir / f"{image_id}.png"
        image_path = find_image(image_dir, image_id)
        if not pred_path.exists() or not gt_path.exists() or image_path is None:
            continue
        pred = np.array(Image.open(pred_path))
        gt = np.array(Image.open(gt_path))
        image = np.array(Image.open(image_path).convert("RGB"))
        max_iou = pair_max_iou(pred, gt)
        image_rows = []
        for pred_id in instance_ids(pred):
            inst = pred == pred_id
            feat = geometry_features(inst, pred.shape)
            feat.update(rgb_texture_features(image, inst))
            feat.update({
                "image_id": image_id,
                "instance_id": pred_id,
                "max_iou": float(max_iou.get(pred_id, 0.0)),
            })
            if feat["max_iou"] >= args.positive_iou:
                feat["auto_label"] = 1
                feat["label_type"] = "positive"
            elif feat["max_iou"] < args.negative_iou:
                feat["auto_label"] = 0
                feat["label_type"] = "negative"
            else:
                feat["auto_label"] = -1
                feat["label_type"] = "uncertain"
            image_rows.append(feat)
        spatial_features(image_rows)
        all_rows.extend(image_rows)
    return pd.DataFrame(all_rows)


def assign_folds(df: pd.DataFrame, n_folds: int, random_state: int) -> pd.DataFrame:
    image_ids = sorted(df["image_id"].unique())
    rng = np.random.default_rng(random_state)
    rng.shuffle(image_ids)
    fold_map = {image_id: idx % n_folds for idx, image_id in enumerate(image_ids)}
    df = df.copy()
    df["fold"] = df["image_id"].map(fold_map)
    return df


def make_model(model_name: str, random_state: int):
    if model_name == "logistic":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
        )
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=8,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=random_state,
    )


def cross_fit_scores(df: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, list[object], pd.DataFrame]:
    trainable = df[df["auto_label"].isin([0, 1])].copy()
    scored = df.copy()
    scored["quality_score"] = np.nan
    metrics = []
    models = []
    for fold in sorted(scored["fold"].dropna().unique()):
        train = trainable[trainable["fold"] != fold]
        valid = trainable[trainable["fold"] == fold]
        if train.empty or valid.empty or train["auto_label"].nunique() < 2:
            continue
        model = make_model(args.model, args.random_state + int(fold))
        model.fit(train[FEATURE_COLUMNS].fillna(0.0), train["auto_label"].astype(int))
        fold_mask = scored["fold"] == fold
        prob = model.predict_proba(scored.loc[fold_mask, FEATURE_COLUMNS].fillna(0.0))[:, 1]
        scored.loc[fold_mask, "quality_score"] = prob
        pred = (model.predict_proba(valid[FEATURE_COLUMNS].fillna(0.0))[:, 1] >= 0.5).astype(int)
        y = valid["auto_label"].astype(int).to_numpy()
        metrics.append({
            "fold": int(fold),
            "train_instances": int(len(train)),
            "valid_instances": int(len(valid)),
            "valid_positive": int(y.sum()),
            "valid_negative": int((y == 0).sum()),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0),
            "ROC_AUC": roc_auc_score(y, model.predict_proba(valid[FEATURE_COLUMNS].fillna(0.0))[:, 1]) if len(np.unique(y)) > 1 else np.nan,
            "AP": average_precision_score(y, model.predict_proba(valid[FEATURE_COLUMNS].fillna(0.0))[:, 1]) if len(np.unique(y)) > 1 else np.nan,
        })
        models.append((int(fold), model))
    return scored, models, pd.DataFrame(metrics)


def save_predictions_for_threshold(scored: pd.DataFrame, args: argparse.Namespace, threshold: float) -> dict[str, object]:
    input_pred = Path(args.input_pred)
    out_dir = Path(args.output_root) / f"E24_B_rf_thr{int(threshold * 100):03d}"
    image_dir = Path(args.image_dir)
    for sub in ["masks", "polygons", "overlays", "raw_outputs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    rows = read_index(input_pred / "prediction_index.csv")
    score_lookup = {(r.image_id, int(r.instance_id)): float(r.quality_score) for r in scored.itertuples() if not math.isnan(float(r.quality_score))}
    index_rows = []
    removed = kept = 0
    for row in rows:
        image_id = row["image_id"]
        pred_path = Path(row["pred_mask_path"])
        if not pred_path.exists():
            pred_path = input_pred / "masks" / f"{image_id}.png"
        old = np.array(Image.open(pred_path))
        new = np.zeros_like(old, dtype=np.uint16)
        instances = []
        raw_items = []
        next_id = 1
        for pred_id in instance_ids(old):
            score = score_lookup.get((image_id, pred_id), 1.0)
            keep = score >= threshold
            raw_items.append({
                "old_instance_id": pred_id,
                "new_instance_id": next_id if keep else "",
                "quality_score": score,
                "keep": keep,
                "threshold": threshold,
            })
            inst = old == pred_id
            if keep:
                new[inst] = next_id
                ys, xs = np.where(inst)
                instances.append({
                    "instance_id": next_id,
                    "source_instance_id": pred_id,
                    "quality_score": round(score, 6),
                    "bbox": {
                        "x1": int(xs.min()),
                        "y1": int(ys.min()),
                        "x2": int(xs.max()),
                        "y2": int(ys.max()),
                        "w": int(xs.max() - xs.min() + 1),
                        "h": int(ys.max() - ys.min() + 1),
                    },
                    "polygons": mask_to_polygons(inst),
                })
                next_id += 1
                kept += 1
            else:
                removed += 1
        mask_out = out_dir / "masks" / f"{image_id}.png"
        poly_out = out_dir / "polygons" / f"{image_id}.json"
        raw_out = out_dir / "raw_outputs" / f"{image_id}.json"
        overlay_out = out_dir / "overlays" / f"{image_id}.png"
        Image.fromarray(new).save(mask_out)
        poly_out.write_text(json.dumps({"image_id": image_id, "instances": instances}, ensure_ascii=False, indent=2), encoding="utf-8")
        raw_out.write_text(json.dumps({"image_id": image_id, "threshold": threshold, "items": raw_items}, ensure_ascii=False, indent=2), encoding="utf-8")
        save_overlay(find_image(image_dir, image_id), new, overlay_out)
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
    with (out_dir / "prediction_index.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["image_id", "image_path", "pred_mask_path", "pred_polygon_path", "overlay_path", "raw_output_path", "num_instances", "elapsed_sec_total"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(index_rows)
    return {"threshold": threshold, "prediction_dir": str(out_dir), "kept": kept, "removed": removed}


def main() -> None:
    args = parse_args()
    metrics_dir = Path(args.metrics_dir)
    weights_dir = Path(args.weights_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    df = build_feature_table(args)
    df = assign_folds(df, args.n_folds, args.random_state)
    scored, models, fold_metrics = cross_fit_scores(df, args)
    scored.to_csv(metrics_dir / "E24_quality_features_scored.csv", index=False)
    fold_metrics.to_csv(metrics_dir / "E24_quality_model_fold_metrics.csv", index=False)
    joblib.dump({"models": models, "features": FEATURE_COLUMNS, "args": vars(args)}, weights_dir / "E24_crossfit_quality_scorer.pkl")

    if args.model == "random_forest" and models:
        imps = []
        for fold, model in models:
            for name, val in zip(FEATURE_COLUMNS, model.feature_importances_):
                imps.append({"fold": fold, "feature": name, "importance": float(val)})
        imp_df = pd.DataFrame(imps).groupby("feature", as_index=False)["importance"].mean().sort_values("importance", ascending=False)
        imp_df.to_csv(metrics_dir / "E24_quality_feature_importance.csv", index=False)

    rows = [save_predictions_for_threshold(scored, args, threshold) for threshold in args.thresholds]
    pd.DataFrame(rows).to_csv(metrics_dir / "E24_quality_threshold_outputs.csv", index=False)
    label_counts = scored["label_type"].value_counts().to_dict()
    print(json.dumps({
        "features": str(metrics_dir / "E24_quality_features_scored.csv"),
        "fold_metrics": str(metrics_dir / "E24_quality_model_fold_metrics.csv"),
        "threshold_outputs": rows,
        "label_counts": label_counts,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
