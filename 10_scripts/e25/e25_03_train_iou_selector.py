#!/usr/bin/env python3
"""Train leakage-safe IoU regressors and analyze candidate ranking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


EXCLUDE = {
    "image_id", "image_path", "split", "bbox_id", "candidate_id", "candidate_type", "candidate_mask_path",
    "bbox_xyxy", "matched_gt_id", "matched_gt_iou_or_bbox_iou", "label_iou",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-table", default="05_metrics/E25_iou_aware_candidate_selection/candidate_table.csv")
    parser.add_argument("--model-dir", default="08_weights/checkpoints/E25_iou_aware_candidate_selection")
    parser.add_argument("--output-dir", default="05_metrics/E25_iou_aware_candidate_selection/selector")
    parser.add_argument("--random-state", type=int, default=2026)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def ranking_table(df: pd.DataFrame, pred_col: str, split: str, model_name: str) -> pd.DataFrame:
    rows = []
    for (image_id, bbox_id), group in df[df["split"] == split].groupby(["image_id", "bbox_id"]):
        selected = group.loc[group[pred_col].idxmax()]
        raw_rows = group[group["candidate_type"] == "raw_box"]
        raw = raw_rows.iloc[0] if len(raw_rows) else group.iloc[0]
        oracle = group.loc[group["label_iou"].idxmax()]
        rows.append({
            "model": model_name, "split": split, "image_id": image_id, "bbox_id": int(bbox_id),
            "selected_candidate_type": selected["candidate_type"],
            "selected_pred_iou": float(selected[pred_col]),
            "selected_true_iou": float(selected["label_iou"]),
            "raw_box_true_iou": float(raw["label_iou"]),
            "oracle_candidate_type": oracle["candidate_type"],
            "oracle_best_iou": float(oracle["label_iou"]),
            "gain_over_raw": float(selected["label_iou"] - raw["label_iou"]),
            "oracle_gain_over_raw": float(oracle["label_iou"] - raw["label_iou"]),
            "regret": float(oracle["label_iou"] - selected["label_iou"]),
            "is_small_box": float(selected["is_small_box"]),
            "is_high_density_region": float(selected["is_high_density_region"]),
            "matched_gt_id": int(selected["matched_gt_id"]),
        })
    return pd.DataFrame(rows)


def regression_metrics(df: pd.DataFrame, pred_col: str, split: str, model_name: str) -> dict:
    part = df[df["split"] == split]
    y, p = part["label_iou"].to_numpy(), part[pred_col].to_numpy()
    rank = ranking_table(df, pred_col, split, model_name)
    return {
        "model": model_name, "split": split, "MAE": mean_absolute_error(y, p),
        "RMSE": mean_squared_error(y, p) ** 0.5, "R2": r2_score(y, p),
        "mean_raw_iou": rank["raw_box_true_iou"].mean(),
        "mean_selected_iou": rank["selected_true_iou"].mean(),
        "mean_oracle_iou": rank["oracle_best_iou"].mean(),
        "mean_gain_over_raw": rank["gain_over_raw"].mean(),
        "mean_regret": rank["regret"].mean(),
        "improved_bbox_ratio": float((rank["gain_over_raw"] > 1e-9).mean()),
    }


def main() -> None:
    args = parse_args()
    model_dir, out_dir = Path(args.model_dir), Path(args.output_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    scored_path = out_dir / "candidate_table_scored.csv"
    if scored_path.exists() and not args.force:
        print(f"cached: {scored_path}")
        return
    df = pd.read_csv(args.candidate_table)
    feature_cols = [c for c in df.columns if c not in EXCLUDE and pd.api.types.is_numeric_dtype(df[c])]
    feature_cols = [c for c in feature_cols if c not in {"sam_stability_score", "mask_threshold_value"}]
    train, val = df[df["split"] == "train"], df[df["split"] == "val"]
    x_train = train[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y_train = train["label_iou"]
    models = {
        "random_forest": RandomForestRegressor(
            n_estimators=300, max_depth=18, min_samples_leaf=3, max_features=0.8,
            n_jobs=-1, random_state=args.random_state,
        ),
        "hgb": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=0.2,
            random_state=args.random_state,
        ),
    }
    metrics, ranks = [], []
    for name, model in models.items():
        model.fit(x_train, y_train)
        joblib.dump({"model": model, "features": feature_cols}, model_dir / f"iou_selector_{name}.pkl")
        pred_col = f"pred_iou_{name}"
        df[pred_col] = np.clip(model.predict(df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)), 0, 1)
        for split in ["val", "test"]:
            metrics.append(regression_metrics(df, pred_col, split, name))
            ranks.append(ranking_table(df, pred_col, split, name))

    metrics_df = pd.DataFrame(metrics)
    val_metrics = metrics_df[metrics_df["split"] == "val"]
    best_name = str(val_metrics.sort_values(["mean_selected_iou", "MAE"], ascending=[False, True]).iloc[0]["model"])
    df["pred_iou_selected_model"] = df[f"pred_iou_{best_name}"]
    all_ranks = pd.concat(ranks, ignore_index=True)
    selected_rank = pd.concat([
        ranking_table(df, "pred_iou_selected_model", "val", best_name),
        ranking_table(df, "pred_iou_selected_model", "test", best_name),
    ], ignore_index=True)
    df.to_csv(scored_path, index=False)
    metrics_df.to_csv(out_dir / "selector_regression_metrics.csv", index=False)
    all_ranks.to_csv(out_dir / "per_instance_selection_all_models.csv", index=False)
    selected_rank.to_csv(out_dir / "per_instance_selection.csv", index=False)
    if hasattr(models["random_forest"], "feature_importances_"):
        pd.DataFrame({"feature": feature_cols, "importance": models["random_forest"].feature_importances_}).sort_values("importance", ascending=False).to_csv(model_dir / "feature_importance.csv", index=False)
    (model_dir / "selected_model.json").write_text(json.dumps({
        "selected_model": best_name,
        "selection_rule": "highest validation mean_selected_iou, then lowest MAE",
        "train_rows": len(train), "val_rows": len(val), "test_rows": int((df["split"] == "test").sum()),
        "feature_count": len(feature_cols), "random_state": args.random_state,
    }, indent=2), encoding="utf-8")
    print(json.dumps({"selected_model": best_name, "metrics": str(out_dir / "selector_regression_metrics.csv")}, indent=2))


if __name__ == "__main__":
    main()
