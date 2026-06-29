#!/usr/bin/env python3
"""Train E26 groupwise delta, pairwise, expert and safe-gating selectors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


EXCLUDE = {
    "image_id", "image_path", "split", "bbox_id", "candidate_id", "candidate_type", "candidate_mask_path",
    "bbox_xyxy", "matched_gt_id", "matched_gt_iou_or_bbox_iou", "label_iou",
    "sam_stability_score", "mask_threshold_value",
}
DIFF_BASE = [
    "sam_pred_iou", "mask_area", "mask_bbox_area_ratio", "mask_aspect_ratio", "mask_perimeter",
    "mask_circularity", "mask_compactness", "mask_solidity", "extent", "holes_area_ratio",
    "ExG_mean", "ExG_std", "VARI_mean", "green_ratio", "shadow_ratio",
    "boundary_gradient_mean", "boundary_gradient_std", "inside_outside_color_diff",
    "inside_outside_ExG_diff", "edge_density_on_boundary",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-table", default="05_metrics/E25_iou_aware_candidate_selection/candidate_table.csv")
    parser.add_argument("--output-dir", default="05_metrics/E26_safe_groupwise_candidate_ranking/selector")
    parser.add_argument("--model-dir", default="08_weights/checkpoints/E26_safe_groupwise_candidate_ranking")
    parser.add_argument("--random-state", type=int, default=2026)
    parser.add_argument("--limit-groups", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def add_relative_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    raw = df[df.candidate_type == "raw_box"].set_index(["image_id", "bbox_id"])
    raw_iou = raw.label_iou.rename("raw_box_true_iou")
    df = df.join(raw_iou, on=["image_id", "bbox_id"])
    df["target_delta_iou"] = df.label_iou - df.raw_box_true_iou
    for col in DIFF_BASE:
        if col in df.columns:
            raw_col = raw[col].rename(f"raw_{col}")
            df = df.join(raw_col, on=["image_id", "bbox_id"])
            df[f"diff_{col}"] = df[col] - df[f"raw_{col}"]
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = EXCLUDE | {"raw_box_true_iou", "target_delta_iou"}
    return [c for c in df.columns if c not in excluded and pd.api.types.is_numeric_dtype(df[c]) and not c.startswith("raw_")]


def matrix(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    return df[features].replace([np.inf, -np.inf], np.nan).fillna(0.0)


def ranking(df: pd.DataFrame, score_col: str, method: str, split: str, gate_delta: float | None = None, gate_margin: float | None = None) -> pd.DataFrame:
    rows = []
    for (image_id, bbox_id), group in df[df.split == split].groupby(["image_id", "bbox_id"]):
        ordered = group.sort_values(score_col, ascending=False)
        best, second = ordered.iloc[0], ordered.iloc[1]
        raw = group[group.candidate_type == "raw_box"].iloc[0]
        use_best = True
        if gate_delta is not None:
            use_best = best.candidate_type != "raw_box" and float(best[score_col]) >= gate_delta and float(best[score_col] - second[score_col]) >= float(gate_margin or 0.0)
        selected = best if use_best else raw
        oracle = group.loc[group.label_iou.idxmax()]
        rows.append({
            "method": method, "split": split, "image_id": image_id, "bbox_id": int(bbox_id),
            "selected_candidate_type": selected.candidate_type, "selected_candidate_id": int(selected.candidate_id),
            "selected_score": float(selected[score_col]), "selected_true_iou": float(selected.label_iou),
            "raw_box_true_iou": float(raw.label_iou), "oracle_best_iou": float(oracle.label_iou),
            "oracle_candidate_type": oracle.candidate_type,
            "gain_over_raw": float(selected.label_iou - raw.label_iou),
            "regret": float(oracle.label_iou - selected.label_iou),
            "replaced_raw": int(selected.candidate_type != "raw_box"),
            "is_small_box": float(selected.is_small_box),
            "is_high_density_region": float(selected.is_high_density_region),
            "matched_gt_id": int(selected.matched_gt_id),
            "gate_delta": gate_delta if gate_delta is not None else "",
            "gate_margin": gate_margin if gate_margin is not None else "",
        })
    return pd.DataFrame(rows)


def rank_summary(rank: pd.DataFrame) -> dict:
    return {
        "count": len(rank), "mean_raw_iou": rank.raw_box_true_iou.mean(),
        "mean_selected_iou": rank.selected_true_iou.mean(), "mean_oracle_iou": rank.oracle_best_iou.mean(),
        "mean_gain": rank.gain_over_raw.mean(), "mean_regret": rank.regret.mean(),
        "improved_ratio": (rank.gain_over_raw > 1e-9).mean(), "replacement_ratio": rank.replaced_raw.mean(),
    }


def make_pairs(train: pd.DataFrame, features: list[str], random_state: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    rng = np.random.default_rng(random_state)
    for _, group in train.groupby(["image_id", "bbox_id"]):
        values = matrix(group, features).to_numpy(dtype=np.float32)
        labels = group.label_iou.to_numpy()
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                diff = labels[i] - labels[j]
                if abs(diff) < 1e-5:
                    continue
                x = values[i] - values[j]
                y = int(diff > 0)
                if rng.random() < 0.5:
                    xs.append(x); ys.append(y)
                else:
                    xs.append(-x); ys.append(1 - y)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int8)


def pairwise_scores(df: pd.DataFrame, model, features: list[str]) -> np.ndarray:
    scores = np.zeros(len(df), dtype=np.float32)
    positions = {index: pos for pos, index in enumerate(df.index)}
    pair_diffs, pair_refs = [], []
    for _, group in df.groupby(["image_id", "bbox_id"]):
        x = matrix(group, features).to_numpy(dtype=np.float32)
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                pair_diffs.append(x[i] - x[j])
                pair_refs.append((positions[group.index[i]], positions[group.index[j]], len(group)))
    probabilities = model.predict_proba(np.asarray(pair_diffs, dtype=np.float32))[:, 1]
    for prob, (i, j, group_size) in zip(probabilities, pair_refs):
        scores[i] += float(prob) / max(1, group_size - 1)
        scores[j] += float(1.0 - prob) / max(1, group_size - 1)
    return scores


def expert_key(row) -> str:
    return f"{'small' if row.is_small_box > 0 else 'large'}_{'dense' if row.is_high_density_region > 0 else 'sparse'}"


def main() -> None:
    args = parse_args(); out = Path(args.output_dir); model_dir = Path(args.model_dir)
    out.mkdir(parents=True, exist_ok=True); model_dir.mkdir(parents=True, exist_ok=True)
    scored_path = out / "candidate_table_e26_scored.csv"
    if scored_path.exists() and not args.force:
        print(f"cached: {scored_path}"); return
    df = add_relative_features(pd.read_csv(args.candidate_table))
    if args.limit_groups > 0:
        keep = []
        for split in ["train", "val", "test"]:
            groups = df[df.split == split][["image_id", "bbox_id"]].drop_duplicates().head(args.limit_groups)
            keep.append(df.merge(groups, on=["image_id", "bbox_id"], how="inner"))
        df = pd.concat(keep, ignore_index=True)
    features = feature_columns(df)
    train = df[df.split == "train"]

    delta_models = {
        "delta_rf": RandomForestRegressor(n_estimators=250, max_depth=16, min_samples_leaf=3, max_features=0.8, n_jobs=-1, random_state=args.random_state),
        "delta_hgb": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=0.3, random_state=args.random_state),
    }
    regression_rows = []
    for name, model in delta_models.items():
        model.fit(matrix(train, features), train.target_delta_iou)
        df[f"score_{name}"] = model.predict(matrix(df, features))
        joblib.dump({"model": model, "features": features}, model_dir / f"{name}.pkl")
        for split in ["val", "test"]:
            part = df[df.split == split]
            pred = part[f"score_{name}"]
            regression_rows.append({"model": name, "split": split, "MAE_delta": mean_absolute_error(part.target_delta_iou, pred), "RMSE_delta": mean_squared_error(part.target_delta_iou, pred) ** 0.5, "R2_delta": r2_score(part.target_delta_iou, pred), **rank_summary(ranking(df, f"score_{name}", name, split))})

    pair_x, pair_y = make_pairs(train, features, args.random_state)
    pair_model = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=0.3, random_state=args.random_state)
    pair_model.fit(pair_x, pair_y)
    joblib.dump({"model": pair_model, "features": features}, model_dir / "pairwise_hgb.pkl")
    df["score_pairwise"] = pairwise_scores(df, pair_model, features)
    for split in ["val", "test"]:
        regression_rows.append({"model": "pairwise_hgb", "split": split, "MAE_delta": "", "RMSE_delta": "", "R2_delta": "", **rank_summary(ranking(df, "score_pairwise", "pairwise_hgb", split))})

    # Expert delta models with global HGB fallback for sparse groups.
    expert_models = {}
    global_model = delta_models["delta_hgb"]
    df["expert_key"] = [expert_key(row) for row in df.itertuples()]
    train = df[df.split == "train"]
    for key, part in train.groupby("expert_key"):
        if part[["image_id", "bbox_id"]].drop_duplicates().shape[0] < 100:
            continue
        model = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_leaf_nodes=25, l2_regularization=0.4, random_state=args.random_state)
        model.fit(matrix(part, features), part.target_delta_iou); expert_models[key] = model
    df["score_expert"] = 0.0
    for key, part in df.groupby("expert_key"):
        model = expert_models.get(key, global_model)
        df.loc[part.index, "score_expert"] = model.predict(matrix(part, features))
    joblib.dump({"models": expert_models, "fallback": global_model, "features": features}, model_dir / "expert_delta_hgb.pkl")
    for split in ["val", "test"]:
        part = df[df.split == split]; pred = part.score_expert
        regression_rows.append({"model": "expert_delta_hgb", "split": split, "MAE_delta": mean_absolute_error(part.target_delta_iou, pred), "RMSE_delta": mean_squared_error(part.target_delta_iou, pred) ** 0.5, "R2_delta": r2_score(part.target_delta_iou, pred), **rank_summary(ranking(df, "score_expert", "expert_delta_hgb", split))})

    # Choose ungated base model on val, then tune conservative gate only on val.
    model_scores = {"delta_rf": "score_delta_rf", "delta_hgb": "score_delta_hgb", "pairwise_hgb": "score_pairwise", "expert_delta_hgb": "score_expert"}
    ungated_val = []
    for name, col in model_scores.items():
        summary = rank_summary(ranking(df, col, name, "val")); ungated_val.append({"model": name, "score_col": col, **summary})
    base_choice = sorted(ungated_val, key=lambda x: (x["mean_selected_iou"], -x["mean_regret"]), reverse=True)[0]
    best_delta_choice = sorted([x for x in ungated_val if x["model"] in {"delta_rf", "delta_hgb"}], key=lambda x: (x["mean_selected_iou"], -x["mean_regret"]), reverse=True)[0]
    gate_rows = []
    if base_choice["model"] == "pairwise_hgb":
        deltas = [0.50, 0.52, 0.55, 0.58, 0.60, 0.65, 0.70]
        margins = [0.0, 0.01, 0.02, 0.04, 0.06]
    else:
        deltas = [0.0, 0.001, 0.002, 0.003, 0.005, 0.008, 0.01, 0.015, 0.02, 0.03]
        margins = [0.0, 0.001, 0.002, 0.005, 0.01]
    for delta in deltas:
        for margin in margins:
            rank = ranking(df, base_choice["score_col"], "safe_gate", "val", delta, margin)
            gate_rows.append({"base_model": base_choice["model"], "score_col": base_choice["score_col"], "gate_delta": delta, "gate_margin": margin, **rank_summary(rank)})
    gate_df = pd.DataFrame(gate_rows)
    best_gate = gate_df.sort_values(["mean_selected_iou", "replacement_ratio"], ascending=[False, True]).iloc[0].to_dict()
    selections = []
    for name, col in model_scores.items():
        selections.append(ranking(df, col, name, "test"))
    selections.append(ranking(df, best_gate["score_col"], "safe_gate", "test", float(best_gate["gate_delta"]), float(best_gate["gate_margin"])))
    selection_df = pd.concat(selections, ignore_index=True)

    df.to_csv(scored_path, index=False)
    pd.DataFrame(regression_rows).to_csv(out / "selector_metrics.csv", index=False)
    pd.DataFrame(ungated_val).to_csv(out / "ungated_val_ranking.csv", index=False)
    gate_df.to_csv(out / "safe_gate_val_search.csv", index=False)
    selection_df.to_csv(out / "test_selections_all_methods.csv", index=False)
    pd.DataFrame({"feature": features, "importance": delta_models["delta_rf"].feature_importances_}).sort_values("importance", ascending=False).to_csv(model_dir / "feature_importance.csv", index=False)
    (model_dir / "selected_strategy.json").write_text(json.dumps({"base_choice": base_choice, "best_delta_choice": best_delta_choice, "best_gate": best_gate, "features": features, "train_rows": len(train), "pair_count": len(pair_y), "random_state": args.random_state}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"base_choice": base_choice, "best_delta_choice": best_delta_choice, "best_gate": best_gate, "scored_table": str(scored_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
