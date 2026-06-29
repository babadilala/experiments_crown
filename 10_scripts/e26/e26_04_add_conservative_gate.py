#!/usr/bin/env python3
"""Add a validation-constrained conservative E26 gate without retraining rankers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selector-dir", default="05_metrics/E26_safe_groupwise_candidate_ranking/selector")
    parser.add_argument("--strategy-json", default="08_weights/checkpoints/E26_safe_groupwise_candidate_ranking/selected_strategy.json")
    parser.add_argument("--max-replacement-ratio", type=float, default=0.25)
    return parser.parse_args()


def select(df: pd.DataFrame, score_col: str, delta: float, margin: float) -> pd.DataFrame:
    rows = []
    for (image_id, bbox_id), group in df[df.split == "test"].groupby(["image_id", "bbox_id"]):
        ordered = group.sort_values(score_col, ascending=False)
        best, second = ordered.iloc[0], ordered.iloc[1]
        raw = group[group.candidate_type == "raw_box"].iloc[0]
        use_best = (
            best.candidate_type != "raw_box"
            and float(best[score_col]) >= delta
            and float(best[score_col] - second[score_col]) >= margin
        )
        chosen = best if use_best else raw
        oracle = group.loc[group.label_iou.idxmax()]
        rows.append({
            "method": "conservative_safe_gate", "split": "test", "image_id": image_id,
            "bbox_id": int(bbox_id), "selected_candidate_type": chosen.candidate_type,
            "selected_candidate_id": int(chosen.candidate_id), "selected_score": float(chosen[score_col]),
            "selected_true_iou": float(chosen.label_iou), "raw_box_true_iou": float(raw.label_iou),
            "oracle_best_iou": float(oracle.label_iou), "oracle_candidate_type": oracle.candidate_type,
            "gain_over_raw": float(chosen.label_iou - raw.label_iou),
            "regret": float(oracle.label_iou - chosen.label_iou),
            "replaced_raw": int(chosen.candidate_type != "raw_box"),
            "is_small_box": float(chosen.is_small_box),
            "is_high_density_region": float(chosen.is_high_density_region),
            "matched_gt_id": int(chosen.matched_gt_id), "gate_delta": delta, "gate_margin": margin,
        })
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args(); root = Path(args.selector_dir)
    gates = pd.read_csv(root / "safe_gate_val_search.csv")
    valid = gates[(gates.replacement_ratio <= args.max_replacement_ratio) & (gates.mean_gain > 0)]
    if valid.empty:
        raise RuntimeError("No positive validation gate satisfies the replacement constraint")
    gate = valid.sort_values(["mean_gain", "replacement_ratio"], ascending=[False, True]).iloc[0]
    scored = pd.read_csv(root / "candidate_table_e26_scored.csv")
    selected = select(scored, str(gate.score_col), float(gate.gate_delta), float(gate.gate_margin))
    path = root / "test_selections_all_methods.csv"
    old = pd.read_csv(path); old = old[old.method != "conservative_safe_gate"]
    pd.concat([old, selected], ignore_index=True).to_csv(path, index=False)
    strategy_path = Path(args.strategy_json); strategy = json.loads(strategy_path.read_text(encoding="utf-8"))
    strategy["conservative_gate"] = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in gate.to_dict().items()}
    strategy["conservative_gate"]["max_replacement_ratio"] = args.max_replacement_ratio
    strategy_path.write_text(json.dumps(strategy, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"gate": strategy["conservative_gate"], "test_replacement_ratio": selected.replaced_raw.mean(), "test_mean_gain": selected.gain_over_raw.mean()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
