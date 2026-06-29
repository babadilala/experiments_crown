#!/usr/bin/env python3
"""Train a CUDA dual-head candidate scorer and tune TP-safe E27 gates on val only."""

from __future__ import annotations

import argparse
import json
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


NON_FEATURES = {
    "image_id", "image_path", "split", "bbox_id", "candidate_id", "candidate_type",
    "candidate_mask_path", "bbox_xyxy", "matched_gt_id", "matched_gt_iou_or_bbox_iou",
    "label_iou", "raw_box_true_iou", "target_delta_iou", "expert_key",
}


class DualHeadRanker(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.10),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.08),
            nn.Linear(128, 64), nn.SiLU(),
        )
        self.abs_head = nn.Linear(64, 1)
        self.delta_head = nn.Linear(64, 1)
        self.match_head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.backbone(x)
        return torch.sigmoid(self.abs_head(z)).squeeze(1), self.delta_head(z).squeeze(1), self.match_head(z).squeeze(1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--table", default="05_metrics/E26_safe_groupwise_candidate_ranking/selector/candidate_table_e26_scored.csv")
    p.add_argument("--e13-dir", default="04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12")
    p.add_argument("--cache-dir", default="04_predictions/E25_iou_aware_candidate_selection/candidate_cache")
    p.add_argument("--output-dir", default="05_metrics/E27_e13d_e26_safe_hybrid/selector")
    p.add_argument("--model-path", default="08_weights/checkpoints/E27_e13d_e26_safe_hybrid/gpu_dual_head_ranker.pt")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def retained_keys(e13_dir: Path) -> set[tuple[str, int]]:
    keys: set[tuple[str, int]] = set()
    for path in (e13_dir / "polygons").glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        for instance in data.get("instances", []):
            source = instance.get("source_instance_id", instance.get("instance_id"))
            keys.add((path.stem, int(source)))
    return keys


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    one_hot = pd.get_dummies(df.candidate_type, prefix="type", dtype=np.float32)
    df = pd.concat([df, one_hot], axis=1)
    features = [c for c in df.columns if c not in NON_FEATURES and pd.api.types.is_numeric_dtype(df[c])]
    # Scores produced by E26 are model outputs, not independent inference features.
    features = [c for c in features if not c.startswith("score_")]
    return df, features


def predict(model: nn.Module, x: np.ndarray, device: torch.device, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    outputs = [[], [], []]; model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start:start + batch_size]).to(device)
            values = model(batch)
            for bucket, value in zip(outputs, values): bucket.append(value.cpu().numpy())
    return tuple(np.concatenate(v) for v in outputs)  # type: ignore[return-value]


@lru_cache(maxsize=2)
def load_candidate_cache(cache_dir_text: str, image_id: str) -> tuple[dict, np.ndarray]:
    cache_dir = Path(cache_dir_text)
    meta = json.loads((cache_dir / f"{image_id}.json").read_text(encoding="utf-8"))
    return meta, np.load(cache_dir / f"{image_id}.npz")["masks"].astype(bool)


def candidate_overlap(cache_dir: Path, image_id: str, bbox_id: int, candidate_id: int) -> tuple[float, float]:
    meta, masks = load_candidate_cache(str(cache_dir), image_id)
    lookup = {(int(c["bbox_id"]), int(c["candidate_id"])): int(c["cache_index"]) for c in meta["candidates"]}
    types = {(int(c["bbox_id"]), c["candidate_type"]): int(c["cache_index"]) for c in meta["candidates"]}
    raw = masks[types[(bbox_id, "raw_box")]]; cand = masks[lookup[(bbox_id, candidate_id)]]
    inter = np.logical_and(raw, cand).sum(); union = np.logical_or(raw, cand).sum()
    return float(inter / union) if union else 1.0, float(cand.sum() / max(1, raw.sum()))


def best_rows(df: pd.DataFrame, method: str, cache_dir: Path) -> pd.DataFrame:
    rows = []
    for (image_id, bbox_id), group in df.groupby(["image_id", "bbox_id"]):
        raw = group[group.candidate_type == "raw_box"].iloc[0]
        gpu = group.sort_values("gpu_abs_iou", ascending=False).iloc[0]
        hgb = group.sort_values("score_delta_hgb", ascending=False).iloc[0]
        if method == "gpu":
            best = gpu; predicted_gain = 0.5 * (float(gpu.gpu_delta_iou) + float(gpu.gpu_abs_iou - raw.gpu_abs_iou)); agreed = True
        elif method == "hgb":
            best = hgb; predicted_gain = float(hgb.score_delta_hgb); agreed = True
        else:
            agreed = int(gpu.candidate_id) == int(hgb.candidate_id)
            best = gpu if agreed else raw
            predicted_gain = min(float(gpu.gpu_delta_iou), float(hgb.score_delta_hgb)) if agreed else -1.0
        overlap, area_ratio = candidate_overlap(cache_dir, str(image_id), int(bbox_id), int(best.candidate_id))
        ordered = group.sort_values("gpu_abs_iou" if method != "hgb" else "score_delta_hgb", ascending=False)
        margin = float(ordered.iloc[0]["gpu_abs_iou" if method != "hgb" else "score_delta_hgb"] - ordered.iloc[1]["gpu_abs_iou" if method != "hgb" else "score_delta_hgb"])
        rows.append({
            "method": method, "split": raw.split, "image_id": image_id, "bbox_id": int(bbox_id),
            "raw_candidate_id": int(raw.candidate_id), "best_candidate_id": int(best.candidate_id),
            "best_candidate_type": best.candidate_type, "predicted_gain": predicted_gain,
            "predicted_abs_iou": float(best.gpu_abs_iou), "predicted_match_prob": float(best.gpu_match_prob),
            "rank_margin": margin, "raw_candidate_overlap": overlap, "candidate_raw_area_ratio": area_ratio,
            "agreed": int(agreed), "raw_true_iou": float(raw.label_iou), "best_true_iou": float(best.label_iou),
            "candidate_true_gain_analysis_only": float(best.label_iou - raw.label_iou),
        })
    return pd.DataFrame(rows)


def tune_gate(base: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    val = base[base.split == "val"].copy(); rows = []
    for gain in [0.0, 0.001, 0.002, 0.003, 0.005, 0.008, 0.012]:
        for abs_iou in [0.50, 0.55, 0.60, 0.65, 0.70]:
            for overlap in [0.85, 0.90, 0.95]:
                for margin in [0.0, 0.001, 0.003, 0.005]:
                    use = ((val.best_candidate_id != val.raw_candidate_id) & (val.predicted_gain >= gain) &
                           (val.predicted_abs_iou >= abs_iou) & (val.predicted_match_prob >= 0.55) &
                           (val.rank_margin >= margin) & (val.raw_candidate_overlap >= overlap) &
                           val.candidate_raw_area_ratio.between(0.85, 1.15) & (val.agreed > 0))
                    selected = np.where(use, val.best_true_iou, val.raw_true_iou)
                    crossing_loss = int(((val.raw_true_iou >= 0.5) & (selected < 0.5)).sum())
                    crossing_gain = int(((val.raw_true_iou < 0.5) & (selected >= 0.5)).sum())
                    rows.append({"gain_threshold":gain,"abs_iou_threshold":abs_iou,"overlap_threshold":overlap,
                                 "margin_threshold":margin,"replacement_ratio":float(use.mean()),
                                 "mean_gain":float(np.mean(selected-val.raw_true_iou)),"crossing_loss":crossing_loss,
                                 "crossing_gain":crossing_gain,"net_crossing":crossing_gain-crossing_loss})
    search = pd.DataFrame(rows)
    valid = search[(search.replacement_ratio <= 0.25) & (search.crossing_loss <= 1) & (search.mean_gain > 0)]
    if valid.empty: valid = search.sort_values(["crossing_loss","mean_gain"],ascending=[True,False]).head(1)
    best = valid.sort_values(["net_crossing","mean_gain","replacement_ratio"],ascending=[False,False,True]).iloc[0].to_dict()
    return best, search


def apply_gate(base: pd.DataFrame, gate: dict) -> pd.DataFrame:
    use = ((base.best_candidate_id != base.raw_candidate_id) & (base.predicted_gain >= gate["gain_threshold"]) &
           (base.predicted_abs_iou >= gate["abs_iou_threshold"]) & (base.predicted_match_prob >= 0.55) &
           (base.rank_margin >= gate["margin_threshold"]) & (base.raw_candidate_overlap >= gate["overlap_threshold"]) &
           base.candidate_raw_area_ratio.between(0.85,1.15) & (base.agreed > 0))
    result = base.copy(); result["replace_boundary"] = use.astype(int)
    result["selected_candidate_id"] = np.where(use, result.best_candidate_id, result.raw_candidate_id).astype(int)
    result["selected_candidate_type"] = np.where(use, result.best_candidate_type, "raw_box")
    result["selected_true_iou_analysis_only"] = np.where(use, result.best_true_iou, result.raw_true_iou)
    return result


def main() -> None:
    args=parse_args(); out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True); model_path=Path(args.model_path); model_path.parent.mkdir(parents=True,exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df=pd.read_csv(args.table); keys=retained_keys(Path(args.e13_dir)); keep=pd.MultiIndex.from_frame(df[["image_id","bbox_id"]]).isin(pd.MultiIndex.from_tuples(keys))
    df=df[keep].copy().reset_index(drop=True); df,features=prepare_features(df)
    x=df[features].replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy(np.float32)
    train_mask=(df.split=="train").to_numpy(); val_mask=(df.split=="val").to_numpy()
    mean=x[train_mask].mean(0); std=x[train_mask].std(0); std[std<1e-6]=1.0; x=(x-mean)/std
    model=DualHeadRanker(x.shape[1]).to(device); optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    loader=DataLoader(TensorDataset(torch.from_numpy(x[train_mask]),torch.from_numpy(df.loc[train_mask,"label_iou"].to_numpy(np.float32)),torch.from_numpy(df.loc[train_mask,"target_delta_iou"].to_numpy(np.float32))),batch_size=args.batch_size,shuffle=True,pin_memory=device.type=="cuda")
    best_loss=float("inf"); best_state=None; patience=12; stale=0; history=[]
    if model_path.exists() and not args.force:
        checkpoint=torch.load(model_path,map_location=device,weights_only=False);model.load_state_dict(checkpoint["model"]);mean=checkpoint["mean"];std=checkpoint["std"];features=checkpoint["features"]
    else:
        for epoch in range(1,args.epochs+1):
            model.train(); total=0.0
            for xb,y_abs,y_delta in loader:
                xb=xb.to(device,non_blocking=True);y_abs=y_abs.to(device);y_delta=y_delta.to(device)
                p_abs,p_delta,p_match=model(xb);loss=nn.functional.smooth_l1_loss(p_abs,y_abs)+5.0*nn.functional.smooth_l1_loss(p_delta,y_delta)+0.15*nn.functional.binary_cross_entropy_with_logits(p_match,(y_abs>=0.5).float())
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();total+=float(loss.detach())*len(xb)
            va_abs,va_delta,va_match=predict(model,x[val_mask],device,args.batch_size)
            val_loss=float(np.mean((va_abs-df.loc[val_mask,"label_iou"].to_numpy())**2)+2*np.mean((va_delta-df.loc[val_mask,"target_delta_iou"].to_numpy())**2))
            history.append({"epoch":epoch,"train_loss":total/train_mask.sum(),"val_loss":val_loss})
            if val_loss < best_loss-1e-6: best_loss=val_loss;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
            else: stale+=1
            if epoch==1 or epoch%5==0: print(f"epoch={epoch} train={total/train_mask.sum():.6f} val={val_loss:.6f} device={device}",flush=True)
            if stale>=patience: break
        assert best_state is not None;model.load_state_dict(best_state);torch.save({"model":best_state,"mean":mean,"std":std,"features":features,"device":str(device),"seed":args.seed},model_path)
        pd.DataFrame(history).to_csv(out/"gpu_training_history.csv",index=False)
    abs_pred,delta_pred,match_logits=predict(model,x,device,args.batch_size);df["gpu_abs_iou"]=abs_pred;df["gpu_delta_iou"]=delta_pred;df["gpu_match_prob"]=1/(1+np.exp(-match_logits))
    methods=[];gates={};cache=Path(args.cache_dir)
    for method in ["hgb","gpu","consensus"]:
        base=best_rows(df,method,cache);gate,search=tune_gate(base);selected=apply_gate(base,gate);methods.append(selected);gates[method]=gate
        search.to_csv(out/f"{method}_gate_search.csv",index=False)
    all_sel=pd.concat(methods,ignore_index=True);all_sel.to_csv(out/"E27_all_split_selections.csv",index=False);df.to_csv(out/"E27_scored_candidates.csv",index=False)
    summary=[]
    for method,part in all_sel.groupby("method"):
        for split,s in part.groupby("split"):
            summary.append({"method":method,"split":split,"replacement_ratio":s.replace_boundary.mean(),"mean_candidate_gain":(s.selected_true_iou_analysis_only-s.raw_true_iou).mean(),"crossing_loss":((s.raw_true_iou>=.5)&(s.selected_true_iou_analysis_only<.5)).sum(),"crossing_gain":((s.raw_true_iou<.5)&(s.selected_true_iou_analysis_only>=.5)).sum()})
    pd.DataFrame(summary).to_csv(out/"E27_selector_summary.csv",index=False)
    (out/"selected_gates.json").write_text(json.dumps({"device":str(device),"features":features,"gates":gates,"retained_bbox_count":len(keys)},ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"device":str(device),"rows":len(df),"retained_bbox_count":len(keys),"gates":gates},ensure_ascii=False,indent=2))


if __name__=="__main__": main()
