#!/usr/bin/env python3
"""Build E26 B/C/D/E selected candidate prediction masks on test split."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-csv", default="05_metrics/E26_safe_groupwise_candidate_ranking/selector/test_selections_all_methods.csv")
    parser.add_argument("--strategy-json", default="08_weights/checkpoints/E26_safe_groupwise_candidate_ranking/selected_strategy.json")
    parser.add_argument("--candidate-dir", default="04_predictions/E25_iou_aware_candidate_selection/candidate_cache")
    parser.add_argument("--image-dir", default="01_data/benchmark_v1/images")
    parser.add_argument("--output-root", default="04_predictions/E26_safe_groupwise_candidate_ranking")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def find_image(root: Path, image_id: str) -> Path:
    for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff"]:
        p = root / f"{image_id}{ext}"
        if p.exists(): return p
    raise FileNotFoundError(image_id)


def polygons(mask: np.ndarray) -> list[list[list[int]]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1, 2).astype(int).tolist() for c in contours if len(c) >= 3]


def overlay(image_path: Path, mask: np.ndarray, path: Path) -> None:
    base = Image.open(image_path).convert("RGB").convert("RGBA"); rng = np.random.default_rng(2026)
    for idx in [int(v) for v in np.unique(mask) if int(v) != 0]:
        arr = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
        arr[mask == idx] = tuple(int(v) for v in rng.integers(30, 230, 3)) + (90,)
        base = Image.alpha_composite(base, Image.fromarray(arr))
    ImageDraw.Draw(base).text((6,6), f"instances={int(mask.max())}", fill=(255,255,255,255)); base.convert("RGB").save(path)


def build(selection: pd.DataFrame, version: str, args: argparse.Namespace) -> None:
    out = Path(args.output_root) / version
    for sub in ["masks", "polygons", "overlays", "raw_outputs"]: (out/sub).mkdir(parents=True, exist_ok=True)
    if (out/"prediction_index.csv").exists() and not args.force:
        print(f"cached: {out}"); return
    index_rows = []
    for image_index, (image_id, part) in enumerate(selection.groupby("image_id"), start=1):
        meta = json.loads((Path(args.candidate_dir)/f"{image_id}.json").read_text(encoding="utf-8"))
        cache = np.load(Path(args.candidate_dir)/f"{image_id}.npz")["masks"].astype(bool)
        mask = np.zeros((meta["height"], meta["width"]), dtype=np.uint16); instances=[]; raw=[]
        for new_id, row in enumerate(part.sort_values("bbox_id").itertuples(), start=1):
            cmeta = next(c for c in meta["candidates"] if int(c["bbox_id"])==int(row.bbox_id) and int(c["candidate_id"])==int(row.selected_candidate_id))
            candidate = cache[int(cmeta["cache_index"])]; mask[candidate]=new_id
            ys,xs=np.where(candidate)
            instances.append({"instance_id":new_id,"source_bbox_id":int(row.bbox_id),"candidate_type":row.selected_candidate_type,"selection_score":float(row.selected_score),"bbox":{"x1":int(xs.min()),"y1":int(ys.min()),"x2":int(xs.max()),"y2":int(ys.max()),"w":int(xs.max()-xs.min()+1),"h":int(ys.max()-ys.min()+1)},"polygons":polygons(candidate)})
            raw.append({"bbox_id":int(row.bbox_id),"candidate_id":int(row.selected_candidate_id),"candidate_type":row.selected_candidate_type,"selection_score":float(row.selected_score),"replaced_raw":int(row.replaced_raw),"true_iou_analysis_only":float(row.selected_true_iou)})
        image_path=find_image(Path(args.image_dir),image_id); mask_path=out/"masks"/f"{image_id}.png"; poly=out/"polygons"/f"{image_id}.json"; ov=out/"overlays"/f"{image_id}.png"; rawp=out/"raw_outputs"/f"{image_id}.json"
        Image.fromarray(mask).save(mask_path); poly.write_text(json.dumps({"image_id":image_id,"instances":instances},ensure_ascii=False,indent=2),encoding="utf-8"); rawp.write_text(json.dumps({"image_id":image_id,"version":version,"selection":raw},ensure_ascii=False,indent=2),encoding="utf-8"); overlay(image_path,mask,ov)
        index_rows.append({"image_id":image_id,"image_path":str(image_path),"pred_mask_path":str(mask_path),"pred_polygon_path":str(poly),"overlay_path":str(ov),"raw_output_path":str(rawp),"num_instances":len(part),"elapsed_sec_total":""})
        print(f"[{image_index}/{selection.image_id.nunique()}] {version} {image_id}: {len(part)}",flush=True)
    with (out/"prediction_index.csv").open("w",newline="",encoding="utf-8") as f:
        fields=["image_id","image_path","pred_mask_path","pred_polygon_path","overlay_path","raw_output_path","num_instances","elapsed_sec_total"]; w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(index_rows)


def main() -> None:
    args=parse_args(); selections=pd.read_csv(args.selection_csv); strategy=json.loads(Path(args.strategy_json).read_text(encoding="utf-8"))
    best_delta=strategy["best_delta_choice"]["model"]
    versions={
        "E26_B_delta_ranking_only":best_delta,
        "E26_C_pairwise_ranking_only":"pairwise_hgb",
        "E26_D_group_expert_ranking_only":"expert_delta_hgb",
        "E26_E_safe_gated_ranking_only":"safe_gate",
        "E26_F_conservative_safe_gate_only":"conservative_safe_gate",
    }
    for version, method in versions.items(): build(selections[selections.method==method],version,args)


if __name__=="__main__": main()
