#!/usr/bin/env python3
"""Keep E13_D instances and replace only safely selected boundaries from E25 cache."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image


VERSIONS = {
    "hgb": "E27_B_e13d_plus_e26_hgb_safe",
    "gpu": "E27_C_e13d_plus_gpu_safe",
    "consensus": "E27_D_e13d_plus_hgb_gpu_consensus",
}


def parse_args() -> argparse.Namespace:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection-csv",default="05_metrics/E27_e13d_e26_safe_hybrid/selector/E27_all_split_selections.csv")
    p.add_argument("--e13-dir",default="04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12")
    p.add_argument("--cache-dir",default="04_predictions/E25_iou_aware_candidate_selection/candidate_cache")
    p.add_argument("--image-dir",default="01_data/benchmark_v1/images")
    p.add_argument("--output-root",default="04_predictions/E27_e13d_e26_safe_hybrid")
    p.add_argument("--split",default="test",choices=["train","val","test"])
    p.add_argument("--force",action="store_true")
    return p.parse_args()


def contours(mask: np.ndarray) -> list[list[list[int]]]:
    cs,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1,2).astype(int).tolist() for c in cs if len(c)>=3]


def find_image(root: Path,image_id: str)->Path:
    for ext in [".png",".jpg",".jpeg",".tif",".tiff"]:
        p=root/f"{image_id}{ext}"
        if p.exists(): return p
    raise FileNotFoundError(image_id)


def build(method: str, selection: pd.DataFrame, args: argparse.Namespace)->None:
    version=VERSIONS[method];out=Path(args.output_root)/version
    for sub in ["masks","polygons","overlays","raw_outputs"]:(out/sub).mkdir(parents=True,exist_ok=True)
    if (out/"prediction_index.csv").exists() and not args.force:
        print(f"cached: {out}");return
    e13=Path(args.e13_dir);cache_dir=Path(args.cache_dir);rows=[]
    for index,(image_id,part) in enumerate(selection.groupby("image_id"),1):
        baseline=np.array(Image.open(e13/"masks"/f"{image_id}.png"));poly=json.loads((e13/"polygons"/f"{image_id}.json").read_text(encoding="utf-8"))
        source_by_label={int(v["instance_id"]):int(v.get("source_instance_id",v["instance_id"])) for v in poly["instances"]}
        label_by_source={source:label for label,source in source_by_label.items()}
        meta=json.loads((cache_dir/f"{image_id}.json").read_text(encoding="utf-8"));masks=np.load(cache_dir/f"{image_id}.npz")["masks"].astype(bool)
        lookup={(int(c["bbox_id"]),int(c["candidate_id"])):int(c["cache_index"]) for c in meta["candidates"]}
        output=baseline.copy();logs=[]
        for row in part.itertuples():
            source=int(row.bbox_id)
            if source not in label_by_source: continue
            label=label_by_source[source];replace=bool(row.replace_boundary)
            if replace:
                candidate=masks[lookup[(source,int(row.selected_candidate_id))]].copy()
                # Existing E13 instances own their pixels; a refined crown cannot invade a neighbour.
                candidate &= (baseline==0)|(baseline==label)
                output[output==label]=0
                candidate &= output==0
                output[candidate]=label
            logs.append({"source_instance_id":source,"instance_id":label,"replace_boundary":int(replace),"candidate_id":int(row.selected_candidate_id),"candidate_type":row.selected_candidate_type,"predicted_gain":float(row.predicted_gain),"raw_candidate_overlap":float(row.raw_candidate_overlap)})
        instances=[]
        for label,source in source_by_label.items():
            binary=output==label;ys,xs=np.where(binary)
            if not len(xs):
                # A guarded replacement must never delete an E13 instance.
                binary=baseline==label;output[binary]=label;ys,xs=np.where(binary)
            instances.append({"instance_id":label,"source_instance_id":source,"bbox":{"x1":int(xs.min()),"y1":int(ys.min()),"x2":int(xs.max()),"y2":int(ys.max()),"w":int(xs.max()-xs.min()+1),"h":int(ys.max()-ys.min()+1)},"polygons":contours(binary)})
        mask_path=out/"masks"/f"{image_id}.png";Image.fromarray(output.astype(np.uint16)).save(mask_path)
        polygon_path=out/"polygons"/f"{image_id}.json";polygon_path.write_text(json.dumps({"image_id":image_id,"instances":instances},ensure_ascii=False,indent=2),encoding="utf-8")
        raw_path=out/"raw_outputs"/f"{image_id}.json";raw_path.write_text(json.dumps({"image_id":image_id,"method":method,"base":"E13_D","selection_log":logs},ensure_ascii=False,indent=2),encoding="utf-8")
        image_path=find_image(Path(args.image_dir),image_id);rgb=np.array(Image.open(image_path).convert("RGB"));overlay=rgb.copy();overlay[output>0]=(0.55*overlay[output>0]+0.45*np.array([30,220,80])).astype(np.uint8)
        overlay_path=out/"overlays"/f"{image_id}.png";Image.fromarray(overlay).save(overlay_path)
        rows.append({"image_id":image_id,"image_path":str(image_path),"pred_mask_path":str(mask_path),"pred_polygon_path":str(polygon_path),"overlay_path":str(overlay_path),"raw_output_path":str(raw_path),"num_instances":len(instances),"elapsed_sec_total":""})
        print(f"[{index}/{selection.image_id.nunique()}] {version} {image_id}: replace={sum(x['replace_boundary'] for x in logs)}/{len(logs)}",flush=True)
    with (out/"prediction_index.csv").open("w",newline="",encoding="utf-8") as f:
        fields=list(rows[0]);w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def main()->None:
    args=parse_args();df=pd.read_csv(args.selection_csv);df=df[df.split==args.split]
    for method in VERSIONS:build(method,df[df.method==method],args)


if __name__=="__main__":main()

