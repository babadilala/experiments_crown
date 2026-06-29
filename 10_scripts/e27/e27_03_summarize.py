#!/usr/bin/env python3
"""Summarize E27 hybrid results and maintain project experiment records."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


METHODS = [
    ("E27_A_e13d_region_test", "E13_D baseline"),
    ("E27_B_e13d_plus_e26_hgb_safe", "E13_D + E26 HGB safe"),
    ("E27_C_e13d_plus_gpu_safe", "E13_D + GPU safe"),
    ("E27_D_e13d_plus_hgb_gpu_consensus", "E13_D + HGB/GPU consensus"),
]


def markdown_table(df: pd.DataFrame) -> str:
    cols=list(df.columns);lines=["| "+" | ".join(cols)+" |","|"+"|".join(["---"]*len(cols))+"|"]
    for _,row in df.iterrows():lines.append("| "+" | ".join(f"{row[c]:.6f}" if isinstance(row[c],float) else str(row[c]) for c in cols)+" |")
    return "\n".join(lines)


def main() -> None:
    eval_dir=Path("05_metrics/E27_e13d_e26_safe_hybrid/eval");selector_dir=Path("05_metrics/E27_e13d_e26_safe_hybrid/selector");vis=Path("06_visualizations/E27_e13d_e26_safe_hybrid");vis.mkdir(parents=True,exist_ok=True)
    rows=[]
    for exp,display in METHODS:
        row=pd.read_csv(eval_dir/f"{exp}_summary.csv").iloc[0].to_dict();row["display_method"]=display;rows.append(row)
    metrics=pd.DataFrame(rows);base=metrics.iloc[0]
    for col in ["Precision","Recall","F1","IoU","Dice","Boundary_F1"]:metrics[f"delta_{col}_vs_E13_D"]=metrics[col]-base[col]
    selector=pd.read_csv(selector_dir/"E27_selector_summary.csv");test_selector=selector[selector.split=="test"]
    method_map={"E27_B_e13d_plus_e26_hgb_safe":"hgb","E27_C_e13d_plus_gpu_safe":"gpu","E27_D_e13d_plus_hgb_gpu_consensus":"consensus"}
    metrics["replacement_ratio"]="";metrics["candidate_mean_gain"]="";metrics["crossing_loss"]="";metrics["crossing_gain"]=""
    for exp,method in method_map.items():
        value=test_selector[test_selector.method==method].iloc[0];mask=metrics.experiment_id==exp
        for col in ["replacement_ratio","crossing_loss","crossing_gain"]:metrics.loc[mask,col]=value[col]
        metrics.loc[mask,"candidate_mean_gain"]=value.mean_candidate_gain
    metrics.to_csv(eval_dir/"E27_hybrid_summary.csv",index=False)
    metrics.to_csv("05_metrics/final_tables/table_E27_e13d_e26_hybrid.csv",index=False)

    plt.figure(figsize=(10,5))
    for col in ["F1","IoU","Dice","Boundary_F1"]:plt.plot(metrics.display_method,metrics[col],marker="o",label=col)
    plt.xticks(rotation=20,ha="right");plt.legend();plt.tight_layout();plt.savefig(vis/"E27_metrics_compare.png",dpi=300);plt.close()
    delta_cols=["delta_F1_vs_E13_D","delta_IoU_vs_E13_D","delta_Dice_vs_E13_D"]
    metrics.set_index("display_method")[delta_cols].iloc[1:].plot(kind="bar",figsize=(9,5));plt.axhline(0,color="black",linewidth=.8);plt.tight_layout();plt.savefig(vis/"E27_delta_vs_e13d.png",dpi=300);plt.close()

    best=metrics.iloc[1:].sort_values(["F1","IoU"],ascending=False).iloc[0]
    gates=json.loads((selector_dir/"selected_gates.json").read_text(encoding="utf-8"))
    improved=best.F1>base.F1
    report=["# E27：E13_D 与 E26/GPU 安全组合实验","","## 设计","","E13_D负责稳定的实例检测、召回与误检过滤；E26 HGB或CUDA双头MLP只提出边界候选。门控在val上选择，并限制替换率、候选与raw重叠、面积变化以及IoU 0.5跨界损失。测试集GT未参与训练和门控。","",f"GPU设备：`{gates['device']}`。","","## 测试集结果","",markdown_table(metrics[["display_method","Precision","Recall","F1","IoU","Dice","Boundary_F1","TP","FP","FN","replacement_ratio","delta_F1_vs_E13_D","delta_IoU_vs_E13_D"]]),"","## 候选层诊断","",markdown_table(test_selector),"","## 结论","",f"混合组中F1最高为 `{best.display_method}`：F1={best.F1:.6f}，IoU={best.IoU:.6f}。",f"相对同一42张region-blocked test上的E13_D，F1变化{best.delta_F1_vs_E13_D:+.6f}，IoU变化{best.delta_IoU_vs_E13_D:+.6f}。",f"组合方法{'超过' if improved else '没有超过'}E13_D。", "","## 解释","","该实验固定E13_D实例集合，因此差异主要来自边界替换。若候选层平均IoU为正但最终F1下降，说明少量IoU接近0.5的临界实例仍被错误替换；这类问题不适合继续用更多硬阈值解决。"]
    report_path=Path("09_reports/E27_e13d_e26_safe_hybrid_report.md");report_path.write_text("\n".join(report),encoding="utf-8")

    log_path=Path("experiment_log.csv")
    with log_path.open(newline="",encoding="utf-8") as f:reader=csv.DictReader(f);fields=list(reader.fieldnames or []);old=list(reader)
    ids=set(metrics.experiment_id);old=[row for row in old if row.get("experiment_id") not in ids];now=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for _,row in metrics.iterrows():
        rec={k:"" for k in fields};rec.update({"experiment_id":row.experiment_id,"experiment_name":row.display_method,"stage":"E27","purpose":"组合E13_D稳定实例与E26/GPU安全边界排序","dataset_version":"benchmark_v1_region_blocked_test","config_path":"02_configs/E27_e13d_e26_safe_hybrid/E27_config.py","work_dir":"03_runs/crown_E27_e13d_e26_safe_hybrid","checkpoint_path":"08_weights/checkpoints/E27_e13d_e26_safe_hybrid/gpu_dual_head_ranker.pt","prediction_dir":f"04_predictions/E27_e13d_e26_safe_hybrid/{row.experiment_id}","metrics_path":str(eval_dir/"E27_hybrid_summary.csv"),"visualization_dir":str(vis),"box_strategy":"E10_E12_boxes","model_name":"E13_D_plus_safe_candidate_ranker","main_variable":row.display_method,"IoU":row.IoU,"Dice":row.Dice,"Precision":row.Precision,"Recall":row.Recall,"F1":row.F1,"match_rate":row.Recall,"status":"finished","conclusion":f"F1 delta={row.delta_F1_vs_E13_D:+.6f}, IoU delta={row.delta_IoU_vs_E13_D:+.6f}","next_action":"根据E27结果决定保留组合或维持E13_D","date":now});old.append(rec)
    with log_path.open("w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(old)
    records=Path("experiment_records.md");text=records.read_text(encoding="utf-8")
    marker="- E27 E13_D + E26/GPU Safe Hybrid"
    if marker not in text:
        with records.open("a",encoding="utf-8") as f:f.write(f"\n## {datetime.now().strftime('%Y-%m-%d')} - E27 E13_D + E26/GPU Safe Hybrid\n\n- 状态：finished\n- GPU：`{gates['device']}`。\n- 最佳混合组：`{best.display_method}`，F1={best.F1:.6f}，IoU={best.IoU:.6f}，Dice={best.Dice:.6f}，Boundary-F1={best.Boundary_F1:.6f}。\n- 相对E13_D：F1 {best.delta_F1_vs_E13_D:+.6f}，IoU {best.delta_IoU_vs_E13_D:+.6f}。\n- 结论：组合方法{'超过' if improved else '未超过'}E13_D。\n- 输出：`05_metrics/E27_e13d_e26_safe_hybrid/eval/E27_hybrid_summary.csv`，`09_reports/E27_e13d_e26_safe_hybrid_report.md`。\n")
    notes=Path("03_runs/crown_E27_e13d_e26_safe_hybrid/notes.md");note=notes.read_text(encoding="utf-8").replace("- 状态：running","- 状态：finished")
    note+=f"\n- 最佳混合组：{best.display_method}，F1={best.F1:.6f}，IoU={best.IoU:.6f}。\n";notes.write_text(note,encoding="utf-8")
    print(f"summary={eval_dir/'E27_hybrid_summary.csv'}\nreport={report_path}")


if __name__=="__main__":main()
