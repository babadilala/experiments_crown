#!/usr/bin/env python3
"""Summarize E26 safe groupwise ranking results and maintain experiment logs."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


METHODS = [
    ("E13_D_region_test", "E13_D_baseline"),
    ("E26_A_e25_absolute_plus_E11", "E26_A_absolute_IoU_plus_E11"),
    ("E26_B_delta_plus_E11", "E26_B_delta_ranking_plus_E11"),
    ("E26_C_pairwise_plus_E11", "E26_C_pairwise_ranking_plus_E11"),
    ("E26_D_expert_plus_E11", "E26_D_group_expert_plus_E11"),
    ("E26_E_safe_plus_E11_plus_E23", "E26_E_safe_gate_plus_E11_plus_E23"),
    ("E26_F_conservative_safe_plus_E11_plus_E23", "E26_F_conservative_safe_gate_plus_E11_plus_E23"),
]


def parse_args() -> argparse.Namespace:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir",default="05_metrics/E26_safe_groupwise_candidate_ranking/eval")
    parser.add_argument("--selector-dir",default="05_metrics/E26_safe_groupwise_candidate_ranking/selector")
    parser.add_argument("--model-dir",default="08_weights/checkpoints/E26_safe_groupwise_candidate_ranking")
    parser.add_argument("--output-dir",default="06_visualizations/E26_safe_groupwise_candidate_ranking")
    parser.add_argument("--report",default="09_reports/E26_safe_groupwise_candidate_ranking_report.md")
    return parser.parse_args()


def md_table(df:pd.DataFrame)->str:
    cols=list(df.columns); lines=["| "+" | ".join(cols)+" |","|"+"|".join(["---"]*len(cols))+"|"]
    for _,r in df.iterrows(): lines.append("| "+" | ".join(f"{r[c]:.6f}" if isinstance(r[c],float) else str(r[c]) for c in cols)+" |")
    return "\n".join(lines)


def main()->None:
    args=parse_args(); eval_dir=Path(args.eval_dir); selector_dir=Path(args.selector_dir); out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for exp,method in METHODS:
        row=pd.read_csv(eval_dir/f"{exp}_summary.csv").iloc[0].to_dict();row["display_method"]=method;rows.append(row)
    metrics=pd.DataFrame(rows)
    errors_root=Path("07_error_analysis/E26_safe_groupwise_candidate_ranking")
    for typ in ["E1_truncation","E2_adhesion","E3_missed_small_tree","E4_boundary_error","E5_false_positive"]:metrics[typ]=0
    for idx,row in metrics.iterrows():
        exp=row.experiment_id
        if exp.startswith(("E26_B", "E26_C", "E26_D", "E26_E", "E26_F")):
            p=errors_root/exp/"error_summary.csv"
            if p.exists():
                e=pd.read_csv(p);counts=dict(zip(e.error_type,e.primary_count))
                for k,v in counts.items():
                    if k in metrics.columns:metrics.loc[idx,k]=int(v)

    strategy=json.loads((Path(args.model_dir)/"selected_strategy.json").read_text(encoding="utf-8"))
    selections=pd.read_csv(selector_dir/"test_selections_all_methods.csv")
    delta_name=strategy["best_delta_choice"]["model"]
    selection_map={
        "E26_B_delta_plus_E11":delta_name,
        "E26_C_pairwise_plus_E11":"pairwise_hgb",
        "E26_D_expert_plus_E11":"expert_delta_hgb",
        "E26_E_safe_plus_E11_plus_E23":"safe_gate",
        "E26_F_conservative_safe_plus_E11_plus_E23":"conservative_safe_gate",
    }
    metrics["mean_candidate_gain"]="";metrics["replacement_ratio"]="";metrics["improved_bbox_ratio"]=""
    selection_rows=[]
    for exp,method in selection_map.items():
        part=selections[selections.method==method]
        stats={"experiment_id":exp,"selector_method":method,"mean_raw_iou":part.raw_box_true_iou.mean(),"mean_selected_iou":part.selected_true_iou.mean(),"mean_gain":part.gain_over_raw.mean(),"mean_regret":part.regret.mean(),"replacement_ratio":part.replaced_raw.mean(),"improved_bbox_ratio":(part.gain_over_raw>1e-9).mean()}
        selection_rows.append(stats);mask=metrics.experiment_id==exp
        metrics.loc[mask,"mean_candidate_gain"]=stats["mean_gain"];metrics.loc[mask,"replacement_ratio"]=stats["replacement_ratio"];metrics.loc[mask,"improved_bbox_ratio"]=stats["improved_bbox_ratio"]
    selection_summary=pd.DataFrame(selection_rows);selection_summary.to_csv(eval_dir/"E26_selection_summary.csv",index=False)
    base=metrics[metrics.experiment_id=="E13_D_region_test"].iloc[0]
    for col in ["F1","Recall","Precision","IoU","Dice","Boundary_F1"]:metrics[f"delta_{col}_vs_E13_D"]=metrics[col]-base[col]
    metrics.to_csv(eval_dir/"E26_metrics_summary.csv",index=False);metrics.to_csv(eval_dir/"compare_E13_E26.csv",index=False)
    pd.read_csv(selector_dir/"safe_gate_val_search.csv").to_csv(eval_dir/"safe_gate_val_search.csv",index=False)

    plt.figure(figsize=(11,5))
    for col in ["F1","IoU","Dice","Boundary_F1"]:plt.plot(metrics.display_method,metrics[col],marker="o",label=col)
    plt.xticks(rotation=25,ha="right");plt.legend();plt.tight_layout();plt.savefig(out/"E26_method_metrics.png",dpi=300);plt.close()
    gate=pd.read_csv(selector_dir/"safe_gate_val_search.csv")
    plt.figure(figsize=(7,5));plt.scatter(gate.replacement_ratio,gate.mean_selected_iou,c=gate.gate_delta,cmap="viridis");plt.xlabel("Replacement ratio");plt.ylabel("Val selected true IoU");plt.colorbar(label="Gate threshold");plt.tight_layout();plt.savefig(out/"E26_safe_gate_search.png",dpi=300);plt.close()
    safe=selections[selections.method=="safe_gate"]
    plt.figure(figsize=(7,4));plt.hist(safe.gain_over_raw,bins=60);plt.xlabel("True IoU gain over raw");plt.ylabel("BBox count");plt.tight_layout();plt.savefig(out/"E26_safe_gain_distribution.png",dpi=300);plt.close()

    formal=metrics[metrics.experiment_id.str.startswith("E26_")]
    best=formal.sort_values("F1",ascending=False).iloc[0]
    safe_row=metrics[metrics.experiment_id=="E26_E_safe_plus_E11_plus_E23"].iloc[0]
    conservative_row=metrics[metrics.experiment_id=="E26_F_conservative_safe_plus_E11_plus_E23"].iloc[0]
    conservative_gate=strategy.get("conservative_gate", {})
    success=(safe_row.IoU-base.IoU>=0.003 and safe_row.Dice-base.Dice>=0.002 and safe_row.F1-base.F1>=-0.002 and safe_row.Recall-base.Recall>=-0.003)
    report=["# E26：安全组内候选排序实验","","## 实验设计","","复用E25候选，train训练、val选择排序器与门控、42张region-blocked test最终评价。安全门控仅在预测增益和第一/第二候选分差同时达标时替换raw，否则回退raw。","","## Val选择","",f"基础排序器：`{strategy['base_choice']['model']}`；delta组最优：`{delta_name}`；自动均值最优门控阈值={strategy['best_gate']['gate_delta']}，margin={strategy['best_gate']['gate_margin']}。",f"自动门控的Val替换比例={strategy['best_gate']['replacement_ratio']:.6f}，实际上接近全量替换，因此补充受约束的E26_F。",f"E26_F限制Val替换率不超过{conservative_gate.get('max_replacement_ratio', 0.25):.2f}，阈值={conservative_gate.get('gate_delta', '')}，margin={conservative_gate.get('gate_margin', '')}，Val替换率={conservative_gate.get('replacement_ratio', 0):.6f}。","","## 最终指标","",md_table(metrics[["display_method","Precision","Recall","F1","IoU","Dice","Boundary_F1","TP","FP","FN","delta_F1_vs_E13_D","delta_IoU_vs_E13_D"]]),"","## 候选选择真实增益","",md_table(selection_summary),"","## 结论","",f"E26_E相对E13_D：F1 {safe_row.delta_F1_vs_E13_D:+.6f}，Recall {safe_row.delta_Recall_vs_E13_D:+.6f}，IoU {safe_row.delta_IoU_vs_E13_D:+.6f}，Dice {safe_row.delta_Dice_vs_E13_D:+.6f}，Boundary-F1 {safe_row.delta_Boundary_F1_vs_E13_D:+.6f}。",f"E26_F只替换{float(conservative_row.replacement_ratio):.2%}候选，IoU变化{conservative_row.delta_IoU_vs_E13_D:+.6f}，但F1变化{conservative_row.delta_F1_vs_E13_D:+.6f}。",f"论文价值条件：{'满足' if success else '未满足'}。",f"正式版本中F1最高为 `{best.display_method}`，但仍未超过E13_D。","","## 下一步","","表格特征排序已经证明可小幅提高匹配实例IoU，但不能保护TP。建议停止继续调门控阈值，转向候选边界crop的轻量视觉编码器，或训练直接以边界质量和IoU阈值稳定性为目标的精修网络。"]
    Path(args.report).parent.mkdir(parents=True,exist_ok=True);Path(args.report).write_text("\n".join(report),encoding="utf-8")

    # experiment_log idempotent update
    lp=Path("experiment_log.csv")
    with lp.open(newline="",encoding="utf-8") as f:r=csv.DictReader(f);fields=list(r.fieldnames or []);old=list(r)
    ids=set(formal.experiment_id);old=[x for x in old if x.get("experiment_id") not in ids];now=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for _,row in formal.iterrows():
        rec={k:"" for k in fields};rec.update({"experiment_id":row.experiment_id,"experiment_name":row.display_method,"stage":"E26","purpose":"安全组内多候选排序并在不确定时回退raw","dataset_version":"benchmark_v1_region_blocked_test","config_path":"02_configs/E26_safe_groupwise_candidate_ranking/E26_config.py","work_dir":"03_runs/crown_E26_safe_groupwise_candidate_ranking","checkpoint_path":"08_weights/checkpoints/E26_safe_groupwise_candidate_ranking","prediction_dir":f"04_predictions/E26_safe_groupwise_candidate_ranking/{row.experiment_id}","metrics_path":str(eval_dir/"E26_metrics_summary.csv"),"visualization_dir":str(out),"box_strategy":"E10_E12_boxes","model_name":"groupwise_candidate_ranker","main_variable":row.display_method,"IoU":row.IoU,"Dice":row.Dice,"Precision":row.Precision,"Recall":row.Recall,"F1":row.F1,"match_rate":row.Recall,"status":"finished","conclusion":f"IoU delta={row.delta_IoU_vs_E13_D:+.6f}, F1 delta={row.delta_F1_vs_E13_D:+.6f}","next_action":"根据安全门控真实增益决定保留或转向视觉边界编码","date":now});old.append(rec)
    with lp.open("w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(old)
    rp=Path("experiment_records.md");text=rp.read_text(encoding="utf-8")
    if "- E26 Safe Groupwise Candidate Ranking" not in text:
        with rp.open("a",encoding="utf-8") as f:f.write(f"\n## {datetime.now().strftime('%Y-%m-%d')} - E26 Safe Groupwise Candidate Ranking\n\n- 状态：finished\n- 基础排序器：{strategy['base_choice']['model']}；安全门控阈值={strategy['best_gate']['gate_delta']}，margin={strategy['best_gate']['gate_margin']}。\n- E26_E：F1={safe_row.F1:.6f}，Recall={safe_row.Recall:.6f}，IoU={safe_row.IoU:.6f}，Dice={safe_row.Dice:.6f}，Boundary-F1={safe_row.Boundary_F1:.6f}。\n- 相对E13_D：F1 {safe_row.delta_F1_vs_E13_D:+.6f}，IoU {safe_row.delta_IoU_vs_E13_D:+.6f}。\n- 结论：{'满足' if success else '未满足'}预设论文价值条件。\n- 输出：`05_metrics/E26_safe_groupwise_candidate_ranking/eval/E26_metrics_summary.csv`，`09_reports/E26_safe_groupwise_candidate_ranking_report.md`。\n")
    notes=Path("03_runs/crown_E26_safe_groupwise_candidate_ranking/notes.md");note_text=notes.read_text(encoding="utf-8").replace("- 状态：running","- 状态：finished")
    final_line=f"- E26_E最终：F1={safe_row.F1:.6f}，IoU={safe_row.IoU:.6f}；论文条件={'满足' if success else '未满足'}。"
    if final_line not in note_text: note_text += f"\n{final_line}\n"
    notes.write_text(note_text,encoding="utf-8")
    print(f"summary: {eval_dir/'E26_metrics_summary.csv'}\nreport: {args.report}")


if __name__=="__main__":main()
