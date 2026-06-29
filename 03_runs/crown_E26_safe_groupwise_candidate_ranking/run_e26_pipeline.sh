#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/yongjian/treedeeplearning/jiajiang/experiment/experiments_crown"
PY="/home/yongjian/anaconda3/envs/dl-cuda13/bin/python"
DRY=0
FORCE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --force) FORCE=1; shift ;;
    *) echo "Unknown: $1"; exit 2 ;;
  esac
done
cd "$ROOT"
mkdir -p 04_predictions/E26_safe_groupwise_candidate_ranking 05_metrics/E26_safe_groupwise_candidate_ranking/eval 06_visualizations/E26_safe_groupwise_candidate_ranking 07_error_analysis/E26_safe_groupwise_candidate_ranking 08_weights/checkpoints/E26_safe_groupwise_candidate_ranking
exec > >(tee -a 03_runs/crown_E26_safe_groupwise_candidate_ranking/log.txt) 2>&1
F=()
[[ $FORCE -eq 1 ]] && F=(--force)
if [[ $DRY -eq 1 ]]; then
  $PY 10_scripts/e26/e26_01_train_groupwise_rankers.py --limit-groups 40 --output-dir 05_metrics/E26_safe_groupwise_candidate_ranking/selector_dry --model-dir 08_weights/checkpoints/E26_safe_groupwise_candidate_ranking/dry_run "${F[@]}"
  $PY 10_scripts/e26/e26_02_apply_groupwise_selector.py --selection-csv 05_metrics/E26_safe_groupwise_candidate_ranking/selector_dry/test_selections_all_methods.csv --strategy-json 08_weights/checkpoints/E26_safe_groupwise_candidate_ranking/dry_run/selected_strategy.json --output-root 04_predictions/E26_safe_groupwise_candidate_ranking/dry_run "${F[@]}"
  echo "E26 dry-run completed"
  exit 0
fi
$PY 10_scripts/e26/e26_01_train_groupwise_rankers.py "${F[@]}"
$PY 10_scripts/e26/e26_02_apply_groupwise_selector.py "${F[@]}"

filter_e11() {
  local IN="$1"
  local OUT="$2"
  local ID="$3"
  $PY 10_scripts/postprocess/filter_sam2_masks.py --experiment-id "$ID" --input-pred "$IN" --output-pred "$OUT" --bbox-dir 04_predictions/E12_small_tree_recall_enhancement/E12_B_small_box_keep_strategy_yolo/bboxes --image-dir 01_data/benchmark_v1/images --min-mask-area 80 --max-mask-area 25000 --min-mask-box-ratio 0.12 --max-mask-box-ratio 0.98 --min-solidity 0.35 --max-aspect-ratio 4.0 --min-yolo-conf 0.25 --conf-area-joint --save-filter-log "05_metrics/E26_safe_groupwise_candidate_ranking/${ID}_filter_log.csv"
}
filter_e11 04_predictions/E26_safe_groupwise_candidate_ranking/E26_B_delta_ranking_only 04_predictions/E26_safe_groupwise_candidate_ranking/E26_B_delta_plus_E11 E26_B_delta_plus_E11
filter_e11 04_predictions/E26_safe_groupwise_candidate_ranking/E26_C_pairwise_ranking_only 04_predictions/E26_safe_groupwise_candidate_ranking/E26_C_pairwise_plus_E11 E26_C_pairwise_plus_E11
filter_e11 04_predictions/E26_safe_groupwise_candidate_ranking/E26_D_group_expert_ranking_only 04_predictions/E26_safe_groupwise_candidate_ranking/E26_D_expert_plus_E11 E26_D_expert_plus_E11
filter_e11 04_predictions/E26_safe_groupwise_candidate_ranking/E26_E_safe_gated_ranking_only 04_predictions/E26_safe_groupwise_candidate_ranking/E26_E_safe_plus_E11 E26_E_safe_plus_E11
$PY 10_scripts/postprocess/eucalyptus_crown_feature_postprocess.py --experiment-id E26_E_safe_plus_E11_plus_E23 --input-pred 04_predictions/E26_safe_groupwise_candidate_ranking/E26_E_safe_plus_E11 --output-pred 04_predictions/E26_safe_groupwise_candidate_ranking/E26_E_safe_plus_E11_plus_E23 --image-dir 01_data/benchmark_v1/images --mode boundary_refine --feature-log 05_metrics/E26_safe_groupwise_candidate_ranking/E26_E_boundary_log.csv --closing-radius 3 --opening-radius 2

TEST=01_data/yolo_detection_v2_single_class/test.txt
EVAL=05_metrics/E26_safe_groupwise_candidate_ranking/eval
eval_one() {
  $PY 10_scripts/e25/e25_05_eval_selected_masks.py --experiment-id "$1" --method "$1" --pred-dir "$2" --test-list "$TEST" --output-dir "$EVAL"
}
eval_one E13_D_region_test 04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12
eval_one E26_A_e25_absolute_plus_E11 04_predictions/E25_iou_aware_candidate_selection/E25_B_candidate_selection_plus_E11
eval_one E26_B_delta_plus_E11 04_predictions/E26_safe_groupwise_candidate_ranking/E26_B_delta_plus_E11
eval_one E26_C_pairwise_plus_E11 04_predictions/E26_safe_groupwise_candidate_ranking/E26_C_pairwise_plus_E11
eval_one E26_D_expert_plus_E11 04_predictions/E26_safe_groupwise_candidate_ranking/E26_D_expert_plus_E11
eval_one E26_E_safe_plus_E11_plus_E23 04_predictions/E26_safe_groupwise_candidate_ranking/E26_E_safe_plus_E11_plus_E23

for EXP in E26_B_delta_plus_E11 E26_C_pairwise_plus_E11 E26_D_expert_plus_E11 E26_E_safe_plus_E11_plus_E23; do
  $PY 10_scripts/analysis/classify_errors.py --summary-candidates "$EVAL/${EXP}_summary.csv" --prediction-root 04_predictions/E26_safe_groupwise_candidate_ranking --prediction-dir-override "04_predictions/E26_safe_groupwise_candidate_ranking/${EXP}" --test-list "$TEST" --output-dir "07_error_analysis/E26_safe_groupwise_candidate_ranking/${EXP}" --paper-vis-dir "06_visualizations/E26_safe_groupwise_candidate_ranking/error_cases/${EXP}" --final-table "$EVAL/${EXP}_error_table.csv" --max-cases-per-type 10
done
$PY 10_scripts/e26/e26_03_summarize_results.py
echo "E26 full pipeline completed"
