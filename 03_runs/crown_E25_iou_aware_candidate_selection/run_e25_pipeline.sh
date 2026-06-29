#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/yongjian/treedeeplearning/jiajiang/experiment/experiments_crown"
PY="/home/yongjian/anaconda3/envs/dl-cuda13/bin/python"
LIMIT=0
FORCE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --limit-images|--limit_images) LIMIT="$2"; shift 2 ;;
    --force) FORCE=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

cd "$ROOT"
mkdir -p 03_runs/crown_E25_iou_aware_candidate_selection \
  04_predictions/E25_iou_aware_candidate_selection \
  05_metrics/E25_iou_aware_candidate_selection/eval \
  06_visualizations/E25_iou_aware_candidate_selection \
  07_error_analysis/E25_iou_aware_candidate_selection \
  08_weights/checkpoints/E25_iou_aware_candidate_selection

LOG="03_runs/crown_E25_iou_aware_candidate_selection/log.txt"
exec > >(tee -a "$LOG") 2>&1

FORCE_ARGS=()
[[ "$FORCE" -eq 1 ]] && FORCE_ARGS=(--force)

$PY 10_scripts/e25/e25_00_scan_project.py --root . --out 03_runs/crown_E25_iou_aware_candidate_selection/00_project_scan.txt

if [[ "$LIMIT" -gt 0 ]]; then
  echo "E25 dry-run: ${LIMIT} image(s) per split"
  $PY 10_scripts/e25/e25_01_generate_candidates.py --limit-images "$LIMIT" "${FORCE_ARGS[@]}"
  $PY 10_scripts/e25/e25_02_build_candidate_table.py --limit-images "$LIMIT" --output-csv 05_metrics/E25_iou_aware_candidate_selection/candidate_table_dry.csv "${FORCE_ARGS[@]}"
  $PY 10_scripts/e25/e25_03_train_iou_selector.py \
    --candidate-table 05_metrics/E25_iou_aware_candidate_selection/candidate_table_dry.csv \
    --model-dir 08_weights/checkpoints/E25_iou_aware_candidate_selection/dry_run \
    --output-dir 05_metrics/E25_iou_aware_candidate_selection/selector_dry "${FORCE_ARGS[@]}"
  $PY 10_scripts/e25/e25_04_apply_selector.py \
    --scored-table 05_metrics/E25_iou_aware_candidate_selection/selector_dry/candidate_table_scored.csv \
    --output-root 04_predictions/E25_iou_aware_candidate_selection/dry_run "${FORCE_ARGS[@]}"
  echo "E25 dry-run completed. Full evaluation intentionally skipped for limited split."
  exit 0
fi

$PY 10_scripts/e25/e25_01_generate_candidates.py "${FORCE_ARGS[@]}"
$PY 10_scripts/e25/e25_02_build_candidate_table.py "${FORCE_ARGS[@]}"
$PY 10_scripts/e25/e25_03_train_iou_selector.py "${FORCE_ARGS[@]}"
$PY 10_scripts/e25/e25_04_apply_selector.py "${FORCE_ARGS[@]}"

$PY 10_scripts/postprocess/filter_sam2_masks.py \
  --experiment-id E25_B_candidate_selection_plus_E11 \
  --input-pred 04_predictions/E25_iou_aware_candidate_selection/E25_A_candidate_selection_only \
  --output-pred 04_predictions/E25_iou_aware_candidate_selection/E25_B_candidate_selection_plus_E11 \
  --bbox-dir 04_predictions/E12_small_tree_recall_enhancement/E12_B_small_box_keep_strategy_yolo/bboxes \
  --image-dir 01_data/benchmark_v1/images --min-mask-area 80 --max-mask-area 25000 \
  --min-mask-box-ratio 0.12 --max-mask-box-ratio 0.98 --min-solidity 0.35 \
  --max-aspect-ratio 4.0 --min-yolo-conf 0.25 --conf-area-joint \
  --save-filter-log 05_metrics/E25_iou_aware_candidate_selection/E25_B_filter_log.csv

$PY 10_scripts/postprocess/eucalyptus_crown_feature_postprocess.py \
  --experiment-id E25_C_candidate_selection_plus_E11_plus_E23 \
  --input-pred 04_predictions/E25_iou_aware_candidate_selection/E25_B_candidate_selection_plus_E11 \
  --output-pred 04_predictions/E25_iou_aware_candidate_selection/E25_C_candidate_selection_plus_E11_plus_E23 \
  --image-dir 01_data/benchmark_v1/images --mode boundary_refine \
  --feature-log 05_metrics/E25_iou_aware_candidate_selection/E25_C_boundary_feature_log.csv \
  --closing-radius 3 --opening-radius 2

TEST_LIST="01_data/yolo_detection_v2_single_class/test.txt"
EVAL="05_metrics/E25_iou_aware_candidate_selection/eval"
$PY 10_scripts/e25/e25_05_eval_selected_masks.py --experiment-id E13_D_region_test --method E13_D_baseline --pred-dir 04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12 --test-list "$TEST_LIST" --output-dir "$EVAL"
$PY 10_scripts/e25/e25_05_eval_selected_masks.py --experiment-id E23_region_test --method E23_baseline_optional --pred-dir 04_predictions/E23_crown_boundary_refinement --test-list "$TEST_LIST" --output-dir "$EVAL"
$PY 10_scripts/e25/e25_05_eval_selected_masks.py --experiment-id E25_A_candidate_selection_only --method E25_A_candidate_selection_only --pred-dir 04_predictions/E25_iou_aware_candidate_selection/E25_A_candidate_selection_only --test-list "$TEST_LIST" --output-dir "$EVAL"
$PY 10_scripts/e25/e25_05_eval_selected_masks.py --experiment-id E25_B_candidate_selection_plus_E11 --method E25_B_candidate_selection_plus_E11 --pred-dir 04_predictions/E25_iou_aware_candidate_selection/E25_B_candidate_selection_plus_E11 --test-list "$TEST_LIST" --output-dir "$EVAL"
$PY 10_scripts/e25/e25_05_eval_selected_masks.py --experiment-id E25_C_candidate_selection_plus_E11_plus_E23 --method E25_C_candidate_selection_plus_E11_plus_E23 --pred-dir 04_predictions/E25_iou_aware_candidate_selection/E25_C_candidate_selection_plus_E11_plus_E23 --test-list "$TEST_LIST" --output-dir "$EVAL"
$PY 10_scripts/e25/e25_05_eval_selected_masks.py --experiment-id E25_D_oracle_upper_bound --method E25_D_oracle_upper_bound_analysis_only --pred-dir 04_predictions/E25_iou_aware_candidate_selection/E25_D_oracle_upper_bound --test-list "$TEST_LIST" --output-dir "$EVAL"

$PY 10_scripts/analysis/classify_errors.py --summary-candidates 05_metrics/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12_summary.csv --prediction-root 04_predictions/E13_combined_best_strategy --prediction-dir-override 04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12 --test-list "$TEST_LIST" --output-dir 07_error_analysis/E25_iou_aware_candidate_selection/E13_D_region_test --paper-vis-dir 06_visualizations/E25_iou_aware_candidate_selection/error_cases/E13_D_region_test --final-table "$EVAL/E13_D_region_test_error_table.csv" --max-cases-per-type 10
$PY 10_scripts/analysis/classify_errors.py --summary-candidates 05_metrics/E23_crown_boundary_refinement/E23_crown_boundary_refinement_summary.csv --prediction-root 04_predictions --prediction-dir-override 04_predictions/E23_crown_boundary_refinement --test-list "$TEST_LIST" --output-dir 07_error_analysis/E25_iou_aware_candidate_selection/E23_region_test --paper-vis-dir 06_visualizations/E25_iou_aware_candidate_selection/error_cases/E23_region_test --final-table "$EVAL/E23_region_test_error_table.csv" --max-cases-per-type 10
for EXP in E25_A_candidate_selection_only E25_B_candidate_selection_plus_E11 E25_C_candidate_selection_plus_E11_plus_E23 E25_D_oracle_upper_bound; do
  $PY 10_scripts/analysis/classify_errors.py --summary-candidates "$EVAL/${EXP}_summary.csv" --prediction-root 04_predictions/E25_iou_aware_candidate_selection --prediction-dir-override "04_predictions/E25_iou_aware_candidate_selection/${EXP}" --test-list "$TEST_LIST" --output-dir "07_error_analysis/E25_iou_aware_candidate_selection/${EXP}" --paper-vis-dir "06_visualizations/E25_iou_aware_candidate_selection/error_cases/${EXP}" --final-table "$EVAL/${EXP}_error_table.csv" --max-cases-per-type 10
done

$PY 10_scripts/e25/e25_06_visualize_cases.py
$PY 10_scripts/e25/e25_07_summarize_results.py
echo "E25 full pipeline completed."
