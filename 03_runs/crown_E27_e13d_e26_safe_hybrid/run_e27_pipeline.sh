#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/yongjian/treedeeplearning/jiajiang/experiment/experiments_crown"
PY="/home/yongjian/anaconda3/envs/dl-cuda13/bin/python"
cd "$ROOT"
mkdir -p 04_predictions/E27_e13d_e26_safe_hybrid 05_metrics/E27_e13d_e26_safe_hybrid/{selector,eval} 06_visualizations/E27_e13d_e26_safe_hybrid 07_error_analysis/E27_e13d_e26_safe_hybrid 08_weights/checkpoints/E27_e13d_e26_safe_hybrid 09_reports
exec > >(tee -a 03_runs/crown_E27_e13d_e26_safe_hybrid/log.txt) 2>&1
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
$PY 10_scripts/e27/e27_01_train_gpu_hybrid_ranker.py --force
$PY 10_scripts/e27/e27_02_build_e13_hybrid_masks.py --force
TEST=01_data/yolo_detection_v2_single_class/test.txt
EVAL=05_metrics/E27_e13d_e26_safe_hybrid/eval
eval_one() {
  $PY 10_scripts/e25/e25_05_eval_selected_masks.py --experiment-id "$1" --method "$1" --pred-dir "$2" --test-list "$TEST" --output-dir "$EVAL"
}
eval_one E27_A_e13d_region_test 04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12
eval_one E27_B_e13d_plus_e26_hgb_safe 04_predictions/E27_e13d_e26_safe_hybrid/E27_B_e13d_plus_e26_hgb_safe
eval_one E27_C_e13d_plus_gpu_safe 04_predictions/E27_e13d_e26_safe_hybrid/E27_C_e13d_plus_gpu_safe
eval_one E27_D_e13d_plus_hgb_gpu_consensus 04_predictions/E27_e13d_e26_safe_hybrid/E27_D_e13d_plus_hgb_gpu_consensus
for EXP in E27_B_e13d_plus_e26_hgb_safe E27_C_e13d_plus_gpu_safe E27_D_e13d_plus_hgb_gpu_consensus; do
  $PY 10_scripts/analysis/classify_errors.py --summary-candidates "$EVAL/${EXP}_summary.csv" --prediction-root 04_predictions/E27_e13d_e26_safe_hybrid --prediction-dir-override "04_predictions/E27_e13d_e26_safe_hybrid/${EXP}" --test-list "$TEST" --output-dir "07_error_analysis/E27_e13d_e26_safe_hybrid/${EXP}" --paper-vis-dir "06_visualizations/E27_e13d_e26_safe_hybrid/error_cases/${EXP}" --final-table "$EVAL/${EXP}_error_table.csv" --max-cases-per-type 10
done
$PY 10_scripts/e27/e27_03_summarize.py
echo "E27 pipeline completed"
