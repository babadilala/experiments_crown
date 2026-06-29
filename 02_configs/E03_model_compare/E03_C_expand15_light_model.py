# Experiment: E03_C_expand15_light_model
# Purpose: reserve a lightweight model baseline for optional later comparison.
# Dataset: benchmark_v1
# Compared with: E03_A_expand15_sam2, E03_B_expand15_cellpose_sam
# Main variable: model = light_model; actual bbox strategy selected from E02 = raw_box

experiment_id = "E03_C_expand15_light_model"
dataset_version = "benchmark_v1"
model_name = "light_model"
box_strategy = "raw_box"
status = "planned"
prediction_dir = "04_predictions/E03_C_expand15_light_model"
run_dir = "03_runs/crown_E03_C_expand15_light_model"
