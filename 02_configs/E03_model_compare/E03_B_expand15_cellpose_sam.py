# Experiment: E03_B_expand15_cellpose_sam
# Purpose: compare Cellpose-SAM with SAM2 under the same bbox strategy.
# Dataset: benchmark_v1
# Compared with: E03_A_expand15_sam2, E03_C_expand15_light_model
# Main variable: model = Cellpose-SAM; actual bbox strategy selected from E02 = raw_box

experiment_id = "E03_B_expand15_cellpose_sam"
dataset_version = "benchmark_v1"
model_name = "cellpose_sam"
box_strategy = "raw_box"
prediction_dir = "04_predictions/E03_B_expand15_cellpose_sam"
run_dir = "03_runs/crown_E03_B_expand15_cellpose_sam"
cellpose_sam_weight_dir = "08_weights/pretrained/cellpose_sam"
