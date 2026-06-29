"""
Experiment: E20_rgb_vegetation_index_filter
Purpose: 利用RGB派生ExG/VARI、绿色比例和阴影比例过滤裸土、阴影和林间空隙假阳性。
Dataset: benchmark_v1
Compared with: E13_D_best_E10_plus_E11_plus_E12
Main variable: rgb_vegetation_filter
"""

experiment_id = "E20_rgb_vegetation_index_filter"
input_prediction_dir = "04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12"
mode = "vegetation"
dataset_version = "benchmark_v1"
