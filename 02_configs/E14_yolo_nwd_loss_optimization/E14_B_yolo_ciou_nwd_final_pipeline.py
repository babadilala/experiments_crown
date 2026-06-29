"""
Experiment: E14_B_yolo_ciou_nwd_final_pipeline
Purpose: Feed YOLO-CIoU+NWD predicted boxes into the E13 final SAM2+E12+E11 pipeline.
Dataset: benchmark_v1
Compared with: E13_D_best_E10_plus_E11_plus_E12
Main variable: upstream YOLO checkpoint trained with CIoU+NWD
"""

experiment_id = "E14_B_yolo_ciou_nwd_final_pipeline"
source_yolo_experiment = "E14_A_yolo_ciou_nwd_train"
status = "planned"

