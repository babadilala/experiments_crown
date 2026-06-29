"""
Experiment: E14_A_yolo_ciou_nwd_train
Purpose: Train YOLO with CIoU+NWD bbox regression loss for dense/small crown detection.
Dataset: yolo_detection_v1 / benchmark_v1
Compared with: E04_yolo_detection_baseline and E13 final pipeline
Main variable: bbox loss = 0.5 * CIoU + 0.5 * NWD
"""

experiment_id = "E14_A_yolo_ciou_nwd_train"
dataset_yaml = "01_data/yolo_detection_v1/dataset.yaml"
model = "/home/yongjian/treedeeplearning/jiajiang/scripts_jiajiang1/eucalyptus_obb_project/yolo26n.pt"
epochs = 100
imgsz = 512
batch = 8
device = "0"
bbox_loss = "ciou_nwd"
nwd_constant = 12.8
ciou_weight = 0.5
nwd_weight = 0.5
prediction_dir = "04_predictions/E14_A_yolo_ciou_nwd_train_yolo"
metrics_dir = "05_metrics/E14_yolo_nwd_loss_optimization"
visualization_dir = "06_visualizations/E14_yolo_nwd_loss_optimization"

