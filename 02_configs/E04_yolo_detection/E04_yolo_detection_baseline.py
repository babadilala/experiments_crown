"""
Experiment: E04_yolo_detection_baseline
Purpose: Train a two-class YOLO detection baseline for eucalyptus crown boxes.
Dataset: benchmark_v1 exported to yolo_detection_v1
Compared with: manual benchmark bbox labels
Main variable: YOLO predicted boxes with classes eucalyptus and eucalyptus_truncated
"""

experiment_id = "E04_yolo_detection_baseline"
dataset_yaml = "01_data/yolo_detection_v1/dataset.yaml"
model = "/home/yongjian/treedeeplearning/jiajiang/scripts_jiajiang1/eucalyptus_obb_project/yolo26n.pt"
epochs = 100
imgsz = 512
batch = 8
device = "0"
prediction_dir = "04_predictions/E04_yolo_detection_baseline"
metrics_dir = "05_metrics/E04_yolo_detection"
visualization_dir = "06_visualizations/E04_yolo_detection"
