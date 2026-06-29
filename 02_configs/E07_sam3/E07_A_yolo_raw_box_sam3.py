"""
Experiment: E07_A_yolo_raw_box_sam3
Purpose: Planned YOLO + SAM3 box/text prompt segmentation experiment.
Dataset: benchmark_v1
Compared with: E06_A_yolo_raw_box_sam2
Main variable: segmentation model changed from SAM2 to SAM3 with text prompts
"""

experiment_id = "E07_A_yolo_raw_box_sam3"
bbox_dir = "04_predictions/E04_yolo_detection_baseline/bboxes"
box_strategy = "yolo_raw_box"
model_name = "sam3"
text_prompts = ["tree crown", "eucalyptus crown", "eucalyptus tree crown"]
sam3_source_dir = "/home/yongjian/treedeeplearning/jiajiang/数据标注外包/夹江桉树林正射202306_Clip2_tiles_512_jpg---OK/sam3_official_source/sam3-main"
sam3_checkpoint = "/home/yongjian/treedeeplearning/jiajiang/数据标注外包/夹江桉树林正射202306_Clip2_tiles_512_jpg---OK/sam3_modelscope_weights/sam3.pt"
