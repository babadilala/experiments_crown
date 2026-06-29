# E05_C YOLO Expand15 Box + SAM2

Purpose: evaluate whether a 15% expansion compensates for YOLO box truncation or undersizing.

Unique variable: YOLO predicted boxes expanded by 15% before SAM2 prompting.

Status: finished.

Main result: IoU=0.792900, Dice=0.882095, Precision=0.880747, Recall=0.797618, F1=0.837124, truncation_errors=682.

Conclusion: 15% expansion did not improve over YOLO raw boxes in this run.
