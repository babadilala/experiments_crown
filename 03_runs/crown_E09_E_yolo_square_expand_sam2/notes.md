# E09_E YOLO Square Expand + SAM2

Purpose: test whether converting YOLO boxes into square prompts with 15% margin improves coverage and truncation errors.

Status: finished.

Main result: F1=0.802776, Recall=0.764088, truncation_errors=901.

Conclusion: square expansion is worse than the YOLO raw-box baseline and should not be selected.
