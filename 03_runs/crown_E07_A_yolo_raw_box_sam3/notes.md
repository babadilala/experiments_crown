# E07_A YOLO Raw Box + SAM3

Status: planned.

Local check:

- SAM3 source exists outside `experiments_crown`.
- SAM3 checkpoint exists outside `experiments_crown`: `sam3.pt`.
- `dl-cuda13` does not import `sam3` by default, but import works when `PYTHONPATH` includes the local SAM3 source directory.

Reason not run yet:

- A benchmark_v1-compatible SAM3 instance-output script still needs to be implemented and validated.
- SAM3 output is text-prompt driven and may need prompt/threshold calibration before full 155-image evaluation.

Planned prompts:

- `tree crown`
- `eucalyptus crown`
- `eucalyptus tree crown`
