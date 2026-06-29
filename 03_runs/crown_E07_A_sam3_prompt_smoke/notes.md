# E07_A SAM3 Prompt Smoke Test

Purpose: run a 5-image SAM3 text-prompt smoke test before full YOLO raw box + SAM3 evaluation.

Prompts:

- `tree crown`
- `eucalyptus crown`
- `eucalyptus tree crown`

Mode: `full_image`

Status: finished.

Results:

- 5 first-list images with the three requested prompts returned 0 masks.
- 10 mixed images with processor threshold lowered to 0.0 produced F1=0.561798, Precision=0.988701, Recall=0.392377.
- Tiny YOLO crop test on 2 images, first 5 boxes each, produced 0 masks.

Decision:

- Do not run full YOLO raw box + SAM3 yet.
- Next step should be prompt/API calibration, especially broader prompts and SAM3 geometric prompt API.
