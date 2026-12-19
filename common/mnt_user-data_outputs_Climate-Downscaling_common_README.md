# common

Author: Tamojeet Pal, @iTamojeet

Code shared between training and evaluation.

- `metrics.py`: the `evaluate()` function used by `04_training/train.py` for validation and by `05_evaluation/evaluate.py` for the test years. It returns RMSE, MAE, PSNR (fixed 100 mm/day peak), conservation error, p95 and p99 bias, wet-day frequency ratio and sub-coarse power, all in mm/day on land pixels. Block means are mask-aware, so coastal blocks are handled correctly.

The gradient, lattice and edge diagnostics live in `05_evaluation/evaluate.py` because they were added after training had finished. For Colab runs, upload `metrics.py` next to `train.py`.
