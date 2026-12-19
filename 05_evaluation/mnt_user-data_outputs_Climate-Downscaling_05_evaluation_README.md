# Stage 5: Evaluation

Author: Tamojeet Pal, @iTamojeet

Scores every trained model, plus the two baselines, on the held-out test years (2019-2022, 1461 days), and produces the figures used in the root README.

## Running it

1. Download the Drive checkpoints folder and place it here as `checkpoints/<variant>/latest.pt` and `best.pt`. Checkpoints are not committed to git.
2. From this folder: `python evaluate.py`.

Options: `--ckpt <folder>` to evaluate a different checkpoint folder, `--tag <name>` to add a suffix to output files (so runs on different checkpoint sets do not overwrite each other), `--split val` to evaluate validation years.

The script runs the model over the full 160 by 200 domain for every test day (fully convolutional), applies the hard constraint where the checkpoint was trained with it, and computes all metrics on land pixels. It works on a Mac using MPS or CPU in a few minutes, and builds the generator with the upsampling type stored in each checkpoint.

## Outputs

- `results/test_results.json`: every metric for every model, for all days and for the monsoon months (JJAS), and for both `latest` and `best` checkpoints.
- `figures/maps.png`: truth, baselines and each model on the wettest monsoon day of the test set.
- `figures/spectrum.png`: radially averaged power spectra.
- `figures/tradeoff.png`: pixel error against recovered detail, annotated with conservation error.

## Metrics

All in mm/day unless stated, land pixels only.

| Metric | Meaning | Ideal |
|---|---|---|
| rmse, mae | Pixel error | low |
| conservation | Mean absolute difference between block mean of prediction and the coarse input | 0 |
| p95_bias_pct, p99_bias_pct | Error in the heavy-rain tail of wet pixels, percent of truth | 0 |
| wet_freq_ratio | Wet-pixel fraction, prediction over truth | 1 |
| subcoarse_power | Spectral energy finer than the input can show, prediction over truth | 1 |
| grad_ratio | Mean local pixel-to-pixel change, prediction over truth | 1 |
| lattice_ratio | Peak-to-background power at the 5-pixel repeat frequencies, relative to truth | 1 |
| edge_ratio | Jump across block borders over jump inside blocks, relative to truth | 1 |

`edge_ratio` is undefined (shown as infinity) for the nearest baseline because it has exactly zero change inside blocks. The divide-by-zero warning is expected.

## What the evaluation found

- The hard-constrained models conserve mass to numerical precision. `mse_hard` is the cleanest result: its lattice ratio is 1.17 and edge ratio 1.05, so its texture numbers are not inflated.
- The adversarial models have lattice ratios of 3.4 to 4.4: a repeating 5-pixel artefact, visible in the maps. Their texture statistics are therefore not trusted.
- The hard conservation layer does not create block-border steps (edge ratios 1.05 for `mse_hard` against 1.13 for plain `mse`).
- Test results track validation results within about 2 to 4 percent, with the same ordering.
- `best.pt` checkpoints for the hard variants (iteration 2000) beat bicubic on RMSE only because they are close to untrained; they show lattice ratios of about 3 and low texture. Use `latest.pt`.

## Why more than RMSE

RMSE favours blurry output (the double penalty) and cannot detect artefacts. The extra metrics were added one at a time, each in response to something the previous set failed to reveal: the nearest baseline fooling the spectrum metric, then the visible lattice in the maps. See `docs/METHODOLOGY.md`.

## Limitations of this evaluation

- Single training seed, no confidence intervals.
- Scored against CHIRPS, not independent gauges.
- Inputs are coarsened CHIRPS, not real ERA5.
- The same region and a temporal split only.
