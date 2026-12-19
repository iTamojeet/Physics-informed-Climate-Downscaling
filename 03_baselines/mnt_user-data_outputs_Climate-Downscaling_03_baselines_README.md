# Stage 3: Baselines

Author: Tamojeet Pal, @iTamojeet

Establishes what a learned model has to beat: two non-learned ways of enlarging the coarse map.

Run from this folder: `python bicubic.py` (test years) or `python bicubic.py val` (validation years, every fourth day, the same days the training script scores). Results are written to `results/baselines_test.json` or `results/baselines_val.json`.

## The two baselines

- **Nearest.** Copies each coarse value into its 5 by 5 block. It conserves mass exactly and adds no detail; the map is blocky.
- **Bicubic.** Smooth interpolation between coarse values, clipped at zero. It gives a smooth map that looks natural but spreads rain out and does not conserve each block's mass.

## Results (test years, all days)

| | RMSE | MAE | Conservation | p99 bias | Wet-day freq |
|---|---|---|---|---|---|
| nearest | 3.57 | 1.24 | 0.000 | -10.0% | 1.21 |
| bicubic | 3.19 | 1.14 | 0.263 | -10.5% | 1.25 |

In the monsoon months (JJAS) bicubic's conservation error rises to 0.54 mm/day.

## What they tell us

- Interpolation underestimates heavy rain by about 10 percent and overestimates how often it rains by 20 to 25 percent, because smoothing spreads a storm into light rain over a wider area. These are the weaknesses a learned model can address.
- Bicubic is hard to beat on RMSE precisely because it is smooth. This is why the project reports many metrics and does not rely on RMSE alone.
- The nearest baseline scored higher than bicubic on "sub-coarse power" even though it contains no real detail. Block edges add high-frequency energy. This exposed a weakness in that metric and led to the artefact diagnostics in stage 5.

## Why baselines first

A deep model's numbers mean nothing without a reference. Interpolation is the method a practitioner would use by default, so it is the honest yardstick.
