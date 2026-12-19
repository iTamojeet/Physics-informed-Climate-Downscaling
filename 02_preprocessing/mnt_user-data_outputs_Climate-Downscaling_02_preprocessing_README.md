# Stage 2: Preprocessing

Author: Tamojeet Pal, @iTamojeet

Turns the raw tiles into the arrays the model trains on: one merged rainfall cube, a land mask, the coarse input, terrain, patch locations and the train, validation and test split.

Run from this folder: `python preprocess.py`. It needs a few GB of memory and writes to `data/processed/`.

## What it does, in order

1. **Merge tiles.** Reads every CHIRPS tile in sorted order, crops the extra east column, and stacks them into one array of shape (8035 days, 160, 200). Sorted file order is chronological (checked in stage 1).
2. **Land mask.** Pixels that are never finite are the ocean. Ocean pixels are set to zero and recorded in `land_mask.npy`. The script asserts the invalid pattern is identical on every day, and that no land pixel has negative rainfall. Land is 88.3 percent of the domain.
3. **Coarsen.** Averages each 5 by 5 block of fine pixels into one coarse pixel, giving the 32 by 40 coarse input. The average is mask-aware (only land pixels count), so coastal blocks are not pulled down by ocean zeros. It also stores each block's land fraction.
4. **Terrain.** Reads the SRTM grid, sets ocean to zero.
5. **Patches.** Training uses windows of 8 by 8 coarse blocks (40 by 40 fine pixels), stride 4 blocks, kept only when at least 80 percent is land. 54 patches pass.
6. **Split and normalisation.** Chronological: train 2001-2016 (5844 days), validation 2017-2018 (730), test 2019-2022 (1461). Normalisation statistics are computed on training land pixels only to avoid leakage: log1p rainfall mean 0.653, standard deviation 1.211; elevation mean 450.5 m, standard deviation 923.9 m.

## Outputs (in `data/processed/`)

| File | Contents |
|---|---|
| `chirps_daily.npy` | (8035, 160, 200) rainfall in mm/day, ocean = 0 |
| `land_mask.npy` | (160, 200) boolean |
| `coarse_daily.npy` | (8035, 32, 40) block-mean rainfall in mm/day |
| `coarse_valid.npy` | (32, 40) land fraction of each block |
| `dem.npy` | (160, 200) elevation in metres |
| `patches.npy` | (54, 2) top-left coarse coordinates of patches |
| `meta.json` | split day ranges, normalisation statistics, patch settings |

Day index i is the date 2001-01-01 plus i days.

## Why these choices

- **Log transform later, not here.** Arrays stay in mm/day so physical quantities (conservation, extremes) are computed in real units; the model applies log1p internally.
- **Mask-aware coarsening.** Without it, a coastal block that is half ocean would look half as rainy, and the conservation target would be wrong.
- **Chronological split.** Neighbouring days are strongly correlated, so a random split would leak information from training into testing.
- **Patches rather than the whole map.** Many more training examples, and the model, being fully convolutional, can run on the whole domain at test time.

## Known limitation

All splits cover the same region, so the test years measure temporal generalisation, not spatial.
