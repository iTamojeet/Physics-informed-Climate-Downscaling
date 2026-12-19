# Physics-Informed Climate Downscaling

Mass-conserving precipitation super-resolution for eastern India: coarse 0.25 degree rainfall maps go in, 0.05 degree maps come out, and the rainfall total of every coarse cell is preserved.

Author: Tamojeet Pal, @iTamojeet

This is Project 5 of an eight-project GeoAI portfolio. Like the other projects, it is built around one testable question rather than a leaderboard score.

---

## The idea in plain words

Weather models and reanalyses such as ERA5 describe rainfall on grids roughly 30 km wide. A single cell cannot see a ridge, a valley or a coastline, so it cannot say where inside that 30 km the rain actually fell. **Downscaling** is the job of producing a finer map that is consistent with the coarse one.

Machine learning is attractive here because running a regional weather model for every day and every region is very expensive, while a trained network produces a fine map in milliseconds. But a network that simply "sharpens" an image can quietly invent rain or delete it. Physically, the water in a coarse cell should be the same before and after sharpening. That requirement is called **mass conservation**.

The question this project asks:

> Can a neural super-resolution model add realistic fine-scale rainfall detail while conserving the rainfall mass of the coarse input, and is it better to enforce that conservation as a soft penalty in the loss, as a hard constraint built into the network, or not at all?

## What we built

- A 5x super-resolution pipeline on daily CHIRPS rainfall (2001-2022), eastern India and Bangladesh (lon 82-92 E, lat 20-28 N).
- The training task is "coarsen then recover": CHIRPS at 0.05 degree is block-averaged to 0.25 degree, and the model must reconstruct the original. This is the only way to have a verifiable fine-scale ground truth.
- One shared generator (an SRResNet-style network that also sees terrain height from SRTM) trained under five different loss and constraint settings, so that only the physics treatment changes between runs.
- An evaluation suite that goes beyond RMSE, because RMSE rewards blurry output. It measures conservation error, extreme-rain bias, wet-day frequency, spectral detail and two artefact detectors.

## Headline findings

Evaluated on held-out years 2019-2022 against CHIRPS (single training seed, so treat small gaps as noise):

1. **The hard conservation layer works exactly.** Block-mass error is below 2e-5 mm/day, against 0.26 mm/day for bicubic interpolation. Models without the layer leak more mass than bicubic (0.37-0.39 mm/day, and about 0.8-0.9 in the monsoon months).
2. **The best clean result is `mse_hard`.** Compared with bicubic it has about 6 percent lower MAE, a 99th-percentile rain bias of -2.7 percent instead of -10.5 percent, and a wet-day frequency ratio of 1.08 instead of 1.25. Its texture numbers are not inflated by artefacts.
3. **The price is pixel error.** RMSE is 3.60 against 3.19 for bicubic, about 13 percent worse. No learned model beats bicubic on RMSE at the final checkpoint.
4. **The adversarial (GAN) variants are not trustworthy on texture.** They show a periodic 5-pixel lattice artefact, 3.4-4.4 times stronger than in the real data, which inflates their apparent detail. We do not claim realistic fine-scale texture from them.
5. **A soft penalty helps but is not exact.** With a weight of 1 it cuts conservation error by about 64 percent but never reaches zero.

## Results

All numbers are test years (2019-2022), all 1461 days, using each model's final checkpoint. Lower is better for RMSE, MAE and conservation; the ideal for the ratios is 1.0 and for p99 bias is 0.

| Model | RMSE | MAE | Conservation | p99 bias | Wet-day freq | Sub-coarse power | Gradient ratio | Lattice ratio |
|---|---|---|---|---|---|---|---|---|
| nearest | 3.57 | 1.24 | 0.000 | -10.0% | 1.21 | 0.48 | 0.32 | 0.32 |
| bicubic | 3.19 | 1.14 | 0.263 | -10.5% | 1.25 | 0.23 | 0.34 | 0.94 |
| mse | 3.32 | 1.04 | 0.371 | -4.7% | 1.06 | 0.35 | 0.41 | 1.19 |
| mse_hard | 3.60 | 1.07 | 0.000 | -2.7% | 1.08 | 0.69 | 0.57 | 1.17 |
| gan | 4.02 | 1.23 | 0.388 | +3.0% | 1.08 | 0.87 | 0.83 | 3.36 |
| gan_soft_l1 | 3.83 | 1.21 | 0.139 | -0.7% | 1.07 | 0.80 | 0.86 | 4.07 |
| gan_hard | 3.58 | 1.14 | 0.000 | -3.3% | 1.06 | 0.67 | 0.78 | 4.41 |

Units: RMSE, MAE and conservation are mm/day. Every metric is defined in `05_evaluation/README.md` and the glossary.

![Maps](05_evaluation/figures/maps.png)

*Figure 1. One heavy monsoon day (2020-06-25) from the test set. Top row: truth, the coarse input replicated (nearest), bicubic and the unconstrained GAN. Bottom row: GAN with hard constraint, GAN with soft constraint, MSE-only and MSE with hard constraint. Bicubic and the MSE model are smooth; the GAN variants show a faint regular lattice that is the artefact flagged by the lattice ratio above.*

![Spectrum](05_evaluation/figures/spectrum.png)

*Figure 2. Radially averaged power spectra. The dashed line marks the finest scale the 0.25 degree input could represent. Bicubic and the MSE model lose about five times the power of the real data at the finest scales; the adversarial models stay close to the truth, but part of that is the lattice artefact.*

![Trade-off](05_evaluation/figures/tradeoff.png)

*Figure 3. Pixel error against recovered detail. Moving from bicubic towards the GAN, detail rises and RMSE worsens together. The annotation under each name is the conservation error.*

## What this project does not show

Read `docs/METHODOLOGY.md` for the full discussion. The short version:

- The model was trained and tested on coarsened CHIRPS. We did **not** test it on real ERA5 input (stage 6 was not run), so the gap between the clean experiment and real-world use is unmeasured.
- The target is CHIRPS, itself a satellite and gauge blend that borrows fine-scale structure from a climatology. We are reproducing CHIRPS, not an independent measurement of rain.
- The effective resolution is 0.05 degree (about 5 km), not 1 km.
- One region, one training seed, no uncertainty estimates.

## Repository layout

```
01_data_acquisition/   download CHIRPS, SRTM and (unfinished) ERA5; verify the tiles
02_preprocessing/      merge tiles, land mask, coarsen, patches, splits, normalisation
03_baselines/          nearest and bicubic reference results
04_training/           train.py - all five model variants (run on Colab GPU)
05_evaluation/         evaluate.py - metrics, maps, spectra on the test years
06_generalisation/     planned ERA5 domain-gap test (not executed)
common/                metrics.py shared by training and evaluation
docs/                  METHODOLOGY.md and GLOSSARY.md
```

Each stage folder has its own README.

## Reproducing the pipeline

```
pip install -r requirements.txt
earthengine authenticate

cd 01_data_acquisition
python download_data.py dem
python download_data.py chirps
python verify_chirps.py

cd ../02_preprocessing && python preprocess.py
cd ../03_baselines && python bicubic.py && python bicubic.py val
```

Training runs on a Colab T4 (steps in `04_training/README.md`). Download the checkpoints into `05_evaluation/checkpoints/<variant>/` and run `python evaluate.py` there.

Large files (raw data, processed arrays, checkpoints, zip archives) are kept out of git.

## Data

- **CHIRPS v2 daily** (Funk et al., 2015), 0.05 degree, read through Google Earth Engine (`UCSB-CHG/CHIRPS/DAILY`). Land only.
- **SRTM elevation** (`USGS/SRTMGL1_003`), averaged to 0.05 degree and used as a terrain input.
- **ERA5 hourly precipitation** (Hersbach et al., 2020) was requested through the Copernicus CDS but the download stalled, so no reported result uses it.

## References and further reading

- Vandal et al. (2017), DeepSD: super-resolution for climate downscaling.
- Ledig et al. (2017), SRGAN: photo-realistic super-resolution with a GAN.
- Harder et al. (2023), Hard-constrained deep learning for climate downscaling.
- Mardani et al. (2023), Residual corrective diffusion for km-scale downscaling (CorrDiff).
- Odena, Dumoulin and Olah (2016), Deconvolution and checkerboard artifacts.
- Aitken et al. (2017), Checkerboard-artifact-free sub-pixel convolution.
- Funk et al. (2015), CHIRPS; Hersbach et al. (2020), ERA5.

## Licence

See `LICENSE`.
