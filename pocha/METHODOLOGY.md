# Methodology, Design Decisions, Limitations and Next Steps

Author: Tamojeet Pal, @iTamojeet

This document explains why the project is designed the way it is, what alternatives were considered and why they were not used, where the approach falls short, and how it could be improved. It is written for a reader who knows some machine learning but not necessarily climate science.

---

## 1. The problem in plain words

Rainfall data come at very different sharpness. A reanalysis such as ERA5 gives a value for each cell of roughly 30 by 30 km. Real rain is far patchier than that: a monsoon cell can drop heavy rain on a hill slope and almost nothing on the plain a few kilometres away. A coarse cell only knows the average.

**Downscaling** means turning the coarse map into a finer one. There are three broad families:

- **Dynamical downscaling** runs a high-resolution regional weather model nested inside the coarse data. It is physically consistent, but one season of simulation can take days on a supercomputer.
- **Statistical downscaling** learns a relationship between coarse and fine data from past examples and applies it to new coarse data. It is cheap at prediction time.
- **Machine-learning downscaling** is a statistical method that uses neural networks to learn very flexible spatial relationships.

This project is machine-learning downscaling, with one extra ingredient: the network is made to respect a physical law.

### Why rainfall is hard

- **Zero-inflated.** On most days in most places it does not rain at all, so the data are dominated by zeros.
- **Heavy-tailed.** A few extreme days carry most of the total water and cause most of the damage. Getting averages right while missing extremes is a failure in practice.
- **Spatially intermittent.** Rain does not vary smoothly like temperature. It has sharp edges.
- **Terrain-dependent.** Hills force air upward and wring out rain, so elevation matters.

These properties explain several choices below: the log transform, the oversampling of wet patches, the terrain input and the extreme-value metrics.

## 2. Experimental design: coarsen, then recover

To judge a downscaling method you need the true fine-scale answer. For real ERA5 there is none at 5 km, so we create the task artificially:

1. Take CHIRPS rainfall at 0.05 degree (about 5 km). This is the "truth".
2. Average it into 5 by 5 blocks to get a 0.25 degree map (about 28 km). This is the "coarse input".
3. Ask the model to recover the 0.05 degree map from the coarse one plus terrain height.

**What this gives us.** A fair, checkable score, and a situation where mass conservation is exactly measurable: the average of the model's fine pixels inside a block should equal the coarse value.

**What it costs us.** The coarse input is a perfectly consistent average of the truth. Real ERA5 is not: it has its own biases, errors in where and when rain occurs, and a different effective resolution. A model that does well on the artificial task may do worse on real ERA5. This gap is the central limitation and the reason stage 6 was planned.

### Data split

The split is chronological, not random, so the model is never tested on days adjacent to ones it trained on.

| Split | Years | Days |
|---|---|---|
| Train | 2001-2016 | 5844 |
| Validation | 2017-2018 | 730 |
| Test | 2019-2022 | 1461 |

All tuning decisions used validation; the test years were looked at only for the final comparison. The split is temporal only: the same region appears in all three sets.

## 3. Data choices

- **CHIRPS rather than IMD gridded rainfall.** IMD's standard product is 0.25 degree, the same scale as our input, so it cannot serve as fine-scale truth. CHIRPS is 0.05 degree, global, and easy to access through Google Earth Engine.
- **CHIRPS is not perfect truth.** It blends satellite infrared estimates, gauge data and a high-resolution climatology. Part of its fine-scale pattern comes from that climatology, so the model partly learns to reproduce a product's habits.
- **Land only.** CHIRPS has no values over the ocean. About 11.7 percent of our domain (the northern Bay of Bengal) is permanently masked. Every metric and loss is computed on land pixels only, and the block averages are mask-aware so coastal blocks are not diluted by zeros.
- **SRTM terrain.** Elevation is given to the model at fine resolution (and block-averaged at coarse resolution) because orography shapes rainfall.
- **Domain.** 160 by 200 fine pixels (32 by 40 coarse blocks): eastern India, Bangladesh and the Himalayan foothills. It includes strong monsoon gradients and a mix of plains and hills.

## 4. The model

### Generator

An SRResNet-style network. The coarse rainfall (log-transformed) and coarse terrain enter a stack of eight residual blocks working on the small coarse grid. A sub-pixel convolution (PixelShuffle) then enlarges the feature map five times, the fine-resolution terrain map is attached, and two more convolutions produce the fine rainfall.

Why this shape: most of the computation happens on the cheap coarse grid, and the network learns the upsampling itself instead of being handed a blurry bicubic image to fix.

### Training details that matter

- **Loss in log space.** Rainfall is transformed with `log(1 + x)` and standardised, so that the many light-rain pixels and the few extreme ones both contribute. Without it, a few storm pixels dominate the loss.
- **Wet-patch oversampling.** 80 percent of training samples come from patches where the coarse mean rainfall exceeds 0.5 mm/day. Most days are dry, and uniform sampling would teach the network mostly about drizzle and zeros.
- **Patches.** The network trains on 8 by 8 coarse-block windows (40 by 40 fine pixels) with at least 80 percent land, and runs on the whole 32 by 40 domain at test time (it is fully convolutional).
- **EMA and cosine schedule.** An exponential moving average of the weights (decay 0.999) is used for validation and checkpoints, and the learning rate decays to zero. Both reduce noise from the final step.

### Five variants, one variable

| Variant | Adversarial loss | Soft physics loss | Hard constraint |
|---|---|---|---|
| mse | no | no | no |
| mse_hard | no | no | yes |
| gan | yes | no | no |
| gan_soft_l1 | yes | yes (weight 1) | no |
| gan_hard | yes | no | yes |

Everything else (architecture, data, schedule, seed) is identical, so differences come from the physics treatment.

### What "soft" and "hard" mean

Take one coarse cell worth 10 mm/day. Its 25 fine pixels must average to 10.

- **Soft constraint.** Add a penalty to the loss: the further the fine pixels' average is from 10, the bigger the penalty. The network is encouraged, not forced. In practice it gets close but not exact, and the penalty weight has to be tuned.
- **Hard constraint.** After the network produces its fine map, multiply every pixel in the block by the same factor, `10 / (current average)`. The average is now exactly 10 by construction, whatever the network learned. Because we only multiply, rain cannot go negative and dry pixels stay dry.

The hard version follows the idea of Harder et al. (2023). A small floor (1e-4 mm/day) prevents division by zero in blocks the network predicts as completely dry.

### Why a GAN at all

A network trained with MSE alone predicts the average of all fine patterns that could fit the coarse input, which is smooth. This "regression to the mean" is why MSE outputs look blurry. A GAN adds a second network (the discriminator) that tries to tell real fine maps from generated ones, pushing the generator towards sharper, more realistic output. The price is training instability and, as we found, artefacts.

## 5. Why this approach, and why not the others

| Alternative | What it does | Why we did not use it as the main method |
|---|---|---|
| Bicubic / nearest interpolation | Smooth or replicate the coarse values | Kept as baselines. No terrain, no learned structure; bicubic leaks mass, nearest has block edges. |
| Quantile mapping / bias correction | Adjusts the distribution of values at each cell | Fixes bias but adds no spatial detail. It is complementary and could correct ERA5 before downscaling (see next steps). |
| Dynamical downscaling (WRF and similar) | Physically simulates the atmosphere at fine scale | Most physically faithful, but far too expensive to run for 22 years of daily data in a student project. |
| Random forest / gradient boosting per pixel | Predicts each fine pixel from engineered features | Strong tabular baseline, but loses spatial structure unless neighbourhood features are hand-built; not tried. |
| U-Net | Encoder-decoder with skip connections | A reasonable alternative generator. Not tested; our super-resolution design does most work on the coarse grid and handles the 5x size change inside the network. |
| Diffusion models (for example CorrDiff) | Generate fine maps by iterative denoising | State of the art and naturally probabilistic, but training and sampling cost far exceed a free Colab T4. A strong future direction. |
| Transformers / neural operators | Global context, resolution-agnostic mappings | Need more data and compute than available; promising but unexplored here. |
| Soft physics loss only | Penalise conservation error | Implemented and compared. It is approximate and needs tuning; the hard layer is exact. |

The choice of SRResNet plus a conservation layer is the cheapest design that lets us answer the research question on free hardware: each run took about 5 minutes (MSE) or 10 minutes (GAN) on a Colab T4.

## 6. How we evaluate

RMSE and PSNR reward blurry output: a smooth map that is wrong in the right average way scores better than a sharp map whose rain cells are slightly misplaced (the "double penalty"). So we report several complementary measures, all on land pixels.

| Metric | What it tells you |
|---|---|
| RMSE, MAE | Overall pixel error in mm/day. MAE is less dominated by extremes. |
| Conservation | Average absolute difference between each block's fine-pixel mean and the coarse input. 0 is perfect. |
| p95 / p99 bias | Error in the heavy-rain tail on wet pixels. Negative means the model underestimates extremes. |
| Wet-day frequency ratio | How often it rains compared with truth. Above 1 means too much drizzle. |
| Sub-coarse power | Spectral energy at scales finer than the input could show, relative to truth. 1 is ideal. |
| Gradient ratio | Average local pixel-to-pixel change relative to truth. A blurry map is below 1. |
| Lattice ratio | Strength of a repeating 5-pixel pattern relative to truth. 1 is clean. |
| Edge ratio | Jump across block borders compared with inside blocks, relative to truth. 1 is clean. |

The last two exist because the first spectral metrics turned out to be fooled: a blocky map and a map with a periodic artefact both have extra high-frequency energy that is not real rain detail.

## 7. What we found and what it means

Full numbers are in the root README. In summary:

- **Exact conservation is achievable and cheap.** The hard layer drives the block-mass error to numerical precision. The soft loss reduces it by roughly two thirds but cannot eliminate it.
- **Conservation was not free of trade-offs in the unconstrained models.** The plain MSE and GAN models leak more mass than bicubic interpolation does, especially in the monsoon.
- **Pixel accuracy and realism pull in opposite directions.** Moving from bicubic through MSE and the hard variants to the GAN, texture and extreme-rain calibration improve while RMSE worsens. There is no model that wins everywhere.
- **No learned model beats bicubic on RMSE at the end of training.** The honest summary is that we trade a modest amount of pixel error for exact conservation, better extremes and better wet-day statistics.
- **The adversarial term did not produce a verified gain.** With the lattice artefact accounted for, `gan_hard` shows no clear advantage over `mse_hard`.

## 8. Pitfalls we hit, and what they taught us

- **Google Earth Engine request limits.** Exports of many daily bands failed as "too large". The download script now splits date ranges and halves them recursively until each request fits.
- **Tile widths and masked pixels.** Some downloaded tiles were 201 pixels wide instead of 200 (an extra column on the east edge), and ocean pixels came through as negative infinity. Preprocessing crops the extra column and builds a land mask from the permanently invalid pixels. Verification scripts check day counts, shapes and a monsoon-peak sanity test before anything else is trusted.
- **Checkpoint selection by RMSE is misleading.** `best.pt` was chosen by lowest validation RMSE, which prefers smooth, under-trained checkpoints. For the hard variants it picked iteration 2000, whose "better than bicubic" RMSE comes with almost no learned detail. The final checkpoint is therefore the primary result.
- **EMA lag.** The moving average starts from random weights and still contains about 13.5 percent of them at iteration 2000 (0.999 to the power 2000). Early validation numbers were therefore not a clean snapshot of a trained model. Later versions of `train.py` add a warm-up for this; the reported results use the earlier version and are unaffected at the final checkpoint, where the contamination is effectively zero.
- **A metric that rewards the wrong thing.** The nearest-neighbour baseline scored higher on "sub-coarse power" than bicubic because block edges add high-frequency energy. This led to the gradient, lattice and edge diagnostics.
- **A real artefact found by looking.** Reading the maps showed a faint repeating grid in the GAN outputs. Measuring power at exactly the 5-pixel frequencies (the lattice ratio) confirmed it: 3.4-4.4 times the real data for the GAN variants, but about 1.2 for the MSE variants. The likely cause is the sub-pixel convolution, a known source of checkerboard patterns (Odena et al., 2016).
- **ERA5 grid alignment (for stage 6).** ERA5 values sit on grid nodes at 82.0, 82.25 and so on, while our 0.25 degree blocks are centred at 82.125, 82.375. That is a half-cell offset, so ERA5 must be interpolated to block centres. ERA5 hourly precipitation is also an accumulation ending at each timestamp, so it must be shifted one hour before summing to a UTC day.

## 9. Drawbacks and limitations

1. **No real-world test.** The model has never seen real ERA5 input. Performance on genuine reanalysis data is unknown and likely lower.
2. **Truth is a product, not reality.** Everything is scored against CHIRPS, which has its own errors and borrows structure from a climatology. No independent gauge validation was done.
3. **Not 1 km.** The output is 0.05 degree (about 5 km). Getting to 1 km would need a 1 km truth, which does not exist openly for precipitation over this region.
4. **RMSE is worse than bicubic.** The method is better on conservation, extremes and wet-day behaviour, not on pixel accuracy.
5. **GAN results are contaminated by an artefact.** The adversarial models cannot be used to claim realistic texture until the upsampling is fixed and re-evaluated.
6. **One seed, no error bars.** Differences of a few percent between variants are within plausible run-to-run noise.
7. **Deterministic output.** One map per input. There is no uncertainty estimate, and a GAN here is not an ensemble.
8. **One region, one temporal split.** No test on a different climate zone or a spatial hold-out.
9. **Daily rainfall only.** No temporal context (previous days) and no other predictors such as humidity or wind.
10. **Loss and metric mismatch.** Training minimises error in log space while RMSE is dominated by heavy rain in physical units. A likely contributor to the RMSE gap; not tested.
11. **Conservation is relative to the coarse input.** It is conservation of the CHIRPS-derived block average, not a check against the full atmospheric water budget.

## 10. How to improve it

Ordered roughly by value for effort.

**Fix and confirm what we have**
- Retrain with a resize-convolution upsampling (nearest-neighbour upsample followed by a convolution; `train.py --up resize` already exists) or ICNR initialisation, and re-measure the lattice ratio. This decides whether the GAN adds real detail.
- Run three or more seeds per variant and report mean and spread.
- Compare with a U-Net generator and a gradient-boosted per-pixel baseline.

**Close the gap to reality**
- Run stage 6: download ERA5 for the test years, regrid to block centres, and measure the performance drop. Split that drop into "ERA5 differs from coarsened CHIRPS" and "the model errs".
- Add quantile mapping to align ERA5 with coarsened CHIRPS before downscaling, and see how much of the gap it recovers.
- Validate against independent rain-gauge data.

**Better objectives**
- Test the loss space: square-root transform, a mixed log and millimetre loss, or a Tweedie or gamma likelihood designed for zero-inflated rain.
- Add a spectral or gradient loss that targets fine-scale structure directly.
- Add terrain-aware features such as slope and aspect.

**Better models and outputs**
- Probabilistic downscaling with a diffusion model or conditional GAN ensembles, scored with CRPS, so each prediction comes with uncertainty.
- Spatiotemporal context: feed the previous days, not only the current coarse map.
- Add predictors such as humidity, wind and convective indices from ERA5.

**Wider validation**
- Hold out a whole sub-region or climate zone, such as the Western Ghats or the Himalaya.
- Use object-based and neighbourhood scores for rainfall (fractions skill score, structure-amplitude-location) rather than only pixel scores.

## 11. References

- Vandal, T. et al. (2017). DeepSD: Generating high resolution climate change projections through single image super-resolution. KDD.
- Ledig, C. et al. (2017). Photo-realistic single image super-resolution using a generative adversarial network. CVPR.
- Harder, P. et al. (2023). Hard-constrained deep learning for climate downscaling. Journal of Machine Learning Research.
- Mardani, M. et al. (2023). Residual corrective diffusion modeling for km-scale atmospheric downscaling.
- Odena, A., Dumoulin, V. and Olah, C. (2016). Deconvolution and checkerboard artifacts. Distill.
- Aitken, A. et al. (2017). Checkerboard artifact free sub-pixel convolution.
- Funk, C. et al. (2015). The climate hazards infrared precipitation with stations: a new environmental record for monitoring extremes. Scientific Data.
- Hersbach, H. et al. (2020). The ERA5 global reanalysis. Quarterly Journal of the Royal Meteorological Society.
