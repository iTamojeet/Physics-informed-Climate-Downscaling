# Glossary

Author: Tamojeet Pal, @iTamojeet

Plain-language definitions of the terms used across this project, grouped by theme.

---

## Climate and data

**Downscaling.** Producing a finer-resolution map from a coarser one, consistent with the coarse data. Here: 0.25 degree to 0.05 degree rainfall.

**Dynamical downscaling.** Running a high-resolution regional weather model nested inside coarse data. Physically consistent but very expensive.

**Statistical / ML downscaling.** Learning the coarse-to-fine relationship from past data. Cheap once trained; no built-in physics unless you add it.

**Reanalysis.** A historical reconstruction of the atmosphere made by combining a weather model with observations. ERA5 is the best-known example.

**ERA5.** The ECMWF global reanalysis, hourly, on a grid of 0.25 degree (about 30 km). Its precipitation is a model product, not a direct measurement.

**CHIRPS.** Climate Hazards group InfraRed Precipitation with Stations. A daily rainfall product at 0.05 degree, covering land between 50 S and 50 N, from 1981. It blends satellite infrared estimates, a fine-scale climatology and gauge data.

**CDS (Climate Data Store).** The Copernicus service used to download ERA5.

**GEE (Google Earth Engine).** A cloud platform giving programmatic access to large geospatial datasets, used here for CHIRPS and SRTM.

**SRTM.** The Shuttle Radar Topography Mission, a global elevation dataset at about 30 m, averaged here to 0.05 degree.

**DEM (digital elevation model).** A grid of terrain heights. Used as a model input because hills shape rainfall (orographic rainfall).

**Orographic rainfall.** Rain produced when moist air is forced upward by terrain and cools.

**Monsoon / JJAS.** The June-July-August-September rainy season in South Asia. Most evaluation numbers are given for all days and for JJAS separately.

**Land mask.** A map marking which pixels are land. CHIRPS has no ocean values, so ocean pixels are excluded from losses and metrics.

**Grid node vs cell centre.** ERA5 values are stored at grid nodes (82.0, 82.25, ...) while a 0.25 degree block covers 82.0 to 82.25 and is centred at 82.125. The half-cell offset must be handled when using real ERA5 input.

## Rainfall statistics

**Zero-inflated.** A distribution with many exact zeros, as on dry days.

**Heavy-tailed.** A distribution where rare extreme values matter disproportionately.

**Wet day.** A day (at a pixel) with more than 1 mm of rain.

**Wet-day frequency ratio.** Fraction of wet pixel-days in the prediction divided by the fraction in truth. Above 1 means too much light rain ("drizzle problem").

**p95 / p99.** The 95th and 99th percentile of wet-pixel rainfall. The p99 bias compares the prediction's heavy-rain tail with truth, in percent.

**log1p transform.** `log(1 + x)`. Compresses the heavy tail while keeping zero as zero.

## Models and training

**Super-resolution.** Recovering a higher-resolution image from a lower-resolution one.

**CNN (convolutional neural network).** A network that applies small sliding filters, good at spatial patterns.

**Residual block.** A pair of convolutions whose output is added back to its input, making deep networks easier to train.

**SRResNet.** A residual-block super-resolution network. Our generator follows this design.

**SRGAN.** A super-resolution network trained with an adversarial loss (Ledig et al., 2017).

**GAN (generative adversarial network).** A generator and a discriminator trained against each other. The discriminator learns to tell real from generated maps; the generator learns to fool it.

**Discriminator.** The network in a GAN that scores how realistic a map looks.

**PixelShuffle (sub-pixel convolution).** An upsampling layer that rearranges channels into a larger image. Efficient, but a known source of repeating checkerboard artefacts.

**Resize-convolution.** Upsampling by replicating pixels and then applying a convolution. Avoids the fixed lattice that PixelShuffle can produce.

**Regression to the mean / blur.** A network trained with MSE averages over all plausible fine patterns, giving smooth output.

**MSE loss.** Mean squared error between prediction and truth.

**Adversarial loss.** The loss term that rewards the generator for fooling the discriminator.

**EMA (exponential moving average).** A running average of the weights over training, used for steadier validation and checkpoints.

**EMA lag.** At the start of training, an EMA still contains much of the random starting weights, so early EMA checkpoints look worse and smoother than the real model.

**Cosine learning-rate schedule.** The learning rate falls smoothly from its start value to near zero over training.

**Patch.** A small window cut from the full map for training (here 8 by 8 coarse blocks, 40 by 40 fine pixels).

**Checkpoint (`latest.pt`, `best.pt`).** Saved model weights. `best.pt` is the lowest validation RMSE, which can prefer smooth under-trained models; `latest.pt` is the last iteration.

**Chronological split.** Training, validation and test sets are consecutive blocks of years, so the model is never tested on days next to training days.

**Seed.** The random-number starting point. Different seeds give slightly different trained models.

## Physics constraints

**Mass conservation.** The rainfall total of a coarse cell must equal the total of the fine pixels inside it. In our setup: the mean of each 5 by 5 block of fine pixels equals the coarse value.

**Soft constraint.** A penalty term in the loss that discourages violating conservation. Approximate; needs a weight (lambda).

**Hard constraint.** A layer that rescales the output after the network so conservation holds exactly by construction.

**L_physics.** The soft penalty: the mean absolute difference between the log of the predicted block mean and the log of the coarse input.

**Coarsening.** Averaging fine pixels into blocks to create the coarse input. The training task is the reverse of coarsening.

## Evaluation

**RMSE / MAE.** Root mean squared error and mean absolute error, in mm/day.

**PSNR.** Peak signal-to-noise ratio, a log-scaled version of RMSE (peak fixed at 100 mm/day here).

**Double penalty.** A sharp map with a slightly misplaced rain cell is punished twice (rain where there is none, none where there is), so RMSE favours smooth maps.

**Conservation error.** Mean absolute difference between each block's fine-pixel mean and the coarse input, in mm/day.

**Power spectrum.** Breaks a map into patterns of different spatial scales and measures the strength at each. Real rain has strong power at small scales; blurry maps lose it.

**Radially averaged spectrum.** The spectrum averaged over all directions, so it can be plotted as one curve against spatial frequency.

**Nyquist frequency.** The finest scale a grid can represent. The dashed line in the spectrum plot marks the 0.25 degree input's limit.

**Sub-coarse power.** Spectral energy at scales finer than the coarse input can represent, as a ratio to truth. Higher can mean more real detail, or artefacts.

**Gradient ratio.** Mean pixel-to-pixel change in the prediction divided by the same in truth. Blurry maps are below 1.

**Lattice ratio.** Strength of power at the 5-pixel repeat frequencies compared with truth. 1 is clean; much higher means a visible grid artefact.

**Edge ratio.** Size of jumps across block borders relative to jumps inside blocks, divided by the same ratio in truth. Detects block-edge steps.

**Domain gap.** The drop in performance when a model trained on one kind of data is used on another, here from coarsened CHIRPS to real ERA5.

**CRPS.** Continuous ranked probability score, a standard score for probabilistic forecasts. Proposed for future work.

**FSS / SAL.** Fractions skill score and structure-amplitude-location, rainfall scores that tolerate small position errors. Proposed for future work.
