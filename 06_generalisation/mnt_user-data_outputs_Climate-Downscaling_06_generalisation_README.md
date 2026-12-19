# Stage 6: Generalisation to Real ERA5 Input

Author: Tamojeet Pal, @iTamojeet

Status: **planned, not executed.** There is no script in this folder and no result in the repository depends on it.

## Why this stage matters

Every model in this project was trained and tested on coarse maps made by block-averaging CHIRPS. Those inputs are a perfect average of the truth. Real use would feed in ERA5, whose rainfall is a weather-model product with its own biases and its own idea of where and when rain happens. The difference between the two is the **domain gap**, and until it is measured the headline results describe a clean laboratory setting, not operational performance.

## Why it was not run

The ERA5 download through the Copernicus Climate Data Store stalled with read timeouts (see stage 1). Rather than report anything from partial data, the stage was left out and the limitation is stated in the root README.

## Planned design

1. **Data.** ERA5 hourly total precipitation for the test years 2019-2022 only (four files), same region.
2. **Alignment** (two corrections that must not be skipped):
   - ERA5 precipitation at hour t is accumulated over the hour ending at t, so shift timestamps back one hour before summing to UTC days, and convert metres to millimetres.
   - ERA5 values sit on grid nodes at 82.0, 82.25, ... while the model's coarse blocks are centred at 82.125, 82.375, ... Interpolate ERA5 to block centres (for the half-cell offset this is the average of neighbouring nodes).
3. **Step one, input shift.** Compare regridded ERA5 with coarsened CHIRPS over the test years: bias, wet-day frequency and extremes. This isolates how different the two inputs are before any model is involved.
4. **Step two, model on ERA5.** Run each trained model on ERA5 and score the output against CHIRPS at 0.05 degree with the stage 5 metrics. Conservation is then measured against the ERA5 block value, which is no longer the same as the CHIRPS block mean.
5. **Step three, decompose the drop.** Separate "the input is different" from "the model errs on it". A possible mitigation to try: quantile-map ERA5 onto the coarsened-CHIRPS distribution first, then downscale, and see how much performance returns.

## Expected outcome

The hard-constrained models should still conserve ERA5's block rainfall exactly, by construction. Accuracy and extreme-rain calibration are expected to fall, because ERA5 rain is misplaced and biased relative to CHIRPS; how much is the open question this stage exists to answer.
