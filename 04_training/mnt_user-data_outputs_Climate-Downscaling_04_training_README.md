# Stage 4: Training

Author: Tamojeet Pal, @iTamojeet

`train.py` trains one downscaling model per run. Training uses a Colab T4 GPU; everything else in the project runs locally.

## The model

- **Generator.** An SRResNet-style network: a convolution, eight residual blocks (64 channels) on the coarse grid, an upsampling layer that enlarges the features five times, the fine-resolution terrain map attached, and two convolutions that output fine rainfall. Input is log-transformed coarse rainfall plus coarse terrain.
- **Discriminator** (adversarial variants only). A conditional convolutional network that sees the fine map and the replicated coarse input and scores each local region as real or generated.
- **Upsampling option.** `--up shuffle` (default) uses PixelShuffle. `--up resize` uses nearest-neighbour upsampling followed by a convolution, which avoids the repeating lattice that PixelShuffle left in the adversarial models. The reported results use `shuffle`.

## The five variants

| Run name | Command flags | What changes |
|---|---|---|
| mse | (none) | MSE loss only |
| mse_hard | `--hard` | MSE plus exact conservation layer |
| gan | `--adv 0.005` | MSE plus adversarial loss |
| gan_soft_l1 | `--adv 0.005 --lam 1` | plus soft conservation penalty |
| gan_hard | `--adv 0.005 --hard` | adversarial loss plus conservation layer |

Everything else is identical: 20000 iterations, batch 32, Adam with learning rate 2e-4 decaying by cosine schedule, seed 0, losses in standardised log1p space, 80 percent of samples drawn from wet patches. Wall-clock on a T4: about 5 minutes for MSE runs and 10 minutes for GAN runs.

## Losses

- **MSE** on log-transformed rainfall, over land pixels only.
- **Adversarial** (weight 0.005): binary cross-entropy encouraging the discriminator to call generated maps real.
- **Soft physics** (weight lambda): the mean absolute difference between the log of each predicted block mean and the log of the coarse input.
- **Hard constraint:** after the generator output is converted back to mm/day, every pixel in a block is multiplied by (coarse value) divided by (block mean), so the block mean equals the coarse value exactly.

## Checkpoints

Each run writes `latest.pt` (final iteration) and `best.pt` (lowest validation RMSE) to Drive under `GeoAI_Portfolio/Climate-Downscaling/checkpoints/<variant>/`. Weights are an exponential moving average of the generator (decay 0.999).

**Use `latest.pt` as the main result.** Selecting by RMSE prefers smooth, under-trained models; for the hard variants it picked iteration 2000.

## Running on Colab

1. Runtime: T4 GPU. Mount Drive: `from google.colab import drive; drive.mount('/content/drive')`.
2. Upload `processed.zip` (zip of `02_preprocessing/data/processed`), `train.py` and `common/metrics.py` to Drive.
3. Copy and unzip into the Colab session:
   ```
   !mkdir -p /content/data /content/code
   !cp /content/drive/MyDrive/train.py /content/drive/MyDrive/metrics.py /content/code/
   !unzip -q /content/drive/MyDrive/processed.zip -d /content/data
   !ls /content/data/processed
   ```
4. Train one variant per cell:
   ```
   %cd /content/code
   !python train.py --variant mse --data /content/data/processed
   ```
   Repeat with the flags from the table above. The session is wiped between visits; Drive is not.

Local smoke test on a Mac: `python train.py --variant smoke --iters 50 --data ../02_preprocessing/data/processed --ckpt ./ckpt_smoke --code ../common`.

## Notes on the code versions

- The reported results come from a version with EMA and cosine learning rate but no EMA warm-up. The current `train.py` adds an EMA warm-up (so early checkpoints are not dominated by random starting weights) and the `--up` option. Final-iteration behaviour is effectively unchanged.
- A model trained with `--up resize` stores that setting in its checkpoint, and `evaluate.py` reads it automatically.

## Why these design choices

See `docs/METHODOLOGY.md` for why a residual super-resolution network, why a GAN at all, why the log transform, and why a hard constraint is compared with a soft one.
