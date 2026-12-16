# Model comparison

Five checkpoints, the same Sentinel-1/Sentinel-2 patches (256 x 256 px, 10 m, base scenes of 2025) and the same input scaling
as in `src_fine_tuning/generate_patches.py`. Metrics use the 12 real bands and the raw model output.

**Best: `finetuned_uzbekistan_v2_fixed.pth` of 9 October** (md5 `cfdc63de97b7eb814dab5a4e20f085d7`). It has the highest PSNR and SSIM in all three tables.

## Central Asia, 7 places, 107 patches

| Model | PSNR, dB ↑ | SSIM ↑ | SAM, ° ↓ | NDVI error ↓ |
|---|---|---|---|---|
| Cloudy input, no model | 17.10 | 0.601 | 17.16 | 0.190 |
| **finetuned_uzbekistan_v2_fixed.pth, 9 Oct** (used) | 27.15 | 0.762 | 6.77 | 0.108 |
| finetuned_uzbekistan_v2_fixed.pth, 15 Oct | 26.48 | 0.750 | 7.29 | 0.117 |
| finetuned_uzbekistan_gan_0.04.pth | 26.00 | 0.738 | 7.80 | 0.124 |
| finetuned_uzbekistan_v_final_with_100_epochs.pth | 25.97 | 0.736 | 7.57 | 0.126 |
| finetuned_uzbekistan_v_final_changed_loss.pth | 25.52 | 0.720 | 8.20 | 0.134 |
| Copy of the last clear image, no model | 30.43 | 0.895 | 4.44 | 0.074 |

Against the second best model (15 October) it has the higher PSNR on 77 of 107 patches, +0.66 dB on average.

## Uzbekistan: Namangan and Termez, 28 patches

| Model | PSNR, dB ↑ | SSIM ↑ | SAM, ° ↓ | NDVI error ↓ |
|---|---|---|---|---|
| Cloudy input, no model | 22.16 | 0.712 | 12.40 | 0.106 |
| **finetuned_uzbekistan_v2_fixed.pth, 9 Oct** (used) | 28.76 | 0.805 | 7.02 | 0.076 |
| finetuned_uzbekistan_v2_fixed.pth, 15 Oct | 28.59 | 0.799 | 6.93 | 0.073 |
| finetuned_uzbekistan_v_final_with_100_epochs.pth | 27.90 | 0.773 | 7.92 | 0.090 |
| finetuned_uzbekistan_gan_0.04.pth | 27.86 | 0.782 | 8.02 | 0.083 |
| finetuned_uzbekistan_v_final_changed_loss.pth | 27.03 | 0.755 | 8.34 | 0.096 |
| Copy of the last clear image, no model | 32.98 | 0.929 | 3.96 | 0.062 |

## Uzbekistan: Fergana, Syrdarya, Khorezm, Bukhara, Samarkand, Karshi, 80 patches

| Model | PSNR, dB ↑ | SSIM ↑ | SAM, ° ↓ | NDVI error ↓ |
|---|---|---|---|---|
| Cloudy input, no model | 14.33 | 0.541 | 17.60 | 0.163 |
| **finetuned_uzbekistan_v2_fixed.pth, 9 Oct** (used) | 25.48 | 0.735 | 7.72 | 0.118 |
| finetuned_uzbekistan_v_final_with_100_epochs.pth | 24.78 | 0.714 | 8.60 | 0.135 |
| finetuned_uzbekistan_gan_0.04.pth | 24.61 | 0.714 | 8.95 | 0.130 |
| finetuned_uzbekistan_v_final_changed_loss.pth | 24.36 | 0.692 | 8.78 | 0.132 |
| finetuned_uzbekistan_v2_fixed.pth, 15 Oct | 24.16 | 0.712 | 8.66 | 0.127 |
| Copy of the last clear image, no model | 28.67 | 0.850 | 5.69 | 0.085 |

## Read this before using the numbers

- **Two different files have the same name** `finetuned_uzbekistan_v2_fixed.pth`. Check the md5.
- **Four of the five files did not load correctly in the old backend.** They use a bilinear decoder, the old `unet.py` had
  `ConvTranspose2d`, and `strict=False` left 8 decoder tensors random without an error. On the 28 patches of Namangan and
  Termez this costs 4.5 dB for the 15 October file and 5.2 dB for the 100-epoch file. `build_model()` now picks the decoder
  from the checkpoint and stops if any layer does not match.
- A plain copy of the last clear image has a higher PSNR than every model here. The models use only one date, so under thick
  cloud they see radar only. A copy cannot show what changed since that date.
- We do not know whether the training cells overlap these places, so the scores may be optimistic.
- On Namangan and Termez the first two models are almost level (0.2 dB on 28 patches).
