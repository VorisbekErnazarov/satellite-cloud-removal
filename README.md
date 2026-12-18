# Satellite Cloud Removal Platform

Reconstructs cloud-free Sentinel-2 imagery from cloudy Sentinel-2 and Sentinel-1 radar (SAR) with an Attention U-Net, and shows the result in an interactive map application.

**Authors (Computer Vision, 4-COV-10-413, Central Asian University):** Voris Ernazarov (230646), Shoxjaxon Kurbonov (230426), Akobir Oktamov (220529)

## Features
- Map selection inside Uzbekistan, with city buttons and a Sardoba dam flood example
- Sentinel-2 search sorted by cloud cover, with automatic Sentinel-1 matching through Google Earth Engine
- Cloud removal with an Attention U-Net fine-tuned on Uzbekistan data, shown in a before/after slider
- Plant condition map (NDVI levels) and season curve, computed from the model output
- New water (possible flooding) map from Sentinel-1 radar change, independent of the model

The NDVI and new-water maps have not been validated against ground truth. Under about 100% cloud the model sees only radar, so its image and NDVI map are rough estimates.

## Tech Stack
- **Backend:** FastAPI, PyTorch, Google Earth Engine
- **Frontend:** React, TypeScript, MapLibre GL, CSS

## Results
Six held-out cells, n = 458 patches, one training run:

| Model | SSIM | PSNR (dB) |
|---|---|---|
| Supervised baseline (Stage 2) | 0.8857 | 30.69 |
| + PatchGAN refinement (Stage 3, experimental) | 0.8882 | 30.70 |

| Cloud cover (Stage 3 model) | Patches | SSIM | PSNR (dB) |
|---|---|---|---|
| 0–25% | 151 | 0.9089 | 31.62 |
| 25–50% | 139 | 0.8948 | 30.73 |
| 50–75% | 103 | 0.8679 | 30.30 |
| 75–100% | 65 | 0.8580 | 29.15 |

The gain is small and has no confidence interval. The test cells were also used for early stopping, so the scores may be optimistic.

## Data Sources & Split
- **Pretraining:** [SEN12MS-CR-TS](https://github.com/PatrickTUM/SEN12MS-CR-TS), `asiaWest` and `asiaEast`.
- **Fine-tuning and evaluation:** 32 Google Earth Engine cells in Uzbekistan: Copernicus Sentinel-1 (`VV`, `VH`) and Sentinel-2 L2A in a 13-channel layout, where `B10` is a placeholder. Clear references are up to 30 days from the cloudy image.
- **Patches:** 256×256, stride 256 (the last row and column are shifted to fit the cell edge), at least 95% valid pixels, cloud fraction 0.05–0.85.
- **Split by cell (`seed=42`):** 26 training cells (3,391 patches) and 6 test cells (458 patches). No cell is shared.
- **Preprocessing:** Sentinel-2 clamped to `[0, 10000]` and scaled to `[0, 1]`; Sentinel-1 clipped to `[-35, +5]` dB and normalised as `(x + 35) / 40`.

Datasets and model weights are too large for this repository and are not included.

## Key Settings
- **Model:** 15-channel input, 13-channel output, 34,884,345 parameters, bilinear Resize-Convolution decoder (`src_fine_tuning/model.py`).
- **Stage 1, pretraining:** 25 epochs, batch size 8, AdamW `lr=5e-5`, cosine annealing, AMP, 10% modality dropout.
- **Stage 2, fine-tuning:** 212 of 220 pretrained layers transferred; `lr=5e-5` for pretrained tensors and `2e-4` for `up1`–`up4`; 5-epoch warm-up, cosine annealing, gradient clipping 1.0, early stopping (patience 20), 12% modality dropout.
- **Loss:** cloud-weighted Charbonnier 0.50 (3× on cloud), multi-scale SSIM 0.50, identity 0.40, spectral angle 0.25, gradient 0.10, VGG-16 perceptual 0.03.
- **Stage 3, PatchGAN (experimental):** `ADV_WEIGHT=0.015`, Adam `lr=1e-5`, discriminator updated every 4 batches, label smoothing 0.9/0.1, stopped at epoch 11 of 15 (best validation generator loss 0.0975 at epoch 4).

## Reproduce the Results
Install the training packages:
```bash
pip install torch torchvision rasterio numpy matplotlib pytorch-msssim scikit-image psutil tqdm scipy
```

**Stage 1 (pretraining):**
```bash
cd src_pretraining
python generate_patches.py --west_dir "data/asiaWest" --east_dir "data/asiaEast" --output_dir "output/pretrain_patches"
python train.py --epochs 25 --batch_size 8 --lr 5e-5
```

Before Stage 2, copy the pretrained weights to where `model.py` looks for them (otherwise training starts from scratch):
```bash
# from the repository root
mkdir -p output_data
cp src_pretraining/output/models/best_pretrained_sen12ms_model.pth output_data/best_model_13band.pth
```

**Stages 2 and 3, then evaluation:**
```bash
cd src_fine_tuning
python generate_patches.py --dataset "path/to/uzbekistan_cells"   # GeoTIFF cells -> patches
python train.py                                                   # Stage 2, supervised baseline
python train_gan.py                                               # Stage 3, PatchGAN
python evaluate.py                                                # prints SSIM and PSNR, overall and by cloud tier
python visualize.py                                               # example reconstructions
```

`evaluate.py` scores `output/finetuned_uzbekistan_gan.pth` if it exists, and otherwise the baseline `output/finetuned_uzbekistan_v2_fixed.pth`. To score the baseline, move the GAN file out of `output/` and run it again.

## Run the Web App
Put the trained model into `backend/weights/` and the Earth Engine key into `backend/credentials/service-account.json`.

**Backend:**
```bash
cd backend
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --port 8011
```

**Frontend (second terminal):**
```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

**Checks**, from `backend/`: `python -m tests.test_build_model`, `python -m tests.test_field_analysis`, `python -m tests.test_scene_choice`, `python -m tests.test_inference` (the last one needs the weights).

## Credits
- Data: Copernicus Sentinel-1 and Sentinel-2 via Google Earth Engine; SEN12MS-CR-TS (Ebel et al., 2022).
- Model ideas: U-Net (Ronneberger et al., 2015), Attention U-Net (Oktay et al., 2018), PatchGAN (Isola et al., 2017), resize-convolution (Odena et al., 2016). ImageNet-pretrained VGG-16 from torchvision.
- The same system was also submitted to 4-SRC-10-804 by V. Ernazarov and R. Axmedov.
- AI assistants were used for code refactoring, debugging, drafting and proofreading. No metric was generated by AI.
