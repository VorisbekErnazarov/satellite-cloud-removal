# Satellite Cloud Removal Platform

Interactive web platform for cloud removal from Sentinel-2 imagery using Sentinel-1 SAR data and deep learning.

## Features

- Interactive map selection
- Automatic Sentinel-2 image retrieval
- Automatic Sentinel-1 matching
- AI-based cloud removal
- Before/After visualization
- Plant condition map (NDVI levels) and season curve
- New water (possible flooding) from radar change
- Google Earth Engine integration

## Tech Stack

### Backend
- FastAPI
- PyTorch
- Google Earth Engine

### Frontend
- React
- TypeScript
- MapLibre GL
- CSS

## Run

Put the checkpoint into `backend/weights/` and the Earth Engine key into `backend/credentials/service-account.json`.
Which checkpoint to use and why: [MODEL_COMPARISON.md](MODEL_COMPARISON.md).

```bash
cd backend && pip install -r requirements.txt && cp .env.example .env
uvicorn main:app --port 8011

cd frontend && npm install && cp .env.example .env
npm run dev
```

Checks, from `backend/`: `python -m tests.test_build_model`, `tests.test_field_analysis`, `tests.test_scene_choice`,
`tests.test_inference` (needs the weights).
