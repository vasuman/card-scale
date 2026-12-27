# Card Scale

Measure flat objects in a photo using any standard credit or ID card as a reference — 100% client-side in the browser.

## How it works

1. **Card segmentation:** Runs a lightweight `480×480` instance-segmentation ONNX model directly in the browser via `onnxruntime-web` (WebGPU when available, with automatic single-threaded WASM fallback).
2. **Sub-pixel straight-edge corner intersection:** Extracts the card silhouette with convex hull and rotating calipers, then samples full-resolution luminance gradient peaks strictly along the middle 65% of each edge. Fitting robust Huber-IRLS straight lines and intersecting adjacent edges recovers the card's true sharp virtual corners without the scale shrinkage caused by `3.18 mm` rounded card corners.
3. **2D planar homography:** Maps the ordered card corners to the ISO/IEC 7810 ID-1 standard (`85.60 × 53.98 mm`) via Hartley-normalized DLT, enabling accurate `px ↔ mm` distance measurement anywhere on the card's plane.

All processing runs locally in the browser; photos are never uploaded to a server.

## Run locally

```bash
npm install
npm run dev
```

Run unit tests:

```bash
npm test
```

Build static bundle (`dist/`):

```bash
npm run build
```

## Deploy to GitHub Pages

The repository includes `.github/workflows/deploy-pages.yml` and uses relative asset paths (`base: './'`) with bundled ONNX Runtime Web assets, so it works cleanly under both `/card-scale/` and root `/`.

In the repository's **Settings → Pages**, set **Source** to **GitHub Actions** to deploy automatically on pushes to `main`.
