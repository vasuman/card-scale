# Card Scale

Measure flat objects in a photo using any standard credit or ID card as a reference — 100% client-side in the browser.

## How it works

1. **Card segmentation:** Runs a lightweight `640×640` FP16 instance-segmentation model directly in the browser via LiteRT.js (`@litertjs/core`) in a Web Worker (WebGPU when available, with automatic WASM fallback).
2. **Sub-pixel straight-edge corner intersection:** Decodes photos up to `3600 px` on the long edge, extracts the card silhouette with convex hull and rotating calipers, and samples linear-light RGB/luma gradient peaks strictly along the middle 65% of each edge. Fitting robust Huber-IRLS straight lines and intersecting adjacent edges recovers the card's true sharp virtual corners without the scale shrinkage caused by `3.18 mm` rounded card corners.
3. **2D planar homography & magnetic edge snapping:** Maps the ordered card corners to the ISO/IEC 7810 ID-1 standard (`85.60 × 53.98 mm`) via Hartley-normalized DLT for accurate `px ↔ mm` measurement anywhere on the card's plane, paired with a `1024 px` client-side edge and virtual-corner snap index.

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
