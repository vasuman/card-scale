import { extractQuadFromMask, type MaskQuadExtraction } from '../geometry/quad';
import type { LetterboxMeta } from './preprocess';

const NUM_CLASSES = 5;
const NUM_MASK_COEFFS = 32;
const NUM_ANCHORS = 4725;
const PROTO_SIZE = 120;
const PROTO_PLANE = PROTO_SIZE * PROTO_SIZE;

export interface DetectionCandidate {
  score: number;
  lx1: number;
  ly1: number;
  lx2: number;
  ly2: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  coeffs: Float32Array;
}

function boxIoU(a: DetectionCandidate, b: DetectionCandidate): number {
  const ix1 = Math.max(a.lx1, b.lx1);
  const iy1 = Math.max(a.ly1, b.ly1);
  const ix2 = Math.min(a.lx2, b.lx2);
  const iy2 = Math.min(a.ly2, b.ly2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a.lx2 - a.lx1) * Math.max(0, a.ly2 - a.ly1);
  const areaB = Math.max(0, b.lx2 - b.lx1) * Math.max(0, b.ly2 - b.ly1);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

/**
 * Decodes output0 [1, 41, 4725] (already-sigmoid class probs in channels 4..8)
 * and applies class-agnostic NMS.
 */
export function decodeDetections(
  output0: Float32Array,
  meta: LetterboxMeta,
  confThreshold = 0.2,
  iouThreshold = 0.45,
  maxCandidates = 3,
): DetectionCandidate[] {
  const raw: DetectionCandidate[] = [];

  for (let a = 0; a < NUM_ANCHORS; a++) {
    let bestScore = 0;
    for (let c = 0; c < NUM_CLASSES; c++) {
      const prob = output0[(4 + c) * NUM_ANCHORS + a];
      if (prob > bestScore) bestScore = prob;
    }
    if (bestScore < confThreshold) continue;

    const cx = output0[a];
    const cy = output0[NUM_ANCHORS + a];
    const w = output0[2 * NUM_ANCHORS + a];
    const h = output0[3 * NUM_ANCHORS + a];
    if (w <= 1 || h <= 1) continue;

    const lx1 = cx - 0.5 * w;
    const ly1 = cy - 0.5 * h;
    const lx2 = cx + 0.5 * w;
    const ly2 = cy + 0.5 * h;

    const x1 = Math.max(0, Math.min(meta.srcW, (lx1 - meta.padLeft) / meta.scale));
    const y1 = Math.max(0, Math.min(meta.srcH, (ly1 - meta.padTop) / meta.scale));
    const x2 = Math.max(0, Math.min(meta.srcW, (lx2 - meta.padLeft) / meta.scale));
    const y2 = Math.max(0, Math.min(meta.srcH, (ly2 - meta.padTop) / meta.scale));
    if (x2 - x1 < 8 || y2 - y1 < 8) continue;

    const coeffs = new Float32Array(NUM_MASK_COEFFS);
    for (let k = 0; k < NUM_MASK_COEFFS; k++) {
      coeffs[k] = output0[(9 + k) * NUM_ANCHORS + a];
    }

    raw.push({ score: bestScore, lx1, ly1, lx2, ly2, x1, y1, x2, y2, coeffs });
  }

  raw.sort((a, b) => b.score - a.score);

  const kept: DetectionCandidate[] = [];
  for (const cand of raw) {
    let suppressed = false;
    for (const prev of kept) {
      if (boxIoU(cand, prev) > iouThreshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      kept.push(cand);
      if (kept.length >= maxCandidates) break;
    }
  }

  return kept;
}

/**
 * Decodes output1 [1, 32, 120, 120] stride-4 mask prototypes bbox-locally via
 * continuous letterbox coordinate mapping and extracts the rough 4-corner quad.
 */
export function decodeCandidateMaskQuad(
  cand: DetectionCandidate,
  output1: Float32Array,
  meta: LetterboxMeta,
): MaskQuadExtraction | null {
  const px0 = Math.max(0, Math.floor(cand.lx1 / 4) - 1);
  const py0 = Math.max(0, Math.floor(cand.ly1 / 4) - 1);
  const px1 = Math.min(PROTO_SIZE - 1, Math.ceil(cand.lx2 / 4) + 1);
  const py1 = Math.min(PROTO_SIZE - 1, Math.ceil(cand.ly2 / 4) + 1);
  const pw = px1 - px0 + 1;
  const ph = py1 - py0 + 1;
  if (pw <= 1 || ph <= 1) return null;

  const logits = new Float32Array(pw * ph);
  const { coeffs } = cand;

  for (let k = 0; k < NUM_MASK_COEFFS; k++) {
    const ck = coeffs[k];
    const protoOffset = k * PROTO_PLANE;
    for (let ly = 0; ly < ph; ly++) {
      const py = py0 + ly;
      const srcRow = protoOffset + py * PROTO_SIZE + px0;
      const dstRow = ly * pw;
      for (let lx = 0; lx < pw; lx++) {
        logits[dstRow + lx] += ck * output1[srcRow + lx];
      }
    }
  }

  const ix0 = Math.max(0, Math.floor(cand.x1));
  const iy0 = Math.max(0, Math.floor(cand.y1));
  const ix1 = Math.min(meta.srcW - 1, Math.ceil(cand.x2));
  const iy1 = Math.min(meta.srcH - 1, Math.ceil(cand.y2));
  const bw = ix1 - ix0 + 1;
  const bh = iy1 - iy0 + 1;
  if (bw < 8 || bh < 8) return null;

  const step = Math.max(1, Math.floor(Math.max(bw, bh) / 360));
  const maskW = Math.ceil(bw / step);
  const maskH = Math.ceil(bh / step);
  const mask = new Uint8Array(maskW * maskH);

  const scaleOver4 = meta.scale * 0.25;
  const padLeftTerm = meta.padLeft * 0.25 - 0.5;
  const padTopTerm = meta.padTop * 0.25 - 0.5;

  for (let my = 0; my < maskH; my++) {
    const y = iy0 + my * step;
    const fy = Math.max(py0, Math.min(py1 - 1e-4, y * scaleOver4 + padTopTerm)) - py0;
    const y0 = Math.floor(fy);
    const y1 = Math.min(ph - 1, y0 + 1);
    const wy = fy - y0;
    const row0 = y0 * pw;
    const row1 = y1 * pw;
    const dstRow = my * maskW;

    for (let mx = 0; mx < maskW; mx++) {
      const x = ix0 + mx * step;
      const fx = Math.max(px0, Math.min(px1 - 1e-4, x * scaleOver4 + padLeftTerm)) - px0;
      const x0 = Math.floor(fx);
      const x1 = Math.min(pw - 1, x0 + 1);
      const wx = fx - x0;

      const v00 = logits[row0 + x0];
      const v10 = logits[row0 + x1];
      const v01 = logits[row1 + x0];
      const v11 = logits[row1 + x1];
      const logit = (v00 + wx * (v10 - v00)) * (1 - wy) + (v01 + wx * (v11 - v01)) * wy;

      if (logit >= 0) {
        mask[dstRow + mx] = 1;
      }
    }
  }

  return extractQuadFromMask(mask, maskW, maskH, ix0, iy0, step);
}
