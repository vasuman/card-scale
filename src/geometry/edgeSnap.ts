import { distance } from './homography';
import type { Point, Quad } from './types';

export interface SnapCorner {
  x: number;
  y: number;
  strength: number;
}

export interface DetectedEdgeLine {
  a: Point;
  b: Point;
  lengthPx: number;
  strength: number;
  /** Unit tangent along a -> b */
  tx: number;
  ty: number;
}

export type SnapKind = 'none' | 'edge' | 'corner';

export interface SnapResult {
  point: Point;
  kind: SnapKind;
  snapped: boolean;
  distancePx: number;
  tangent?: Point;
}

export interface EdgeSnapIndex {
  srcW: number;
  srcH: number;
  workW: number;
  workH: number;
  scale: number;
  mag: Float32Array;
  ridge: Float32Array;
  gx: Float32Array;
  gy: Float32Array;
  edgeThresh: number;
  corners: SnapCorner[];
  lines: DetectedEdgeLine[];
}

export interface RgbaImageInput {
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
}

const MAX_WORK_DIM = 640;

function smoothChannel3x3(src: Float32Array, tmp: Float32Array, dst: Float32Array, w: number, h: number) {
  for (let y = 0; y < h; y++) {
    const row = y * w;
    tmp[row] = src[row];
    for (let x = 1; x < w - 1; x++) {
      tmp[row + x] = (src[row + x - 1] + 2 * src[row + x] + src[row + x + 1]) * 0.25;
    }
    tmp[row + w - 1] = src[row + w - 1];
  }
  for (let x = 0; x < w; x++) {
    dst[x] = tmp[x];
    dst[(h - 1) * w + x] = tmp[(h - 1) * w + x];
  }
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    const prev = (y - 1) * w;
    const next = (y + 1) * w;
    for (let x = 0; x < w; x++) {
      dst[row + x] = (tmp[prev + x] + 2 * tmp[row + x] + tmp[next + x]) * 0.25;
    }
  }
}

function boxSmooth5(src: Float32Array, tmp: Float32Array, dst: Float32Array, w: number, h: number) {
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const x0 = x > 1 ? x - 2 : 0;
      const x1 = x > 0 ? x - 1 : 0;
      const x3 = x + 1 < w ? x + 1 : w - 1;
      const x4 = x + 2 < w ? x + 2 : w - 1;
      tmp[row + x] = (src[row + x0] + src[row + x1] + src[row + x] + src[row + x3] + src[row + x4]) * 0.2;
    }
  }
  for (let y = 0; y < h; y++) {
    const r0 = (y > 1 ? y - 2 : 0) * w;
    const r1 = (y > 0 ? y - 1 : 0) * w;
    const r2 = y * w;
    const r3 = (y + 1 < h ? y + 1 : h - 1) * w;
    const r4 = (y + 2 < h ? y + 2 : h - 1) * w;
    for (let x = 0; x < w; x++) {
      dst[r2 + x] = (tmp[r0 + x] + tmp[r1 + x] + tmp[r2 + x] + tmp[r3 + x] + tmp[r4 + x]) * 0.2;
    }
  }
}

function resampleRgb(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  workW: number,
  workH: number,
): { r: Float32Array; g: Float32Array; b: Float32Array } {
  const n = workW * workH;
  const r = new Float32Array(n);
  const g = new Float32Array(n);
  const b = new Float32Array(n);

  if (workW === srcW && workH === srcH) {
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      r[i] = rgba[p];
      g[i] = rgba[p + 1];
      b[i] = rgba[p + 2];
    }
    return { r, g, b };
  }

  const sx = srcW / workW;
  const sy = srcH / workH;
  for (let y = 0; y < workH; y++) {
    const fy = Math.min(srcH - 1.0001, (y + 0.5) * sy - 0.5);
    const y0 = Math.max(0, Math.floor(fy));
    const y1 = Math.min(srcH - 1, y0 + 1);
    const wy = fy - y0;
    const row0 = y0 * srcW;
    const row1 = y1 * srcW;
    const dstRow = y * workW;

    for (let x = 0; x < workW; x++) {
      const fx = Math.min(srcW - 1.0001, (x + 0.5) * sx - 0.5);
      const x0 = Math.max(0, Math.floor(fx));
      const x1 = Math.min(srcW - 1, x0 + 1);
      const wx = fx - x0;

      const p00 = (row0 + x0) * 4;
      const p10 = (row0 + x1) * 4;
      const p01 = (row1 + x0) * 4;
      const p11 = (row1 + x1) * 4;

      const w00 = (1 - wx) * (1 - wy);
      const w10 = wx * (1 - wy);
      const w01 = (1 - wx) * wy;
      const w11 = wx * wy;

      r[dstRow + x] = rgba[p00] * w00 + rgba[p10] * w10 + rgba[p01] * w01 + rgba[p11] * w11;
      g[dstRow + x] = rgba[p00 + 1] * w00 + rgba[p10 + 1] * w10 + rgba[p01 + 1] * w01 + rgba[p11 + 1] * w11;
      b[dstRow + x] = rgba[p00 + 2] * w00 + rgba[p10 + 2] * w10 + rgba[p01 + 2] * w01 + rgba[p11 + 2] * w11;
    }
  }

  return { r, g, b };
}

function extractWorkRgbaFromCanvas(
  canvas: HTMLCanvasElement,
): { rgba: Uint8ClampedArray; workW: number; workH: number; scale: number } {
  const srcW = canvas.width;
  const srcH = canvas.height;
  const scale = Math.min(1, MAX_WORK_DIM / Math.max(srcW, srcH));
  const workW = Math.max(16, Math.round(srcW * scale));
  const workH = Math.max(16, Math.round(srcH * scale));

  if (workW === srcW && workH === srcH) {
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Could not read canvas image data.');
    return {
      rgba: ctx.getImageData(0, 0, srcW, srcH).data,
      workW,
      workH,
      scale: 1,
    };
  }

  const tmp = document.createElement('canvas');
  tmp.width = workW;
  tmp.height = workH;
  const ctx = tmp.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Could not create working canvas context.');
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'medium';
  ctx.drawImage(canvas, 0, 0, workW, workH);
  return {
    rgba: ctx.getImageData(0, 0, workW, workH).data,
    workW,
    workH,
    scale: workW / srcW,
  };
}

/**
 * Builds a fast client-side edge, corner, and straight-line snap index from
 * max-channel RGB gradients. Runs in <25 ms on typical photos.
 */
export function buildEdgeSnapIndex(source: HTMLCanvasElement | RgbaImageInput): EdgeSnapIndex {
  let srcW: number;
  let srcH: number;
  let workW: number;
  let workH: number;
  let scale: number;
  let rRaw: Float32Array;
  let gRaw: Float32Array;
  let bRaw: Float32Array;

  if ('rgba' in source) {
    srcW = source.width;
    srcH = source.height;
    const targetScale = Math.min(1, MAX_WORK_DIM / Math.max(srcW, srcH));
    workW = Math.max(16, Math.round(srcW * targetScale));
    workH = Math.max(16, Math.round(srcH * targetScale));
    scale = workW / srcW;
    const rgb = resampleRgb(source.rgba, srcW, srcH, workW, workH);
    rRaw = rgb.r;
    gRaw = rgb.g;
    bRaw = rgb.b;
  } else {
    srcW = source.width;
    srcH = source.height;
    const work = extractWorkRgbaFromCanvas(source);
    workW = work.workW;
    workH = work.workH;
    scale = work.scale;
    const rgb = resampleRgb(work.rgba, workW, workH, workW, workH);
    rRaw = rgb.r;
    gRaw = rgb.g;
    bRaw = rgb.b;
  }

  const n = workW * workH;
  const tmp = new Float32Array(n);
  const r = new Float32Array(n);
  const g = new Float32Array(n);
  const b = new Float32Array(n);
  smoothChannel3x3(rRaw, tmp, r, workW, workH);
  smoothChannel3x3(gRaw, tmp, g, workW, workH);
  smoothChannel3x3(bRaw, tmp, b, workW, workH);

  // Max-channel RGB Sobel gradients
  const gx = new Float32Array(n);
  const gy = new Float32Array(n);
  const mag = new Float32Array(n);
  const hist = new Uint32Array(256);
  let nonZeroCount = 0;

  for (let y = 1; y < workH - 1; y++) {
    const rPrev = (y - 1) * workW;
    const rCur = y * workW;
    const rNext = (y + 1) * workW;
    for (let x = 1; x < workW - 1; x++) {
      const i = rCur + x;

      const rgx =
        -r[rPrev + x - 1] + r[rPrev + x + 1] - 2 * r[rCur + x - 1] + 2 * r[rCur + x + 1] - r[rNext + x - 1] + r[rNext + x + 1];
      const rgy =
        -r[rPrev + x - 1] - 2 * r[rPrev + x] - r[rPrev + x + 1] + r[rNext + x - 1] + 2 * r[rNext + x] + r[rNext + x + 1];
      let bestGx = rgx;
      let bestGy = rgy;
      let bestSq = rgx * rgx + rgy * rgy;

      const ggx =
        -g[rPrev + x - 1] + g[rPrev + x + 1] - 2 * g[rCur + x - 1] + 2 * g[rCur + x + 1] - g[rNext + x - 1] + g[rNext + x + 1];
      const ggy =
        -g[rPrev + x - 1] - 2 * g[rPrev + x] - g[rPrev + x + 1] + g[rNext + x - 1] + 2 * g[rNext + x] + g[rNext + x + 1];
      const gSq = ggx * ggx + ggy * ggy;
      if (gSq > bestSq) {
        bestSq = gSq;
        bestGx = ggx;
        bestGy = ggy;
      }

      const bgx =
        -b[rPrev + x - 1] + b[rPrev + x + 1] - 2 * b[rCur + x - 1] + 2 * b[rCur + x + 1] - b[rNext + x - 1] + b[rNext + x + 1];
      const bgy =
        -b[rPrev + x - 1] - 2 * b[rPrev + x] - b[rPrev + x + 1] + b[rNext + x - 1] + 2 * b[rNext + x] + b[rNext + x + 1];
      const bSq = bgx * bgx + bgy * bgy;
      if (bSq > bestSq) {
        bestSq = bSq;
        bestGx = bgx;
        bestGy = bgy;
      }

      gx[i] = bestGx;
      gy[i] = bestGy;
      const m = Math.sqrt(bestSq);
      mag[i] = m;
      if (m > 4) {
        const bin = Math.min(255, m >> 2);
        hist[bin]++;
        nonZeroCount++;
      }
    }
  }

  // Adaptive edge threshold at ~84th percentile of active gradients
  let edgeThresh = 32;
  if (nonZeroCount > 100) {
    const target = Math.floor(nonZeroCount * 0.84);
    let acc = 0;
    for (let bin = 0; bin < 256; bin++) {
      acc += hist[bin];
      if (acc >= target) {
        edgeThresh = Math.max(24, Math.min(84, (bin + 1) * 4));
        break;
      }
    }
  }

  // Non-maximum suppression along quantized gradient direction for 1-px edge ridges
  const ridge = new Float32Array(n);
  const weakThresh = edgeThresh * 0.65;

  for (let y = 1; y < workH - 1; y++) {
    const row = y * workW;
    for (let x = 1; x < workW - 1; x++) {
      const i = row + x;
      const m = mag[i];
      if (m < weakThresh) continue;

      const ax = Math.abs(gx[i]);
      const ay = Math.abs(gy[i]);
      let m1: number;
      let m2: number;

      if (ax > ay * 2.4142) {
        m1 = mag[i - 1];
        m2 = mag[i + 1];
      } else if (ay > ax * 2.4142) {
        m1 = mag[i - workW];
        m2 = mag[i + workW];
      } else if (gx[i] * gy[i] > 0) {
        m1 = mag[i - workW - 1];
        m2 = mag[i + workW + 1];
      } else {
        m1 = mag[i - workW + 1];
        m2 = mag[i + workW - 1];
      }

      if (m >= m1 && m > m2) {
        ridge[i] = m;
      }
    }
  }

  // Straight line segments from NMS edge ridges
  const lines = extractStraightLines(ridge, gx, gy, workW, workH, edgeThresh, weakThresh, scale);

  // Shi-Tomasi corners via 5x5 structure tensor on max-channel gradients
  const corners = extractCorners(gx, gy, workW, workH, edgeThresh, scale, lines);

  return {
    srcW,
    srcH,
    workW,
    workH,
    scale,
    mag,
    ridge,
    gx,
    gy,
    edgeThresh,
    corners,
    lines,
  };
}

interface RawSegment {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  nx: number;
  ny: number;
  tx: number;
  ty: number;
  length: number;
  strength: number;
}

function extractStraightLines(
  ridge: Float32Array,
  gx: Float32Array,
  gy: Float32Array,
  w: number,
  h: number,
  strongThresh: number,
  weakThresh: number,
  scale: number,
): DetectedEdgeLine[] {
  const n = w * h;
  const visited = new Uint8Array(n);
  const seeds: number[] = [];

  for (let i = 0; i < n; i++) {
    if (ridge[i] >= strongThresh) {
      seeds.push(i);
    }
  }
  seeds.sort((a, b) => ridge[b] - ridge[a]);

  const minLenWork = Math.max(18, Math.min(36, Math.min(w, h) * 0.055));
  const cosAngleTol = Math.cos((15 * Math.PI) / 180);
  const queue = new Int32Array(n);
  const regionPts: number[] = [];
  const rawSegments: RawSegment[] = [];

  for (let s = 0; s < seeds.length; s++) {
    const seed = seeds[s];
    if (visited[seed]) continue;

    const sMag = ridge[seed];
    const seedNx = gx[seed] / sMag;
    const seedNy = gy[seed] / sMag;

    let qHead = 0;
    let qTail = 0;
    queue[qTail++] = seed;
    visited[seed] = 1;
    regionPts.length = 0;

    let sumNx = seedNx * sMag;
    let sumNy = seedNy * sMag;
    let meanNx = seedNx;
    let meanNy = seedNy;
    let sumW = 0;
    let sumX = 0;
    let sumY = 0;

    while (qHead < qTail) {
      const idx = queue[qHead++];
      const x = idx % w;
      const y = (idx - x) / w;
      const weight = ridge[idx];
      regionPts.push(idx);
      sumW += weight;
      sumX += x * weight;
      sumY += y * weight;

      const curMx = sumX / sumW;
      const curMy = sumY / sumW;

      const yMin = y > 1 ? y - 1 : 1;
      const yMax = y + 1 < h - 1 ? y + 1 : h - 2;
      const xMin = x > 1 ? x - 1 : 1;
      const xMax = x + 1 < w - 1 ? x + 1 : w - 2;

      for (let ny = yMin; ny <= yMax; ny++) {
        const row = ny * w;
        for (let nx = xMin; nx <= xMax; nx++) {
          const nIdx = row + nx;
          if (visited[nIdx]) continue;
          const nMag = ridge[nIdx];
          if (nMag < weakThresh) continue;

          const pnx = gx[nIdx] / nMag;
          const pny = gy[nIdx] / nMag;
          const dot = pnx * meanNx + pny * meanNy;
          if (Math.abs(dot) < cosAngleTol) continue;

          const perpDist = Math.abs((nx - curMx) * meanNx + (ny - curMy) * meanNy);
          if (regionPts.length >= 6 && perpDist > 1.8) continue;

          visited[nIdx] = 1;
          queue[qTail++] = nIdx;

          const sign = dot >= 0 ? 1 : -1;
          sumNx += sign * pnx * nMag;
          sumNy += sign * pny * nMag;
          const normLen = Math.hypot(sumNx, sumNy);
          if (normLen > 1e-6) {
            meanNx = sumNx / normLen;
            meanNy = sumNy / normLen;
          }
        }
      }
    }

    if (regionPts.length < minLenWork * 0.65) continue;

    // Weighted PCA line fit over region pixels
    const mx = sumX / sumW;
    const my = sumY / sumW;
    let cxx = 0;
    let cyy = 0;
    let cxy = 0;
    for (let k = 0; k < regionPts.length; k++) {
      const idx = regionPts[k];
      const px = idx % w;
      const py = (idx - px) / w;
      const wt = ridge[idx];
      const dx = px - mx;
      const dy = py - my;
      cxx += wt * dx * dx;
      cyy += wt * dy * dy;
      cxy += wt * dx * dy;
    }

    const theta = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
    const tx = Math.cos(theta);
    const ty = Math.sin(theta);
    const nx = -ty;
    const ny = tx;

    let minT = Number.POSITIVE_INFINITY;
    let maxT = Number.NEGATIVE_INFINITY;
    let perpSum = 0;
    let inlierCount = 0;

    for (let k = 0; k < regionPts.length; k++) {
      const idx = regionPts[k];
      const px = idx % w;
      const py = (idx - px) / w;
      const dx = px - mx;
      const dy = py - my;
      const perp = Math.abs(dx * nx + dy * ny);
      if (perp <= 1.5) {
        const t = dx * tx + dy * ty;
        if (t < minT) minT = t;
        if (t > maxT) maxT = t;
        perpSum += perp;
        inlierCount++;
      }
    }

    const segLen = maxT - minT;
    if (segLen < minLenWork || inlierCount < segLen * 0.55) continue;
    if (perpSum / inlierCount > 0.85) continue;

    rawSegments.push({
      x0: mx + minT * tx,
      y0: my + minT * ty,
      x1: mx + maxT * tx,
      y1: my + maxT * ty,
      nx,
      ny,
      tx,
      ty,
      length: segLen,
      strength: sumW / regionPts.length,
    });
  }

  // Merge collinear nearly-touching segments into cleaner complete edges
  rawSegments.sort((a, b) => b.length - a.length);
  const merged: RawSegment[] = [];
  const used = new Uint8Array(rawSegments.length);
  const mergeCos = Math.cos((6 * Math.PI) / 180);

  for (let i = 0; i < rawSegments.length; i++) {
    if (used[i]) continue;
    used[i] = 1;
    let cur = { ...rawSegments[i] };

    let changed = true;
    while (changed) {
      changed = false;
      for (let j = i + 1; j < rawSegments.length; j++) {
        if (used[j]) continue;
        const other = rawSegments[j];
        if (Math.abs(cur.tx * other.tx + cur.ty * other.ty) < mergeCos) continue;

        const omx = 0.5 * (other.x0 + other.x1);
        const omy = 0.5 * (other.y0 + other.y1);
        const perp = Math.abs((omx - cur.x0) * cur.nx + (omy - cur.y0) * cur.ny);
        if (perp > 2.2) continue;

        const tA = (other.x0 - cur.x0) * cur.tx + (other.y0 - cur.y0) * cur.ty;
        const tB = (other.x1 - cur.x0) * cur.tx + (other.y1 - cur.y0) * cur.ty;
        const oMin = Math.min(tA, tB);
        const oMax = Math.max(tA, tB);

        const gap = Math.max(0, oMin - cur.length, -oMax);
        if (gap > 7) continue;

        const newMin = Math.min(0, oMin);
        const newMax = Math.max(cur.length, oMax);
        cur = {
          ...cur,
          x0: cur.x0 + newMin * cur.tx,
          y0: cur.y0 + newMin * cur.ty,
          x1: cur.x0 + newMax * cur.tx,
          y1: cur.y0 + newMax * cur.ty,
          length: newMax - newMin,
          strength: Math.max(cur.strength, other.strength),
        };
        used[j] = 1;
        changed = true;
      }
    }

    merged.push(cur);
  }

  const invScale = 1 / scale;
  return merged
    .sort((a, b) => b.length * b.strength - a.length * a.strength)
    .slice(0, 90)
    .map((seg) => ({
      a: { x: seg.x0 * invScale, y: seg.y0 * invScale },
      b: { x: seg.x1 * invScale, y: seg.y1 * invScale },
      lengthPx: seg.length * invScale,
      strength: seg.strength,
      tx: seg.tx,
      ty: seg.ty,
    }));
}

function extractCorners(
  gx: Float32Array,
  gy: Float32Array,
  w: number,
  h: number,
  edgeThresh: number,
  scale: number,
  lines: DetectedEdgeLine[],
): SnapCorner[] {
  const n = w * h;
  const ixx = new Float32Array(n);
  const iyy = new Float32Array(n);
  const ixy = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const x = gx[i];
    const y = gy[i];
    ixx[i] = x * x;
    iyy[i] = y * y;
    ixy[i] = x * y;
  }

  const tmp = new Float32Array(n);
  const sxx = new Float32Array(n);
  const syy = new Float32Array(n);
  const sxy = new Float32Array(n);
  boxSmooth5(ixx, tmp, sxx, w, h);
  boxSmooth5(iyy, tmp, syy, w, h);
  boxSmooth5(ixy, tmp, sxy, w, h);

  const response = new Float32Array(n);
  let maxResp = 0;
  for (let y = 3; y < h - 3; y++) {
    const row = y * w;
    for (let x = 3; x < w - 3; x++) {
      const i = row + x;
      const a = sxx[i];
      const d = syy[i];
      const b = sxy[i];
      const diff = a - d;
      const lambdaMin = 0.5 * (a + d - Math.sqrt(diff * diff + 4 * b * b));
      response[i] = lambdaMin;
      if (lambdaMin > maxResp) maxResp = lambdaMin;
    }
  }

  const minFloor = edgeThresh * edgeThresh * 0.22;
  const cornerThresh = Math.max(minFloor, maxResp * 0.035);
  const invScale = 1 / scale;
  const corners: SnapCorner[] = [];

  for (let y = 4; y < h - 4; y++) {
    const row = y * w;
    for (let x = 4; x < w - 4; x++) {
      const i = row + x;
      const v = response[i];
      if (v < cornerThresh) continue;

      let isMax = true;
      for (let dy = -3; dy <= 3 && isMax; dy++) {
        const r = (y + dy) * w;
        for (let dx = -3; dx <= 3; dx++) {
          if (dx === 0 && dy === 0) continue;
          if (response[r + x + dx] > v) {
            isMax = false;
            break;
          }
        }
      }
      if (!isMax) continue;

      // Parabolic sub-pixel peak refinement
      const rxm = response[i - 1];
      const rxp = response[i + 1];
      const rym = response[i - w];
      const ryp = response[i + w];
      const dxDen = rxm - 2 * v + rxp;
      const dyDen = rym - 2 * v + ryp;
      const subX = Math.abs(dxDen) > 1e-6 ? Math.max(-0.5, Math.min(0.5, (0.5 * (rxm - rxp)) / dxDen)) : 0;
      const subY = Math.abs(dyDen) > 1e-6 ? Math.max(-0.5, Math.min(0.5, (0.5 * (rym - ryp)) / dyDen)) : 0;

      corners.push({
        x: (x + subX) * invScale,
        y: (y + subY) * invScale,
        strength: Math.sqrt(v),
      });
    }
  }

  // Add intersections of nearby non-parallel straight edges as crisp virtual corners
  const maxExtPx = 10 * invScale;
  const topLines = lines.slice(0, 40);
  for (let i = 0; i < topLines.length; i++) {
    const l1 = topLines[i];
    for (let j = i + 1; j < topLines.length; j++) {
      const l2 = topLines[j];
      const det = l1.tx * l2.ty - l1.ty * l2.tx;
      if (Math.abs(det) < 0.34) continue; // require >= ~20 deg angle between edges

      const dx = l2.a.x - l1.a.x;
      const dy = l2.a.y - l1.a.y;
      const t1 = (dx * l2.ty - dy * l2.tx) / det;
      const t2 = (dx * l1.ty - dy * l1.tx) / det;

      const nearEnd1 = Math.min(Math.abs(t1), Math.abs(t1 - l1.lengthPx));
      const nearEnd2 = Math.min(Math.abs(t2), Math.abs(t2 - l2.lengthPx));
      if (nearEnd1 > maxExtPx || nearEnd2 > maxExtPx) continue;

      const ix = l1.a.x + t1 * l1.tx;
      const iy = l1.a.y + t1 * l1.ty;
      if (ix < 0 || ix > w * invScale || iy < 0 || iy > h * invScale) continue;

      const dup = corners.some((c) => Math.hypot(c.x - ix, c.y - iy) < 5 * invScale);
      if (!dup) {
        corners.push({
          x: ix,
          y: iy,
          strength: Math.max(l1.strength, l2.strength) * 1.15,
        });
      }
    }
  }

  corners.sort((a, b) => b.strength - a.strength);
  return corners.slice(0, 350);
}

/**
 * Magnetically snaps an image-space point to the strongest nearby corner
 * (highest priority) or crisp edge within `searchRadiusPx` image pixels.
 */
export function snapImagePoint(
  index: EdgeSnapIndex,
  rawPoint: Point,
  searchRadiusPx: number,
): SnapResult {
  if (searchRadiusPx <= 0.5) {
    return { point: rawPoint, kind: 'none', snapped: false, distancePx: Infinity };
  }

  // 1. Corners (highest priority, slightly generous capture radius for crisp corner lock)
  const cornerRadius = searchRadiusPx * 1.15;
  let bestCorner: SnapCorner | null = null;
  let bestCornerDist = Infinity;
  let bestCornerScore = Infinity;

  for (let i = 0; i < index.corners.length; i++) {
    const c = index.corners[i];
    const d = Math.hypot(c.x - rawPoint.x, c.y - rawPoint.y);
    if (d > cornerRadius) continue;
    const score = d / (0.85 + 0.15 * Math.min(3, c.strength / Math.max(1, index.edgeThresh)));
    if (score < bestCornerScore) {
      bestCornerScore = score;
      bestCorner = c;
      bestCornerDist = d;
    }
  }

  if (bestCorner) {
    return {
      point: { x: bestCorner.x, y: bestCorner.y },
      kind: 'corner',
      snapped: true,
      distancePx: bestCornerDist,
    };
  }

  // 2. Detected straight line segments (smooth sub-pixel projection + endpoint lock)
  let bestLinePt: Point | null = null;
  let bestLineDist = searchRadiusPx;
  let bestLineTangent: Point | undefined;
  let bestLineIsEndpoint = false;

  for (let i = 0; i < index.lines.length; i++) {
    const line = index.lines[i];
    const dx = rawPoint.x - line.a.x;
    const dy = rawPoint.y - line.a.y;
    const t = dx * line.tx + dy * line.ty;
    const clampedT = Math.max(0, Math.min(line.lengthPx, t));
    const px = line.a.x + clampedT * line.tx;
    const py = line.a.y + clampedT * line.ty;
    const d = Math.hypot(rawPoint.x - px, rawPoint.y - py);

    if (d < bestLineDist) {
      bestLineDist = d;
      const nearStart = Math.hypot(rawPoint.x - line.a.x, rawPoint.y - line.a.y);
      const nearEnd = Math.hypot(rawPoint.x - line.b.x, rawPoint.y - line.b.y);
      if (nearStart <= searchRadiusPx * 0.7) {
        bestLinePt = line.a;
        bestLineIsEndpoint = true;
      } else if (nearEnd <= searchRadiusPx * 0.7) {
        bestLinePt = line.b;
        bestLineIsEndpoint = true;
      } else {
        bestLinePt = { x: px, y: py };
        bestLineIsEndpoint = false;
      }
      bestLineTangent = { x: line.tx, y: line.ty };
    }
  }

  if (bestLinePt) {
    return {
      point: bestLinePt,
      kind: bestLineIsEndpoint ? 'corner' : 'edge',
      snapped: true,
      distancePx: bestLineDist,
      tangent: bestLineTangent,
    };
  }

  // 3. NMS edge ridge pixels with parabolic sub-pixel refinement along gradient normal
  const { workW, workH, scale, ridge, mag, gx, gy, edgeThresh } = index;
  const wx = rawPoint.x * scale;
  const wy = rawPoint.y * scale;
  const rWork = Math.max(1, Math.ceil(searchRadiusPx * scale));
  const x0 = Math.max(1, Math.floor(wx - rWork));
  const x1 = Math.min(workW - 2, Math.ceil(wx + rWork));
  const y0 = Math.max(1, Math.floor(wy - rWork));
  const y1 = Math.min(workH - 2, Math.ceil(wy + rWork));
  const rWorkSq = (searchRadiusPx * scale) ** 2;

  let bestIdx = -1;
  let bestScore = Infinity;

  for (let y = y0; y <= y1; y++) {
    const row = y * workW;
    const dy = y - wy;
    for (let x = x0; x <= x1; x++) {
      const idx = row + x;
      const rm = ridge[idx];
      if (rm < edgeThresh * 0.75) continue;
      const dx = x - wx;
      const dSq = dx * dx + dy * dy;
      if (dSq > rWorkSq) continue;
      const d = Math.sqrt(dSq);
      const score = d / (0.7 + 0.3 * Math.min(3, rm / Math.max(1, edgeThresh)));
      if (score < bestScore) {
        bestScore = score;
        bestIdx = idx;
      }
    }
  }

  if (bestIdx >= 0) {
    const bx = bestIdx % workW;
    const by = (bestIdx - bx) / workW;
    const bm = mag[bestIdx];
    const nx = bm > 1e-6 ? gx[bestIdx] / bm : 0;
    const ny = bm > 1e-6 ? gy[bestIdx] / bm : 0;

    // 3-point parabolic sub-pixel refinement along gradient normal
    const pxPlus = Math.max(0, Math.min(workW - 1, Math.round(bx + nx)));
    const pyPlus = Math.max(0, Math.min(workH - 1, Math.round(by + ny)));
    const pxMinus = Math.max(0, Math.min(workW - 1, Math.round(bx - nx)));
    const pyMinus = Math.max(0, Math.min(workH - 1, Math.round(by - ny)));
    const mPlus = mag[pyPlus * workW + pxPlus];
    const mMinus = mag[pyMinus * workW + pxMinus];
    const denom = mMinus - 2 * bm + mPlus;
    const offset = Math.abs(denom) > 1e-6 ? Math.max(-0.5, Math.min(0.5, (0.5 * (mMinus - mPlus)) / denom)) : 0;

    const invScale = 1 / scale;
    const snappedPt = {
      x: (bx + offset * nx) * invScale,
      y: (by + offset * ny) * invScale,
    };

    return {
      point: snappedPt,
      kind: 'edge',
      snapped: true,
      distancePx: Math.hypot(snappedPt.x - rawPoint.x, snappedPt.y - rawPoint.y),
      tangent: { x: -ny, y: nx },
    };
  }

  return { point: rawPoint, kind: 'none', snapped: false, distancePx: Infinity };
}

function pointInConvexQuad(p: Point, quad: Quad, marginPx: number): boolean {
  // Expand quad outward from centroid by marginPx before checking containment.
  const cx = (quad[0].x + quad[1].x + quad[2].x + quad[3].x) * 0.25;
  const cy = (quad[0].y + quad[1].y + quad[2].y + quad[3].y) * 0.25;
  const expanded: Point[] = quad.map((q) => {
    const dx = q.x - cx;
    const dy = q.y - cy;
    const len = Math.hypot(dx, dy) || 1;
    return { x: q.x + (dx / len) * marginPx, y: q.y + (dy / len) * marginPx };
  });

  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const a = expanded[i];
    const b = expanded[(i + 1) & 3];
    const cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
    if (Math.abs(cross) < 1e-6) continue;
    const s = cross > 0 ? 1 : -1;
    if (sign === 0) sign = s;
    else if (sign !== s) return false;
  }
  return true;
}

function distPointToSegment(p: Point, a: Point, b: Point): number {
  const vx = b.x - a.x;
  const vy = b.y - a.y;
  const lenSq = vx * vx + vy * vy;
  if (lenSq < 1e-6) return distance(p, a);
  const t = Math.max(0, Math.min(1, ((p.x - a.x) * vx + (p.y - a.y) * vy) / lenSq));
  return Math.hypot(p.x - (a.x + t * vx), p.y - (a.y + t * vy));
}

/**
 * Returns prominent straight object edge segments excluding the reference card itself.
 */
export function getObjectEdgeLines(
  index: EdgeSnapIndex,
  cardQuad?: Quad | null,
): DetectedEdgeLine[] {
  if (!cardQuad) return index.lines;

  const minCardEdge = Math.min(
    distance(cardQuad[0], cardQuad[1]),
    distance(cardQuad[1], cardQuad[2]),
    distance(cardQuad[2], cardQuad[3]),
    distance(cardQuad[3], cardQuad[0]),
  );
  const margin = Math.max(8, minCardEdge * 0.14);

  return index.lines.filter((line) => {
    const mid = { x: 0.5 * (line.a.x + line.b.x), y: 0.5 * (line.a.y + line.b.y) };
    const midInside = pointInConvexQuad(mid, cardQuad, margin);
    const aInside = pointInConvexQuad(line.a, cardQuad, margin);
    const bInside = pointInConvexQuad(line.b, cardQuad, margin);
    // Reject edges lying on or inside the reference card
    return !(midInside && (aInside || bInside));
  });
}

/**
 * Finds the best prominent straight object edge near `imagePoint` for one-tap
 * edge measurement, automatically filtering out the reference card itself.
 */
export function findNearestAutoEdge(
  index: EdgeSnapIndex,
  imagePoint: Point,
  searchRadiusPx: number,
  cardQuad?: Quad | null,
): DetectedEdgeLine | null {
  const candidates = getObjectEdgeLines(index, cardQuad);
  let best: DetectedEdgeLine | null = null;
  let bestScore = Infinity;

  for (let i = 0; i < candidates.length; i++) {
    const line = candidates[i];
    const d = distPointToSegment(imagePoint, line.a, line.b);
    if (d > searchRadiusPx) continue;

    // Slight preference for longer, clearer edges when two segments are nearly equidistant
    const score = d - Math.min(searchRadiusPx * 0.2, line.lengthPx * 0.015);
    if (score < bestScore) {
      bestScore = score;
      best = line;
    }
  }

  return best;
}
