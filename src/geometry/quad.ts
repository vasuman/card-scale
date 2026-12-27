import { orderCornersLongEdgeFirst } from './homography';
import type { Point, Quad } from './types';

export interface MaskQuadExtraction {
  quad: Quad;
  maskArea: number;
  rectArea: number;
  fillRatio: number;
}

/**
 * Finds the largest 8-connected foreground component in a binary mask and
 * returns its boundary pixels along with its pixel area.
 */
export function extractLargestComponentBoundary(
  mask: Uint8Array,
  width: number,
  height: number,
): { boundary: Point[]; area: number } {
  const total = width * height;
  const labels = new Int32Array(total);
  const stack = new Int32Array(total);
  let nextLabel = 0;
  let bestLabel = 0;
  let bestArea = 0;

  for (let i = 0; i < total; i++) {
    if (mask[i] === 0 || labels[i] !== 0) continue;
    nextLabel++;
    let sp = 0;
    stack[sp++] = i;
    labels[i] = nextLabel;
    let count = 0;

    while (sp > 0) {
      const idx = stack[--sp];
      count++;
      const x = idx % width;
      const y = (idx - x) / width;

      const yMin = y > 0 ? y - 1 : 0;
      const yMax = y + 1 < height ? y + 1 : height - 1;
      const xMin = x > 0 ? x - 1 : 0;
      const xMax = x + 1 < width ? x + 1 : width - 1;

      for (let ny = yMin; ny <= yMax; ny++) {
        const row = ny * width;
        for (let nx = xMin; nx <= xMax; nx++) {
          const nIdx = row + nx;
          if (mask[nIdx] !== 0 && labels[nIdx] === 0) {
            labels[nIdx] = nextLabel;
            stack[sp++] = nIdx;
          }
        }
      }
    }

    if (count > bestArea) {
      bestArea = count;
      bestLabel = nextLabel;
    }
  }

  if (bestLabel === 0) {
    return { boundary: [], area: 0 };
  }

  const boundary: Point[] = [];
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const idx = row + x;
      if (labels[idx] !== bestLabel) continue;
      const isEdge =
        x === 0 ||
        x === width - 1 ||
        y === 0 ||
        y === height - 1 ||
        labels[idx - 1] !== bestLabel ||
        labels[idx + 1] !== bestLabel ||
        labels[idx - width] !== bestLabel ||
        labels[idx + width] !== bestLabel;
      if (isEdge) {
        boundary.push({ x, y });
      }
    }
  }

  return { boundary, area: bestArea };
}

function cross2D(o: Point, a: Point, b: Point): number {
  return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

/**
 * Andrew's monotone chain 2D convex hull in O(n log n).
 */
export function convexHull(points: readonly Point[]): Point[] {
  if (points.length <= 2) return [...points];

  const sorted = [...points].sort((a, b) => (a.x !== b.x ? a.x - b.x : a.y - b.y));
  const lower: Point[] = [];
  for (let i = 0; i < sorted.length; i++) {
    const p = sorted[i];
    while (lower.length >= 2 && cross2D(lower[lower.length - 2], lower[lower.length - 1], p) <= 1e-9) {
      lower.pop();
    }
    lower.push(p);
  }

  const upper: Point[] = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (upper.length >= 2 && cross2D(upper[upper.length - 2], upper[upper.length - 1], p) <= 1e-9) {
      upper.pop();
    }
    upper.push(p);
  }

  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

/**
 * Minimum-area oriented bounding rectangle over a convex hull using rotating
 * calipers across every hull edge orientation.
 */
export function minAreaRect(hull: readonly Point[]): { corners: Quad; area: number } | null {
  const n = hull.length;
  if (n < 3) return null;

  let bestArea = Number.POSITIVE_INFINITY;
  let bestCorners: Quad | null = null;

  for (let i = 0; i < n; i++) {
    const p0 = hull[i];
    const p1 = hull[(i + 1) % n];
    const ex = p1.x - p0.x;
    const ey = p1.y - p0.y;
    const len = Math.hypot(ex, ey);
    if (len < 1e-9) continue;

    const ux = ex / len;
    const uy = ey / len;
    const vx = -uy;
    const vy = ux;

    let minU = Number.POSITIVE_INFINITY;
    let maxU = Number.NEGATIVE_INFINITY;
    let minV = Number.POSITIVE_INFINITY;
    let maxV = Number.NEGATIVE_INFINITY;

    for (let j = 0; j < n; j++) {
      const p = hull[j];
      const projU = p.x * ux + p.y * uy;
      const projV = p.x * vx + p.y * vy;
      if (projU < minU) minU = projU;
      if (projU > maxU) maxU = projU;
      if (projV < minV) minV = projV;
      if (projV > maxV) maxV = projV;
    }

    const area = (maxU - minU) * (maxV - minV);
    if (area < bestArea) {
      bestArea = area;
      bestCorners = [
        { x: minU * ux + minV * vx, y: minU * uy + minV * vy },
        { x: maxU * ux + minV * vx, y: maxU * uy + minV * vy },
        { x: maxU * ux + maxV * vx, y: maxU * uy + maxV * vy },
        { x: minU * ux + maxV * vx, y: minU * uy + maxV * vy },
      ];
    }
  }

  if (!bestCorners || !Number.isFinite(bestArea) || bestArea < 1e-6) {
    return null;
  }

  return { corners: bestCorners, area: bestArea };
}

export function extractQuadFromMask(
  mask: Uint8Array,
  maskW: number,
  maskH: number,
  originX: number,
  originY: number,
  step: number,
): MaskQuadExtraction | null {
  const { boundary, area } = extractLargestComponentBoundary(mask, maskW, maskH);
  if (boundary.length < 4 || area < 16) return null;

  const hull = convexHull(boundary);
  const rect = minAreaRect(hull);
  if (!rect) return null;

  const mappedCorners: Point[] = rect.corners.map((p) => ({
    x: originX + p.x * step,
    y: originY + p.y * step,
  }));

  const quad = orderCornersLongEdgeFirst(mappedCorners);
  const maskArea = area * step * step;
  const rectArea = rect.area * step * step;
  const fillRatio = rectArea > 1e-6 ? maskArea / rectArea : 0;

  return {
    quad,
    maskArea,
    rectArea,
    fillRatio,
  };
}
