import {
  distance,
  isConvexQuad,
  orderCornersLongEdgeFirst,
  quadArea,
} from './homography';
import type { Point, Quad } from './types';

export interface MaskQuadExtraction {
  quad: Quad;
  maskArea: number;
  rectArea: number;
  fillRatio: number;
}

interface Line2D {
  /** Normalized line equation: a*x + b*y + c = 0 with a^2 + b^2 = 1 */
  a: number;
  b: number;
  c: number;
}

interface WeightedPoint {
  x: number;
  y: number;
  weight: number;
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
    while (
      lower.length >= 2 &&
      cross2D(lower[lower.length - 2], lower[lower.length - 1], p) <= 1e-9
    ) {
      lower.pop();
    }
    lower.push(p);
  }

  const upper: Point[] = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (
      upper.length >= 2 &&
      cross2D(upper[upper.length - 2], upper[upper.length - 1], p) <= 1e-9
    ) {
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

function circularAngleDiffDeg(a: number, b: number): number {
  const diff = Math.abs(a - b) % 360;
  return diff > 180 ? 360 - diff : diff;
}

function intersectLines2D(l1: Line2D, l2: Line2D): Point | null {
  const det = l1.a * l2.b - l2.a * l1.b;
  if (Math.abs(det) < 1e-8) return null;
  return {
    x: (l1.b * l2.c - l2.b * l1.c) / det,
    y: (l2.a * l1.c - l1.a * l2.c) / det,
  };
}

function fitWeightedTLS(points: readonly WeightedPoint[]): Line2D | null {
  let sumW = 0;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    sumW += p.weight;
    mx += p.weight * p.x;
    my += p.weight * p.y;
  }
  if (sumW < 1e-9) return null;
  mx /= sumW;
  my /= sumW;

  let cxx = 0;
  let cyy = 0;
  let cxy = 0;
  for (let i = 0; i < points.length; i++) {
    const dx = points[i].x - mx;
    const dy = points[i].y - my;
    const w = points[i].weight;
    cxx += w * dx * dx;
    cyy += w * dy * dy;
    cxy += w * dx * dy;
  }

  if (cxx + cyy < 1e-12) return null;
  const theta = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
  const a = -Math.sin(theta);
  const b = Math.cos(theta);
  const c = -(a * mx + b * my);
  return { a, b, c };
}

function fitBoundaryHuberIRLS(points: readonly Point[], seed: Line2D): Line2D | null {
  const n = points.length;
  if (n < 6) return null;

  let line = seed;
  const residuals = new Array<number>(n);

  for (let iter = 0; iter < 8; iter++) {
    for (let i = 0; i < n; i++) {
      residuals[i] = Math.abs(line.a * points[i].x + line.b * points[i].y + line.c);
    }
    const sorted = [...residuals].sort((a, b) => a - b);
    const mad = sorted[n >> 1];
    const sigma = Math.max(0.4, 1.4826 * mad);
    const delta = 1.345 * sigma;

    let sumW = 0;
    let mx = 0;
    let my = 0;
    const weights = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const r = residuals[i];
      const w = r <= delta ? 1 : delta / r;
      weights[i] = w;
      sumW += w;
      mx += w * points[i].x;
      my += w * points[i].y;
    }
    if (sumW < 1e-9) return null;
    mx /= sumW;
    my /= sumW;

    let cxx = 0;
    let cyy = 0;
    let cxy = 0;
    for (let i = 0; i < n; i++) {
      const dx = points[i].x - mx;
      const dy = points[i].y - my;
      const w = weights[i];
      cxx += w * dx * dx;
      cyy += w * dy * dy;
      cxy += w * dx * dy;
    }
    if (cxx + cyy < 1e-12) return null;
    const theta = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
    const a = -Math.sin(theta);
    const b = Math.cos(theta);
    const c = -(a * mx + b * my);
    line = { a, b, c };
  }

  return line;
}

const HIST_BINS = 360;
const HIST_SIGMA_DEG = 4.5;
const HIST_KERNEL_RADIUS = 15;
const HIST_KERNEL = (() => {
  const arr = new Float64Array(2 * HIST_KERNEL_RADIUS + 1);
  for (let d = -HIST_KERNEL_RADIUS; d <= HIST_KERNEL_RADIUS; d++) {
    arr[d + HIST_KERNEL_RADIUS] = Math.exp(-0.5 * (d / HIST_SIGMA_DEG) ** 2);
  }
  return arr;
})();

/**
 * Fits a perspective trapezoid to a mask's convex hull and boundary pixels by
 * clustering directed hull-edge orientations into 4 cyclic sides, fitting each
 * side independently, and intersecting adjacent lines. Unlike `minAreaRect`,
 * opposite sides are not forced to be parallel, accurately initializing
 * strongly foreshortened/tilted cards.
 */
export function fitOrientationGroupedQuad(
  hull: readonly Point[],
  boundary?: readonly Point[],
): { corners: Quad; area: number } | null {
  const n = hull.length;
  if (n < 4) return null;

  interface HullEdge {
    p0: Point;
    p1: Point;
    len: number;
    deg: number;
  }

  const edges: HullEdge[] = [];
  const hist = new Float64Array(HIST_BINS);
  let minX = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;

  for (let i = 0; i < n; i++) {
    const p0 = hull[i];
    const p1 = hull[(i + 1) % n];
    if (p0.x < minX) minX = p0.x;
    if (p0.x > maxX) maxX = p0.x;
    if (p0.y < minY) minY = p0.y;
    if (p0.y > maxY) maxY = p0.y;

    const dx = p1.x - p0.x;
    const dy = p1.y - p0.y;
    const len = Math.hypot(dx, dy);
    if (len < 1e-6) continue;

    const deg = (((Math.atan2(dy, dx) * 180) / Math.PI) % 360 + 360) % 360;
    edges.push({ p0, p1, len, deg });

    const centerBin = Math.round(deg) % HIST_BINS;
    for (let d = -HIST_KERNEL_RADIUS; d <= HIST_KERNEL_RADIUS; d++) {
      const bin = (centerBin + d + HIST_BINS) % HIST_BINS;
      hist[bin] += len * HIST_KERNEL[d + HIST_KERNEL_RADIUS];
    }
  }

  if (edges.length < 4) return null;

  // Greedily pick 4 dominant directed orientations separated by >= 34 deg.
  const suppressed = new Uint8Array(HIST_BINS);
  const peakBins: number[] = [];
  const minPeakSep = 34;

  for (let k = 0; k < 4; k++) {
    let bestBin = -1;
    let bestVal = 0;
    for (let b = 0; b < HIST_BINS; b++) {
      if (!suppressed[b] && hist[b] > bestVal) {
        bestVal = hist[b];
        bestBin = b;
      }
    }
    if (bestBin < 0 || bestVal <= 0) return null;
    peakBins.push(bestBin);

    for (let d = -minPeakSep; d <= minPeakSep; d++) {
      suppressed[(bestBin + d + HIST_BINS) % HIST_BINS] = 1;
    }
  }

  peakBins.sort((a, b) => a - b);

  // Adjacent sides of a convex card quad must turn by a valid corner angle.
  for (let k = 0; k < 4; k++) {
    const gap = (peakBins[(k + 1) & 3] - peakBins[k] + HIST_BINS) % HIST_BINS;
    if (gap < 25 || gap > 165) return null;
  }

  // Group hull edges by closest peak orientation within +/- 22 deg.
  const sidePoints: WeightedPoint[][] = [[], [], [], []];
  for (const e of edges) {
    let bestSide = -1;
    let bestDiff = 22;
    for (let k = 0; k < 4; k++) {
      const diff = circularAngleDiffDeg(e.deg, peakBins[k]);
      if (diff <= bestDiff) {
        bestDiff = diff;
        bestSide = k;
      }
    }
    if (bestSide >= 0) {
      const halfW = e.len * 0.5;
      sidePoints[bestSide].push(
        { x: e.p0.x, y: e.p0.y, weight: halfW },
        { x: e.p1.x, y: e.p1.y, weight: halfW },
      );
    }
  }

  const initLines: Line2D[] = [];
  for (let k = 0; k < 4; k++) {
    if (sidePoints[k].length < 2) return null;
    const line = fitWeightedTLS(sidePoints[k]);
    if (!line) return null;
    initLines.push(line);
  }

  const intersectCyclic = (lines: readonly Line2D[]): Quad | null => {
    const pts: Point[] = [];
    const margin = Math.max(maxX - minX, maxY - minY) * 0.35 + 4;
    for (let k = 0; k < 4; k++) {
      const pt = intersectLines2D(lines[(k + 3) & 3], lines[k]);
      if (
        !pt ||
        !Number.isFinite(pt.x) ||
        !Number.isFinite(pt.y) ||
        pt.x < minX - margin ||
        pt.x > maxX + margin ||
        pt.y < minY - margin ||
        pt.y > maxY + margin
      ) {
        return null;
      }
      pts.push(pt);
    }
    const quad: Quad = [pts[0], pts[1], pts[2], pts[3]];
    return isConvexQuad(quad) ? quad : null;
  };

  const initQuad = intersectCyclic(initLines);
  if (!initQuad) return null;

  let finalQuad = initQuad;

  // Refine each side on the middle 75% of mask boundary pixels via Huber-IRLS
  // to suppress convex-hull sensitivity to single-pixel mask bumps and corner arcs.
  if (boundary && boundary.length >= 24) {
    const edgeLens = [
      distance(initQuad[0], initQuad[1]),
      distance(initQuad[1], initQuad[2]),
      distance(initQuad[2], initQuad[3]),
      distance(initQuad[3], initQuad[0]),
    ];
    const minEdgeLen = Math.min(...edgeLens);
    const tol = Math.max(2.5, Math.min(12, minEdgeLen * 0.09));
    const minCos = Math.cos((18 * Math.PI) / 180);

    const centroidX = (initQuad[0].x + initQuad[1].x + initQuad[2].x + initQuad[3].x) * 0.25;
    const centroidY = (initQuad[0].y + initQuad[1].y + initQuad[2].y + initQuad[3].y) * 0.25;

    const refinedLines: Line2D[] = [];
    for (let k = 0; k < 4; k++) {
      const pA = initQuad[k];
      const pB = initQuad[(k + 1) & 3];
      const ex = pB.x - pA.x;
      const ey = pB.y - pA.y;
      const len = edgeLens[k];
      if (len < 6) {
        refinedLines.push(initLines[k]);
        continue;
      }
      const tx = ex / len;
      const ty = ey / len;
      const nx = -ty;
      const ny = tx;

      const sideBoundary: Point[] = [];
      for (let i = 0; i < boundary.length; i++) {
        const bp = boundary[i];
        const rx = bp.x - pA.x;
        const ry = bp.y - pA.y;
        const t = (rx * tx + ry * ty) / len;
        if (t < 0.125 || t > 0.875) continue;
        const perp = Math.abs(rx * nx + ry * ny);
        if (perp <= tol) {
          sideBoundary.push(bp);
        }
      }

      const fitted = fitBoundaryHuberIRLS(sideBoundary, initLines[k]);
      if (
        fitted &&
        Math.abs(fitted.a * initLines[k].a + fitted.b * initLines[k].b) >= minCos
      ) {
        // Interior foreground boundary pixel centers sit ~0.5 px inside the continuous mask edge.
        const signedCentroidDist = fitted.a * centroidX + fitted.b * centroidY + fitted.c;
        const outSign = signedCentroidDist <= 0 ? 1 : -1;
        refinedLines.push({
          a: fitted.a,
          b: fitted.b,
          c: fitted.c - outSign * 0.5,
        });
      } else {
        refinedLines.push(initLines[k]);
      }
    }

    const candidate = intersectCyclic(refinedLines);
    if (candidate) {
      finalQuad = candidate;
    }
  }

  const area = quadArea(finalQuad);
  if (!Number.isFinite(area) || area < 1e-6) return null;

  return { corners: finalQuad, area };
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
  const fallbackRect = minAreaRect(hull);
  const trapezoid = fitOrientationGroupedQuad(hull, boundary);

  let chosen: { corners: Quad; area: number } | null = null;
  if (trapezoid) {
    const trapFill = area / trapezoid.area;
    const withinRectBound = !fallbackRect || trapezoid.area <= fallbackRect.area * 1.12;
    if (trapFill >= 0.5 && trapFill <= 1.25 && withinRectBound) {
      chosen = trapezoid;
    }
  }
  if (!chosen) {
    chosen = fallbackRect;
  }
  if (!chosen) return null;

  const mappedCorners: Point[] = chosen.corners.map((p) => ({
    x: originX + p.x * step,
    y: originY + p.y * step,
  }));

  const quad = orderCornersLongEdgeFirst(mappedCorners);
  const maskArea = area * step * step;
  const rectArea = chosen.area * step * step;
  const fillRatio = rectArea > 1e-6 ? maskArea / rectArea : 0;

  return {
    quad,
    maskArea,
    rectArea,
    fillRatio,
  };
}
