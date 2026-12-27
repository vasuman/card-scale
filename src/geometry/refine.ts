import { distance, isConvexQuad, orderCornersLongEdgeFirst, quadArea } from './homography';
import type { Point, Quad, RefinementResult } from './types';

export interface Line2D {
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

const MID_START = 0.175;
const MID_END = 0.825;

export function extractLuma(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): Float32Array {
  const n = width * height;
  const luma = new Float32Array(n);
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    luma[i] = 0.2126 * rgba[p] + 0.7152 * rgba[p + 1] + 0.0722 * rgba[p + 2];
  }
  return luma;
}

export function sampleBilinear(
  luma: Float32Array,
  width: number,
  height: number,
  x: number,
  y: number,
): number {
  const cx = Math.max(0, Math.min(width - 1.0001, x));
  const cy = Math.max(0, Math.min(height - 1.0001, y));
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = Math.min(width - 1, x0 + 1);
  const y1 = Math.min(height - 1, y0 + 1);
  const fx = cx - x0;
  const fy = cy - y0;

  const row0 = y0 * width;
  const row1 = y1 * width;
  const v00 = luma[row0 + x0];
  const v10 = luma[row0 + x1];
  const v01 = luma[row1 + x0];
  const v11 = luma[row1 + x1];

  const top = v00 + fx * (v10 - v00);
  const bot = v01 + fx * (v11 - v01);
  return top + fy * (bot - top);
}

function lineFromPoints(p0: Point, p1: Point): Line2D | null {
  const dx = p1.x - p0.x;
  const dy = p1.y - p0.y;
  const len = Math.hypot(dx, dy);
  if (len < 1e-9) return null;
  const a = -dy / len;
  const b = dx / len;
  const c = -(a * p0.x + b * p0.y);
  return { a, b, c };
}

export function intersectLines(l1: Line2D, l2: Line2D): Point | null {
  const det = l1.a * l2.b - l2.a * l1.b;
  if (Math.abs(det) < 1e-8) return null;
  return {
    x: (l1.b * l2.c - l2.b * l1.c) / det,
    y: (l2.a * l1.c - l1.a * l2.c) / det,
  };
}

function projectPointOntoLine(p: Point, line: Line2D): Point {
  const d = line.a * p.x + line.b * p.y + line.c;
  return {
    x: p.x - d * line.a,
    y: p.y - d * line.b,
  };
}

function medianOf(values: number[]): number {
  if (values.length === 0) return 0;
  const copy = [...values].sort((a, b) => a - b);
  const mid = copy.length >> 1;
  return copy.length % 2 === 1 ? copy[mid] : 0.5 * (copy[mid - 1] + copy[mid]);
}

function angleDiffCos(l1: Line2D, l2: Line2D): number {
  return Math.abs(l1.a * l2.a + l1.b * l2.b);
}

/**
 * Fits a 2D line via deterministic consensus initialization followed by
 * Huber-weighted Iteratively Reweighted Least Squares (weighted total least squares).
 */
export function fitLineHuberIRLS(
  points: readonly WeightedPoint[],
  referenceLine: Line2D,
  huberFloorPx = 0.35,
): { line: Line2D; meanResidual: number; medianResidual: number; inlierCount: number } | null {
  const n = points.length;
  if (n < 6) return null;

  const minCos = Math.cos((28 * Math.PI) / 180);
  const consensusThresh = Math.max(1.2, huberFloorPx * 3);

  // Deterministic well-separated pair consensus to resist edge outliers.
  let bestSeed: Line2D = referenceLine;
  let bestScore = -1;
  const stride = Math.max(1, Math.floor(n / 14));
  const minSep = Math.max(2, Math.floor(n / 5));

  for (let i = 0; i < n; i += stride) {
    for (let j = i + minSep; j < n; j += stride) {
      const candidate = lineFromPoints(points[i], points[j]);
      if (!candidate || angleDiffCos(candidate, referenceLine) < minCos) continue;
      let score = 0;
      for (let k = 0; k < n; k++) {
        const r = Math.abs(candidate.a * points[k].x + candidate.b * points[k].y + candidate.c);
        if (r < consensusThresh) {
          score += (1 - r / consensusThresh) * points[k].weight;
        }
      }
      if (score > bestScore) {
        bestScore = score;
        bestSeed = candidate;
      }
    }
  }

  let line = bestSeed;
  const residuals = new Array<number>(n);

  for (let iter = 0; iter < 14; iter++) {
    for (let i = 0; i < n; i++) {
      residuals[i] = Math.abs(line.a * points[i].x + line.b * points[i].y + line.c);
    }
    const mad = medianOf(residuals);
    const sigma = Math.max(huberFloorPx, 1.4826 * mad);
    const delta = 1.345 * sigma;

    let sumW = 0;
    let mx = 0;
    let my = 0;
    const weights = new Float64Array(n);

    for (let i = 0; i < n; i++) {
      const r = residuals[i];
      const huberW = r <= delta ? 1 : delta / r;
      const w = huberW * points[i].weight;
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

    const theta = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
    const a = -Math.sin(theta);
    const b = Math.cos(theta);
    const c = -(a * mx + b * my);
    line = { a, b, c };
  }

  let inlierCount = 0;
  let inlierSum = 0;
  const finalResiduals: number[] = [];
  for (let i = 0; i < n; i++) {
    const r = Math.abs(line.a * points[i].x + line.b * points[i].y + line.c);
    finalResiduals.push(r);
    if (r <= Math.max(1.5, huberFloorPx * 3.5)) {
      inlierCount++;
      inlierSum += r;
    }
  }

  return {
    line,
    meanResidual: inlierCount > 0 ? inlierSum / inlierCount : medianOf(finalResiduals),
    medianResidual: medianOf(finalResiduals),
    inlierCount,
  };
}

interface StationCandidate {
  posX: number;
  posY: number;
  posMag: number;
  negX: number;
  negY: number;
  negMag: number;
}

function sampleEdgeGradientPeaks(
  luma: Float32Array,
  width: number,
  height: number,
  pA: Point,
  pB: Point,
  centroid: Point,
  searchRadius: number,
  step: number,
): WeightedPoint[] {
  const dx = pB.x - pA.x;
  const dy = pB.y - pA.y;
  const len = Math.hypot(dx, dy);
  if (len < 12) return [];

  const tx = dx / len;
  const ty = dy / len;

  // Outward unit normal pointing away from the quad centroid.
  let nx = -ty;
  let ny = tx;
  const midX = 0.5 * (pA.x + pB.x);
  const midY = 0.5 * (pA.y + pB.y);
  if ((midX - centroid.x) * nx + (midY - centroid.y) * ny < 0) {
    nx = -nx;
    ny = -ny;
  }

  const numStations = Math.max(24, Math.min(96, Math.round(len * (MID_END - MID_START))));
  const halfSteps = Math.max(4, Math.ceil(searchRadius / step));
  const profileLen = 2 * halfSteps + 3;
  const profile = new Float32Array(profileLen);
  const grad = new Float32Array(profileLen);
  const minGrad = 3.0;
  const proxScale = Math.max(2, searchRadius * 0.7);

  const stations: StationCandidate[] = [];

  for (let i = 0; i < numStations; i++) {
    const t = MID_START + ((MID_END - MID_START) * (i + 0.5)) / numStations;
    const bx = pA.x + dx * t;
    const by = pA.y + dy * t;

    for (let k = 0; k < profileLen; k++) {
      const s = (k - halfSteps - 1) * step;
      const sx = bx + s * nx;
      const sy = by + s * ny;
      const v0 = sampleBilinear(luma, width, height, sx - 0.5 * tx, sy - 0.5 * ty);
      const v1 = sampleBilinear(luma, width, height, sx, sy);
      const v2 = sampleBilinear(luma, width, height, sx + 0.5 * tx, sy + 0.5 * ty);
      profile[k] = (v0 + 2 * v1 + v2) * 0.25;
    }

    const inv2Step = 0.5 / step;
    for (let k = 1; k < profileLen - 1; k++) {
      grad[k] = (profile[k + 1] - profile[k - 1]) * inv2Step;
    }

    let bestPosIdx = -1;
    let bestPosScore = 0;
    let bestNegIdx = -1;
    let bestNegScore = 0;

    for (let k = 2; k < profileLen - 2; k++) {
      const g = grad[k];
      const s = (k - halfSteps - 1) * step;
      const prox = 1 / (1 + (s / proxScale) * (s / proxScale));

      if (g > minGrad && g >= grad[k - 1] && g >= grad[k + 1]) {
        const sc = g * prox;
        if (sc > bestPosScore) {
          bestPosScore = sc;
          bestPosIdx = k;
        }
      } else if (g < -minGrad && g <= grad[k - 1] && g <= grad[k + 1]) {
        const sc = -g * prox;
        if (sc > bestNegScore) {
          bestNegScore = sc;
          bestNegIdx = k;
        }
      }
    }

    const refineOffset = (idx: number, sign: number): number => {
      const gm = grad[idx - 1] * sign;
      const g0 = grad[idx] * sign;
      const gp = grad[idx + 1] * sign;
      const denom = gm - 2 * g0 + gp;
      const sub = Math.abs(denom) > 1e-6 ? Math.max(-0.5, Math.min(0.5, (0.5 * (gm - gp)) / denom)) : 0;
      return (idx + sub - halfSteps - 1) * step;
    };

    const cand: StationCandidate = {
      posX: 0,
      posY: 0,
      posMag: 0,
      negX: 0,
      negY: 0,
      negMag: 0,
    };

    if (bestPosIdx >= 0) {
      const sStar = refineOffset(bestPosIdx, 1);
      cand.posX = bx + sStar * nx;
      cand.posY = by + sStar * ny;
      cand.posMag = grad[bestPosIdx];
    }
    if (bestNegIdx >= 0) {
      const sStar = refineOffset(bestNegIdx, -1);
      cand.negX = bx + sStar * nx;
      cand.negY = by + sStar * ny;
      cand.negMag = -grad[bestNegIdx];
    }

    if (cand.posMag > 0 || cand.negMag > 0) {
      stations.push(cand);
    }
  }

  if (stations.length < 6) return [];

  // Prefer consistent border polarity when a dominant polarity exists (>= 62%),
  // suppressing opposite-polarity interior graphics without breaking two-tone cards.
  let posWins = 0;
  let negWins = 0;
  for (const st of stations) {
    if (st.posMag >= st.negMag) posWins++;
    else negWins++;
  }
  const totalWins = posWins + negWins;
  const polarityMode: 'pos' | 'neg' | 'both' =
    posWins / totalWins >= 0.62 ? 'pos' : negWins / totalWins >= 0.62 ? 'neg' : 'both';

  const points: WeightedPoint[] = [];
  for (const st of stations) {
    if (polarityMode === 'pos' && st.posMag > 0) {
      points.push({ x: st.posX, y: st.posY, weight: Math.min(4, Math.sqrt(st.posMag / 10)) });
    } else if (polarityMode === 'neg' && st.negMag > 0) {
      points.push({ x: st.negX, y: st.negY, weight: Math.min(4, Math.sqrt(st.negMag / 10)) });
    } else if (polarityMode === 'both') {
      if (st.posMag >= st.negMag && st.posMag > 0) {
        points.push({ x: st.posX, y: st.posY, weight: Math.min(4, Math.sqrt(st.posMag / 10)) });
      } else if (st.negMag > 0) {
        points.push({ x: st.negX, y: st.negY, weight: Math.min(4, Math.sqrt(st.negMag / 10)) });
      }
    }
  }

  return points;
}

/**
 * Refines rough card corners to sub-pixel precision by fitting Huber-IRLS straight
 * lines strictly along the middle 65% of each edge (avoiding 3.18 mm rounded
 * ID-1 corners) and intersecting adjacent lines to recover sharp virtual corners.
 */
export function refineCardQuad(
  luma: Float32Array,
  width: number,
  height: number,
  roughCorners: Quad,
): RefinementResult {
  const ordered = orderCornersLongEdgeFirst(roughCorners);
  const edgeLens = [
    distance(ordered[0], ordered[1]),
    distance(ordered[1], ordered[2]),
    distance(ordered[2], ordered[3]),
    distance(ordered[3], ordered[0]),
  ];
  const minEdgeLen = Math.min(...edgeLens);
  if (minEdgeLen < 16) {
    return { quad: ordered, meanResidualPx: 0, snappedEdges: 0 };
  }

  const centroid: Point = {
    x: (ordered[0].x + ordered[1].x + ordered[2].x + ordered[3].x) * 0.25,
    y: (ordered[0].y + ordered[1].y + ordered[2].y + ordered[3].y) * 0.25,
  };

  const pass1Radius = Math.max(8, Math.min(30, minEdgeLen * 0.22));
  const pass2Radius = Math.max(2.5, Math.min(6, minEdgeLen * 0.05));
  const minAngleCos = Math.cos((28 * Math.PI) / 180);

  const fittedLines: Line2D[] = [];
  let snappedEdges = 0;
  let residualSum = 0;

  for (let e = 0; e < 4; e++) {
    const pA = ordered[e];
    const pB = ordered[(e + 1) & 3];
    const fallbackLine = lineFromPoints(pA, pB);
    if (!fallbackLine) {
      return { quad: ordered, meanResidualPx: 0, snappedEdges: 0 };
    }

    const pts1 = sampleEdgeGradientPeaks(luma, width, height, pA, pB, centroid, pass1Radius, 0.5);
    const fit1 = fitLineHuberIRLS(pts1, fallbackLine, 0.45);

    if (!fit1 || fit1.inlierCount < 6 || angleDiffCos(fit1.line, fallbackLine) < minAngleCos) {
      fittedLines.push(fallbackLine);
      continue;
    }

    const pA2 = projectPointOntoLine(pA, fit1.line);
    const pB2 = projectPointOntoLine(pB, fit1.line);
    const pts2 = sampleEdgeGradientPeaks(luma, width, height, pA2, pB2, centroid, pass2Radius, 0.25);
    const fit2 = fitLineHuberIRLS(pts2, fit1.line, 0.25);

    const bestFit =
      fit2 && fit2.inlierCount >= 6 && angleDiffCos(fit2.line, fallbackLine) >= minAngleCos
        ? fit2
        : fit1;

    const midX = 0.5 * (pA.x + pB.x);
    const midY = 0.5 * (pA.y + pB.y);
    const midShift = Math.abs(bestFit.line.a * midX + bestFit.line.b * midY + bestFit.line.c);

    if (midShift <= pass1Radius * 1.15) {
      fittedLines.push(bestFit.line);
      snappedEdges++;
      residualSum += bestFit.meanResidual;
    } else {
      fittedLines.push(fallbackLine);
    }
  }

  if (snappedEdges === 0) {
    return { quad: ordered, meanResidualPx: 0, snappedEdges: 0 };
  }

  const corners: Point[] = [];
  for (let i = 0; i < 4; i++) {
    const prevLine = fittedLines[(i + 3) & 3];
    const nextLine = fittedLines[i];
    const pt = intersectLines(prevLine, nextLine);
    if (
      !pt ||
      !Number.isFinite(pt.x) ||
      !Number.isFinite(pt.y) ||
      pt.x < -width * 0.1 ||
      pt.x > width * 1.1 ||
      pt.y < -height * 0.1 ||
      pt.y > height * 1.1
    ) {
      return { quad: ordered, meanResidualPx: 0, snappedEdges: 0 };
    }
    corners.push(pt);
  }

  const candidateQuad = orderCornersLongEdgeFirst(corners);
  const roughArea = quadArea(ordered);
  const refinedArea = quadArea(candidateQuad);
  if (
    !isConvexQuad(candidateQuad) ||
    roughArea < 1e-6 ||
    refinedArea / roughArea < 0.55 ||
    refinedArea / roughArea > 1.75
  ) {
    return { quad: ordered, meanResidualPx: 0, snappedEdges: 0 };
  }

  return {
    quad: candidateQuad,
    meanResidualPx: residualSum / snappedEdges,
    snappedEdges,
  };
}
