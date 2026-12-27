import { estimateFocalLengthPx, type PhotoExif } from '../utils/exif';
import {
  computeHomography,
  distance,
  ID1_ASPECT_RATIO,
  isConvexQuad,
  orderCornersLongEdgeFirst,
} from './homography';
import type { Point, Quad, RefinementResult } from './types';

export interface ProjectiveAnalysis {
  /** Rectified long/short aspect ratio computed via K^-1 * H (ID-1 true = 1.5858). */
  rectifiedAspectRatio: number;
  /** Relative deviation |AR_rect - 1.5858| / 1.5858. */
  aspectRatioRelError: number;
  /** |cos(angle)| between rectified card axes in K^-1 * H space (0 = orthogonal). */
  axisCosError: number;
  /** Estimated 3D card-plane viewing tilt in degrees (0 = fronto-parallel). */
  tiltDeg: number;
  /** Whether both vanishing points are well-conditioned enough to test f^2 > 0. */
  vpWellConditioned: boolean;
  /** Whether convergence is strong (> 8%) for checking implied focal plausibility. */
  vpStrongConvergence: boolean;
  /** Implied squared focal length f^2 = -(v1 - c) . (v2 - c) when both VPs are finite. */
  vpFSquared: number | null;
  /** True if VP orthogonality passes (f^2 > 0) or if VPs are near-parallel/unconditioned. */
  vpOrthogonalityValid: boolean;
  /** True if implied 35mm-eq focal length is plausible when strongly converged. */
  vpFocalPlausible: boolean;
  /** Focal length in pixels used for K. */
  focalLengthPx: number;
}

export interface RankedCardCandidate<T = unknown> {
  payload: T;
  quad: Quad;
  roughQuad: Quad;
  mlScore: number;
  fillRatio: number;
  refined: RefinementResult;
  projective: ProjectiveAnalysis;
  compositeScore: number;
}

interface Vec3 {
  x: number;
  y: number;
  z: number;
}

function cross3(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

function lineHomogeneous(p: Point, q: Point): Vec3 {
  return cross3({ x: p.x, y: p.y, z: 1 }, { x: q.x, y: q.y, z: 1 });
}

const FULL_FRAME_DIAGONAL_MM = 43.266615305567875;
const UNIT_SQUARE: readonly Point[] = [
  { x: 0, y: 0 },
  { x: 1, y: 0 },
  { x: 1, y: 1 },
  { x: 0, y: 1 },
];

/**
 * Evaluates projective rectangle invariants of a candidate card quad:
 *  1) Vanishing-point orthogonality (f^2 > 0, zero K required) when both
 *     opposite-edge pairs exhibit statistically significant convergence.
 *  2) EXIF-seeded K^-1 * H rectified aspect ratio (vs ISO ID-1 = 1.5858),
 *     axis orthogonality, and 3D viewing tilt angle.
 */
export function analyzeProjectiveGeometry(
  quad: Quad,
  imageWidth: number,
  imageHeight: number,
  exif?: PhotoExif | null,
): ProjectiveAnalysis {
  const ordered = orderCornersLongEdgeFirst(quad);
  const cx = imageWidth * 0.5;
  const cy = imageHeight * 0.5;
  const diagPx = Math.hypot(imageWidth, imageHeight);
  const focalLengthPx = estimateFocalLengthPx(imageWidth, imageHeight, exif);

  const len01 = distance(ordered[0], ordered[1]);
  const len23 = distance(ordered[2], ordered[3]);
  const len12 = distance(ordered[1], ordered[2]);
  const len30 = distance(ordered[3], ordered[0]);

  const maxLong = Math.max(len01, len23, 1e-6);
  const maxShort = Math.max(len12, len30, 1e-6);
  const convLong = Math.abs(len01 - len23) / maxLong;
  const convShort = Math.abs(len12 - len30) / maxShort;
  const minConvergence = Math.min(convLong, convShort);

  // 1) Vanishing-point orthogonality check: f^2 = -(v1 - c) . (v2 - c)
  const l01 = lineHomogeneous(ordered[0], ordered[1]);
  const l23 = lineHomogeneous(ordered[2], ordered[3]);
  const l12 = lineHomogeneous(ordered[1], ordered[2]);
  const l30 = lineHomogeneous(ordered[3], ordered[0]);

  const v1 = cross3(l01, l23);
  const v2 = cross3(l12, l30);

  const v1Norm = Math.hypot(v1.x, v1.y);
  const v2Norm = Math.hypot(v2.x, v2.y);
  const v1Finite = Math.abs(v1.z) > 1e-7 && v1Norm / Math.abs(v1.z) < diagPx * 80;
  const v2Finite = Math.abs(v2.z) > 1e-7 && v2Norm / Math.abs(v2.z) < diagPx * 80;

  const vpWellConditioned = maxLong > 120 && minConvergence > 0.04 && v1Finite && v2Finite;
  const vpStrongConvergence = vpWellConditioned && minConvergence > 0.08;

  let vpFSquared: number | null = null;
  let vpOrthogonalityValid = true;
  let vpFocalPlausible = true;

  if (v1Finite && v2Finite) {
    const v1x = v1.x / v1.z;
    const v1y = v1.y / v1.z;
    const v2x = v2.x / v2.z;
    const v2y = v2.y / v2.z;
    vpFSquared = -((v1x - cx) * (v2x - cx) + (v1y - cy) * (v2y - cy));

    if (vpWellConditioned) {
      vpOrthogonalityValid = vpFSquared > 0;
      if (vpStrongConvergence) {
        if (vpFSquared <= 0) {
          vpFocalPlausible = false;
        } else {
          const implied35mm = (Math.sqrt(vpFSquared) * FULL_FRAME_DIAGONAL_MM) / diagPx;
          vpFocalPlausible = implied35mm >= 10 && implied35mm <= 140;
        }
      }
    }
  }

  // 2) EXIF-seeded K^-1 * H decomposition
  const h = computeHomography(UNIT_SQUARE, ordered);
  const invF = 1 / Math.max(1, focalLengthPx);

  // Column 1 (long edge) and Column 2 (short edge) of M = K^-1 * H
  const m1x = (h[0] - cx * h[6]) * invF;
  const m1y = (h[3] - cy * h[6]) * invF;
  const m1z = h[6];

  const m2x = (h[1] - cx * h[7]) * invF;
  const m2y = (h[4] - cy * h[7]) * invF;
  const m2z = h[7];

  const norm1 = Math.hypot(m1x, m1y, m1z);
  const norm2 = Math.hypot(m2x, m2y, m2z);

  let rectifiedAspectRatio = maxLong / maxShort;
  let axisCosError = 0;
  let tiltDeg = 0;

  if (norm1 > 1e-12 && norm2 > 1e-12) {
    const rawAr = norm1 / norm2;
    rectifiedAspectRatio = rawAr >= 1 ? rawAr : 1 / rawAr;

    const u1: Vec3 = { x: m1x / norm1, y: m1y / norm1, z: m1z / norm1 };
    const u2: Vec3 = { x: m2x / norm2, y: m2y / norm2, z: m2z / norm2 };

    axisCosError = Math.abs(u1.x * u2.x + u1.y * u2.y + u1.z * u2.z);

    const normal = cross3(u1, u2);
    const nLen = Math.hypot(normal.x, normal.y, normal.z);
    if (nLen > 1e-12) {
      const nz = Math.min(1, Math.abs(normal.z) / nLen);
      tiltDeg = (Math.acos(nz) * 180) / Math.PI;
    }
  }

  const aspectRatioRelError =
    Math.abs(rectifiedAspectRatio - ID1_ASPECT_RATIO) / ID1_ASPECT_RATIO;

  return {
    rectifiedAspectRatio,
    aspectRatioRelError,
    axisCosError,
    tiltDeg,
    vpWellConditioned,
    vpStrongConvergence,
    vpFSquared,
    vpOrthogonalityValid,
    vpFocalPlausible,
    focalLengthPx,
  };
}

/**
 * Computes a composite ranking score combining ML confidence, sub-pixel edge
 * snapping quality, mask fill ratio, EXIF-seeded K^-1*H aspect-ratio match to
 * ISO ID-1 (1.5858), and vanishing-point orthogonality (f^2 > 0).
 */
export function scoreCardCandidate(
  mlScore: number,
  fillRatio: number,
  refined: RefinementResult,
  projective: ProjectiveAnalysis,
): number {
  if (!isConvexQuad(refined.quad) || fillRatio < 0.5) return 0;

  const mlTerm = Math.max(0, Math.min(1, mlScore));
  const snapTerm = refined.snappedEdges / 4;
  const residualTerm =
    refined.snappedEdges > 0 ? 1 / (1 + Math.max(0, refined.meanResidualPx)) : 0.25;

  const fillOverPenalty = fillRatio > 1.15 ? Math.max(0.5, 1 - (fillRatio - 1.15)) : 1;
  const fillTerm = Math.min(1, fillRatio / 0.92) * fillOverPenalty;

  const aspectTerm = Math.exp(-0.5 * (projective.aspectRatioRelError / 0.12) ** 2);

  let vpMultiplier = 1;
  if (projective.vpWellConditioned && !projective.vpOrthogonalityValid) {
    vpMultiplier = 0.25;
  } else if (projective.vpStrongConvergence && !projective.vpFocalPlausible) {
    vpMultiplier = 0.6;
  }

  const orthoMultiplier =
    projective.axisCosError > 0.16
      ? Math.exp(-0.5 * ((projective.axisCosError - 0.16) / 0.18) ** 2)
      : 1;

  const base =
    0.35 * mlTerm +
    0.28 * aspectTerm +
    0.17 * snapTerm +
    0.1 * residualTerm +
    0.1 * fillTerm;

  return base * vpMultiplier * orthoMultiplier;
}

export interface CandidateEvaluationInput<T = unknown> {
  payload: T;
  mlScore: number;
  roughQuad: Quad;
  fillRatio: number;
  refined: RefinementResult;
}

/**
 * Evaluates and selects the highest-ranked card candidate among up to top-K
 * detector hypotheses using projective invariants and refinement quality.
 */
export function selectBestCardCandidate<T>(
  candidates: readonly CandidateEvaluationInput<T>[],
  imageWidth: number,
  imageHeight: number,
  exif?: PhotoExif | null,
): RankedCardCandidate<T> | null {
  let best: RankedCardCandidate<T> | null = null;

  for (const cand of candidates) {
    if (cand.fillRatio < 0.5 || !isConvexQuad(cand.refined.quad)) continue;

    const projective = analyzeProjectiveGeometry(
      cand.refined.quad,
      imageWidth,
      imageHeight,
      exif,
    );
    const compositeScore = scoreCardCandidate(
      cand.mlScore,
      cand.fillRatio,
      cand.refined,
      projective,
    );

    if (!best || compositeScore > best.compositeScore) {
      best = {
        payload: cand.payload,
        quad: cand.refined.quad,
        roughQuad: cand.roughQuad,
        mlScore: cand.mlScore,
        fillRatio: cand.fillRatio,
        refined: cand.refined,
        projective,
        compositeScore,
      };
    }
  }

  return best;
}
