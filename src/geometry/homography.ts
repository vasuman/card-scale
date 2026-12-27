import type { CardCalibration, HomographyMatrix, Point, Quad } from './types';

export const ID1_WIDTH_MM = 85.6;
export const ID1_HEIGHT_MM = 53.98;
export const ID1_CORNER_RADIUS_MM = 3.18;
export const ID1_ASPECT_RATIO = ID1_WIDTH_MM / ID1_HEIGHT_MM;

const ID1_CORNERS_MM: readonly Point[] = [
  { x: 0, y: 0 },
  { x: ID1_WIDTH_MM, y: 0 },
  { x: ID1_WIDTH_MM, y: ID1_HEIGHT_MM },
  { x: 0, y: ID1_HEIGHT_MM },
];

export function distance(a: Point, b: Point): number {
  return Math.hypot(b.x - a.x, b.y - a.y);
}

export function signedQuadArea(quad: readonly Point[]): number {
  let sum = 0;
  for (let i = 0; i < 4; i++) {
    const p = quad[i];
    const q = quad[(i + 1) & 3];
    sum += p.x * q.y - q.x * p.y;
  }
  return 0.5 * sum;
}

export function quadArea(quad: readonly Point[]): number {
  return Math.abs(signedQuadArea(quad));
}

export function isConvexQuad(quad: readonly Point[]): boolean {
  if (quad.length !== 4) return false;
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const a = quad[i];
    const b = quad[(i + 1) & 3];
    const c = quad[(i + 2) & 3];
    const cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
    if (Math.abs(cross) < 1e-6) return false;
    const s = cross > 0 ? 1 : -1;
    if (sign === 0) sign = s;
    else if (sign !== s) return false;
  }
  return true;
}

/**
 * Orders four quad corners clockwise (Y-down screen coords) with edges (0-1) and
 * (2-3) corresponding to the long ID-1 sides (85.60 mm) and corner 0 chosen
 * deterministically as the top-left-most endpoint of the long-side pair.
 */
export function orderCornersLongEdgeFirst(corners: readonly Point[]): Quad {
  const cx = (corners[0].x + corners[1].x + corners[2].x + corners[3].x) * 0.25;
  const cy = (corners[0].y + corners[1].y + corners[2].y + corners[3].y) * 0.25;

  const sorted = [...corners].sort(
    (a, b) => Math.atan2(a.y - cy, a.x - cx) - Math.atan2(b.y - cy, b.x - cx),
  );

  // Ensure clockwise winding in Y-down screen coordinates (signed area > 0).
  const ordered =
    signedQuadArea(sorted) < 0 ? [sorted[0], sorted[3], sorted[2], sorted[1]] : sorted;

  const pair02 = 0.5 * (distance(ordered[0], ordered[1]) + distance(ordered[2], ordered[3]));
  const pair13 = 0.5 * (distance(ordered[1], ordered[2]) + distance(ordered[3], ordered[0]));

  let q: Quad =
    pair13 > pair02
      ? [ordered[1], ordered[2], ordered[3], ordered[0]]
      : [ordered[0], ordered[1], ordered[2], ordered[3]];

  // Resolve 180-degree rotational symmetry so c0 is the top-left-most corner.
  const score0 = q[0].y + q[0].x;
  const score2 = q[2].y + q[2].x;
  if (score2 < score0) {
    q = [q[2], q[3], q[0], q[1]];
  }

  return q;
}

function normalizePoints(points: readonly Point[]): {
  normalized: Point[];
  scale: number;
  mx: number;
  my: number;
} {
  const n = points.length;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    mx += points[i].x;
    my += points[i].y;
  }
  mx /= n;
  my /= n;

  let meanDist = 0;
  for (let i = 0; i < n; i++) {
    meanDist += Math.hypot(points[i].x - mx, points[i].y - my);
  }
  meanDist /= n;

  const scale = meanDist > 1e-12 ? Math.SQRT2 / meanDist : 1;
  const normalized = points.map((p) => ({
    x: (p.x - mx) * scale,
    y: (p.y - my) * scale,
  }));

  return { normalized, scale, mx, my };
}

/**
 * Computes the unit eigenvector corresponding to the smallest eigenvalue of a
 * real symmetric n x n matrix via cyclic Jacobi rotations.
 */
function smallestEigenvectorSymmetric(matrix: Float64Array, n: number): Float64Array {
  const a = new Float64Array(matrix);
  const v = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    v[i * n + i] = 1;
  }

  for (let sweep = 0; sweep < 100; sweep++) {
    let maxOffDiag = 0;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = a[p * n + q];
        const absApq = Math.abs(apq);
        if (absApq > maxOffDiag) maxOffDiag = absApq;
        if (absApq < 1e-15) continue;

        const app = a[p * n + p];
        const aqq = a[q * n + q];
        const tau = (aqq - app) / (2 * apq);
        const t =
          tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        a[p * n + p] = app - t * apq;
        a[q * n + q] = aqq + t * apq;
        a[p * n + q] = 0;
        a[q * n + p] = 0;

        for (let r = 0; r < n; r++) {
          if (r === p || r === q) continue;
          const arp = a[r * n + p];
          const arq = a[r * n + q];
          const nrp = c * arp - s * arq;
          const nrq = s * arp + c * arq;
          a[r * n + p] = nrp;
          a[p * n + r] = nrp;
          a[r * n + q] = nrq;
          a[q * n + r] = nrq;
        }

        for (let r = 0; r < n; r++) {
          const vrp = v[r * n + p];
          const vrq = v[r * n + q];
          v[r * n + p] = c * vrp - s * vrq;
          v[r * n + q] = s * vrp + c * vrq;
        }
      }
    }
    if (maxOffDiag < 1e-14) break;
  }

  let minIdx = 0;
  let minVal = a[0];
  for (let i = 1; i < n; i++) {
    const val = a[i * n + i];
    if (val < minVal) {
      minVal = val;
      minIdx = i;
    }
  }

  const eig = new Float64Array(n);
  for (let r = 0; r < n; r++) {
    eig[r] = v[r * n + minIdx];
  }
  return eig;
}

function multiply3x3(a: readonly number[], b: readonly number[]): number[] {
  const out = new Array<number>(9).fill(0);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      out[r * 3 + c] =
        a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
    }
  }
  return out;
}

/**
 * Computes a 2D planar homography H (dst ~ H * src) using Hartley-normalized
 * Direct Linear Transform (DLT) over >= 4 point correspondences.
 */
export function computeHomography(
  src: readonly Point[],
  dst: readonly Point[],
): HomographyMatrix {
  if (src.length < 4 || src.length !== dst.length) {
    throw new Error('Homography requires at least 4 matched point pairs.');
  }

  const normSrc = normalizePoints(src);
  const normDst = normalizePoints(dst);

  // Accumulate 9x9 normal matrix M = A^T A directly.
  const ata = new Float64Array(81);
  const row1 = new Float64Array(9);
  const row2 = new Float64Array(9);

  for (let i = 0; i < src.length; i++) {
    const x = normSrc.normalized[i].x;
    const y = normSrc.normalized[i].y;
    const u = normDst.normalized[i].x;
    const v = normDst.normalized[i].y;

    row1[0] = -x;
    row1[1] = -y;
    row1[2] = -1;
    row1[3] = 0;
    row1[4] = 0;
    row1[5] = 0;
    row1[6] = u * x;
    row1[7] = u * y;
    row1[8] = u;

    row2[0] = 0;
    row2[1] = 0;
    row2[2] = 0;
    row2[3] = -x;
    row2[4] = -y;
    row2[5] = -1;
    row2[6] = v * x;
    row2[7] = v * y;
    row2[8] = v;

    for (let r = 0; r < 9; r++) {
      for (let c = r; c < 9; c++) {
        const val = row1[r] * row1[c] + row2[r] * row2[c];
        ata[r * 9 + c] += val;
        if (r !== c) ata[c * 9 + r] += val;
      }
    }
  }

  const hNorm = smallestEigenvectorSymmetric(ata, 9);

  const tSrc = [
    normSrc.scale,
    0,
    -normSrc.scale * normSrc.mx,
    0,
    normSrc.scale,
    -normSrc.scale * normSrc.my,
    0,
    0,
    1,
  ];
  const invScaleDst = 1 / normDst.scale;
  const tDstInv = [
    invScaleDst,
    0,
    normDst.mx,
    0,
    invScaleDst,
    normDst.my,
    0,
    0,
    1,
  ];

  const raw = multiply3x3(tDstInv, multiply3x3(Array.from(hNorm), tSrc));
  const denom = Math.abs(raw[8]) > 1e-12 ? raw[8] : Math.hypot(...raw) || 1;

  return [
    raw[0] / denom,
    raw[1] / denom,
    raw[2] / denom,
    raw[3] / denom,
    raw[4] / denom,
    raw[5] / denom,
    raw[6] / denom,
    raw[7] / denom,
    raw[8] / denom,
  ];
}

export function invertHomography(h: HomographyMatrix): HomographyMatrix | null {
  const [a, b, c, d, e, f, g, i, j] = h;
  const c00 = e * j - f * i;
  const c01 = -(d * j - f * g);
  const c02 = d * i - e * g;
  const c10 = -(b * j - c * i);
  const c11 = a * j - c * g;
  const c12 = -(a * i - b * g);
  const c20 = b * f - c * e;
  const c21 = -(a * f - c * d);
  const c22 = a * e - b * d;

  const det = a * c00 + b * c01 + c * c02;
  if (Math.abs(det) < 1e-12) return null;

  const inv = [
    c00 / det,
    c10 / det,
    c20 / det,
    c01 / det,
    c11 / det,
    c21 / det,
    c02 / det,
    c12 / det,
    c22 / det,
  ];
  const denom = Math.abs(inv[8]) > 1e-12 ? inv[8] : 1;
  return [
    inv[0] / denom,
    inv[1] / denom,
    inv[2] / denom,
    inv[3] / denom,
    inv[4] / denom,
    inv[5] / denom,
    inv[6] / denom,
    inv[7] / denom,
    inv[8] / denom,
  ];
}

export function projectPoint(h: HomographyMatrix, p: Point): Point | null {
  const w = h[6] * p.x + h[7] * p.y + h[8];
  if (Math.abs(w) < 1e-9) return null;
  return {
    x: (h[0] * p.x + h[1] * p.y + h[2]) / w,
    y: (h[3] * p.x + h[4] * p.y + h[5]) / w,
  };
}

export function createCardCalibration(quad: Quad): CardCalibration | null {
  if (!isConvexQuad(quad) || quadArea(quad) < 100) return null;
  const ordered = orderCornersLongEdgeFirst(quad);
  const pxToMm = computeHomography(ordered, ID1_CORNERS_MM);
  const mmToPx = invertHomography(pxToMm);
  if (!mmToPx) return null;

  const cx = (ordered[0].x + ordered[1].x + ordered[2].x + ordered[3].x) * 0.25;
  const cy = (ordered[0].y + ordered[1].y + ordered[2].y + ordered[3].y) * 0.25;
  const centroidW = pxToMm[6] * cx + pxToMm[7] * cy + pxToMm[8];
  if (Math.abs(centroidW) < 1e-9) return null;

  return {
    quad: ordered,
    pxToMm,
    mmToPx,
    centroidW,
  };
}

export function measureSegmentMm(
  calibration: CardCalibration,
  a: Point,
  b: Point,
): number | null {
  const { pxToMm, centroidW } = calibration;
  const wa = pxToMm[6] * a.x + pxToMm[7] * a.y + pxToMm[8];
  const wb = pxToMm[6] * b.x + pxToMm[7] * b.y + pxToMm[8];
  if (wa * centroidW <= 1e-6 || wb * centroidW <= 1e-6) return null;

  const pa = projectPoint(pxToMm, a);
  const pb = projectPoint(pxToMm, b);
  if (!pa || !pb) return null;

  const d = distance(pa, pb);
  return Number.isFinite(d) ? d : null;
}

export function createDefaultCenteredQuad(width: number, height: number): Quad {
  const longSide = Math.min(width * 0.42, height * 0.42 * ID1_ASPECT_RATIO);
  const shortSide = longSide / ID1_ASPECT_RATIO;
  const cx = width * 0.5;
  const cy = height * 0.5;
  return [
    { x: cx - longSide * 0.5, y: cy - shortSide * 0.5 },
    { x: cx + longSide * 0.5, y: cy - shortSide * 0.5 },
    { x: cx + longSide * 0.5, y: cy + shortSide * 0.5 },
    { x: cx - longSide * 0.5, y: cy + shortSide * 0.5 },
  ];
}
