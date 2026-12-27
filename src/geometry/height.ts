import type { CapturedGravity, GravitySource } from '../types';
import { estimateFocalLengthPx, type PhotoExif } from '../utils/exif';
import type { EdgeSnapIndex, SnapKind } from './edgeSnap';
import { ID1_HEIGHT_MM, ID1_WIDTH_MM } from './homography';
import type { CardCalibration, Point, Quad } from './types';

export const GRAVITY_CONSISTENCY_MAX_DEG = 8;
export const NEAR_TOP_DOWN_ELEVATION_DEG = 65;

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface CameraPose {
  /** Card long-axis (+X_w) unit vector in camera coordinates */
  r1: Vec3;
  /** Card short-axis (+Y_w) unit vector in camera coordinates */
  r2: Vec3;
  /** Card plane downward normal (+Z_w = r1 x r2, pointing into the table away from camera) */
  r3: Vec3;
  /** Camera-frame 3D position (mm) of card world origin (corner 0) */
  t: Vec3;
  /** RMS corner reprojection error in pixels */
  rmsErrorPx: number;
}

export interface HeightDiagnostics {
  hasGravitySensor: boolean;
  usedGravityLock: boolean;
  slantedSurface: boolean;
  missingExifFocal: boolean;
  nearTopDown: boolean;
  cameraElevationDeg: number;
  gravityDisagreementDeg: number | null;
  gravitySource: GravitySource | null;
}

export interface HeightCalibration extends HeightDiagnostics {
  imageWidth: number;
  imageHeight: number;
  focalLengthPx: number;
  cx: number;
  cy: number;
  pose: CameraPose;
  /** Unit upward normal pointing out of the card plane toward the sky (-pose.r3) */
  upVector: Vec3;
  /** Homogeneous vertical vanishing point K * upVector */
  vanishingPointUp: Vec3;
}

export interface VerticalRayProjection {
  point: Point;
  /** Unit 2D image direction from base toward increasing vertical height */
  dir: Point;
  distanceAlongRayPx: number;
  maxRayLengthPx: number;
}

export interface VerticalRaySnapResult {
  point: Point;
  rayDir: Point;
  snapped: boolean;
  kind: SnapKind;
  distancePx: number;
  tangent?: Point;
}

const CARD_CORNERS_MM: readonly Point[] = [
  { x: 0, y: 0 },
  { x: ID1_WIDTH_MM, y: 0 },
  { x: ID1_WIDTH_MM, y: ID1_HEIGHT_MM },
  { x: 0, y: ID1_HEIGHT_MM },
];

const CARD_CENTERED_MM: readonly Point[] = CARD_CORNERS_MM.map((p) => ({
  x: p.x - ID1_WIDTH_MM * 0.5,
  y: p.y - ID1_HEIGHT_MM * 0.5,
}));

function dot3(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

function cross3(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

function norm3(v: Vec3): number {
  return Math.hypot(v.x, v.y, v.z);
}

function normalize3(v: Vec3): Vec3 | null {
  const len = norm3(v);
  if (!Number.isFinite(len) || len < 1e-12) return null;
  return { x: v.x / len, y: v.y / len, z: v.z / len };
}

function scale3(v: Vec3, s: number): Vec3 {
  return { x: v.x * s, y: v.y * s, z: v.z * s };
}

function add3(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z };
}

function sub3(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function normalizeScreenAngle(angleDeg: number): 0 | 90 | 180 | 270 {
  if (!Number.isFinite(angleDeg)) return 0;
  const wrapped = ((Math.round(angleDeg / 90) * 90) % 360 + 360) % 360;
  if (wrapped === 90 || wrapped === 180 || wrapped === 270) return wrapped;
  return 0;
}

/**
 * Maps an upward unit vector in W3C device sensor coordinates
 * (+x right, +y top of portrait screen, +z out of screen toward user — as reported by
 * GravitySensor or derived from DeviceOrientationEvent) into a unit downward gravity
 * vector in rear-camera image coordinates (+X right, +Y down, +Z forward), accounting
 * for screen orientation angle (0, 90, 180, 270 deg).
 */
export function deviceUpToCameraGravity(
  sx: number,
  sy: number,
  sz: number,
  screenAngleDeg: number,
  source: Exclude<GravitySource, 'exif-makernote'>,
): CapturedGravity | null {
  const len = Math.hypot(sx, sy, sz);
  if (!Number.isFinite(len) || len < 1e-6) return null;
  const ux = sx / len;
  const uy = sy / len;
  const uz = sz / len;

  // Portrait rear-camera downward gravity: g_down_0 = (-ux, +uy, +uz)
  const gx0 = -ux;
  const gy0 = uy;
  const gz0 = uz;

  const angle = normalizeScreenAngle(screenAngleDeg);
  let gx: number;
  let gy: number;
  if (angle === 90) {
    gx = gy0;
    gy = -gx0;
  } else if (angle === 180) {
    gx = -gx0;
    gy = -gy0;
  } else if (angle === 270) {
    gx = -gy0;
    gy = gx0;
  } else {
    gx = gx0;
    gy = gy0;
  }

  return { gx, gy, gz: gz0, source };
}

/**
 * Converts W3C DeviceOrientationEvent (beta, gamma) in degrees into a unit downward
 * gravity vector in rear-camera image coordinates, accounting for screen orientation.
 */
export function deviceOrientationToCameraGravity(
  betaDeg: number,
  gammaDeg: number,
  screenAngleDeg = 0,
): CapturedGravity | null {
  if (!Number.isFinite(betaDeg) || !Number.isFinite(gammaDeg)) return null;
  const beta = (betaDeg * Math.PI) / 180;
  const gamma = (gammaDeg * Math.PI) / 180;
  const cosB = Math.cos(beta);
  const sinB = Math.sin(beta);
  const cosG = Math.cos(gamma);
  const sinG = Math.sin(gamma);

  // Earth UP (0, 0, 1) expressed in W3C device coordinates: 3rd row of Rz(alpha)*Rx(beta)*Ry(gamma)
  const ux = -cosB * sinG;
  const uy = sinB;
  const uz = cosB * cosG;

  return deviceUpToCameraGravity(ux, uy, uz, screenAngleDeg, 'device-orientation');
}

function solveLinearSystem(a: Float64Array, b: Float64Array, n: number): Float64Array | null {
  const m = new Float64Array(a);
  const rhs = new Float64Array(b);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(m[col * n + col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(m[r * n + col]);
      if (v > maxVal) {
        maxVal = v;
        pivotRow = r;
      }
    }
    if (!Number.isFinite(maxVal) || maxVal < 1e-12) return null;

    if (pivotRow !== col) {
      for (let c = col; c < n; c++) {
        const tmp = m[col * n + c];
        m[col * n + c] = m[pivotRow * n + c];
        m[pivotRow * n + c] = tmp;
      }
      const tmpRhs = rhs[col];
      rhs[col] = rhs[pivotRow];
      rhs[pivotRow] = tmpRhs;
    }

    const pivot = m[col * n + col];
    for (let r = col + 1; r < n; r++) {
      const factor = m[r * n + col] / pivot;
      if (factor === 0) continue;
      for (let c = col + 1; c < n; c++) {
        m[r * n + c] -= factor * m[col * n + c];
      }
      rhs[r] -= factor * rhs[col];
    }
  }

  const x = new Float64Array(n);
  for (let r = n - 1; r >= 0; r--) {
    let sum = rhs[r];
    for (let c = r + 1; c < n; c++) {
      sum -= m[r * n + c] * x[c];
    }
    const diag = m[r * n + r];
    if (!Number.isFinite(diag) || Math.abs(diag) < 1e-12) return null;
    x[r] = sum / diag;
  }

  return x;
}

function computeRmsReprojectionError(
  quad: Quad,
  r1: Vec3,
  r2: Vec3,
  t: Vec3,
  f: number,
  cx: number,
  cy: number,
): number {
  let sumSq = 0;
  for (let i = 0; i < 4; i++) {
    const wx = CARD_CORNERS_MM[i].x;
    const wy = CARD_CORNERS_MM[i].y;
    const X = wx * r1.x + wy * r2.x + t.x;
    const Y = wx * r1.y + wy * r2.y + t.y;
    const Z = wx * r1.z + wy * r2.z + t.z;
    if (Z <= 1e-3) return Infinity;
    const u = cx + (f * X) / Z;
    const v = cy + (f * Y) / Z;
    const du = u - quad[i].x;
    const dv = v - quad[i].y;
    sumSq += du * du + dv * dv;
  }
  return Math.sqrt(sumSq / 4);
}

/**
 * Solves exact linear least-squares translation tCenter for a fixed rotation (r1, r2)
 * given the 4 centered card corners and observed image corners.
 */
function solveTranslationLinear(
  quad: Quad,
  r1: Vec3,
  r2: Vec3,
  f: number,
  cx: number,
  cy: number,
): Vec3 | null {
  const ata = new Float64Array(9);
  const atb = new Float64Array(3);

  for (let i = 0; i < 4; i++) {
    const wx = CARD_CENTERED_MM[i].x;
    const wy = CARD_CENTERED_MM[i].y;
    const rx = wx * r1.x + wy * r2.x;
    const ry = wx * r1.y + wy * r2.y;
    const rz = wx * r1.z + wy * r2.z;

    const u = (quad[i].x - cx) / f;
    const v = (quad[i].y - cy) / f;

    // Row 1: tx - u * tz = u * rz - rx
    const a10 = 1;
    const a11 = 0;
    const a12 = -u;
    const b1 = u * rz - rx;

    // Row 2: ty - v * tz = v * rz - ry
    const a20 = 0;
    const a21 = 1;
    const a22 = -v;
    const b2 = v * rz - ry;

    const rows = [
      [a10, a11, a12, b1],
      [a20, a21, a22, b2],
    ];
    for (const row of rows) {
      for (let r = 0; r < 3; r++) {
        atb[r] += row[r] * row[3];
        for (let c = 0; c < 3; c++) {
          ata[r * 3 + c] += row[r] * row[c];
        }
      }
    }
  }

  const sol = solveLinearSystem(ata, atb, 3);
  if (!sol || !Number.isFinite(sol[2]) || sol[2] <= 1) return null;
  return { x: sol[0], y: sol[1], z: sol[2] };
}

/**
 * Decomposes K^-1 * H_mmToPx into an orthonormal 3D camera pose [R | t] with
 * r3 pointing downward into the card plane (t . r3 > 0).
 */
export function decomposeCardPose(
  calibration: CardCalibration,
  imageWidth: number,
  imageHeight: number,
  exif?: PhotoExif | null,
): CameraPose | null {
  const f = estimateFocalLengthPx(imageWidth, imageHeight, exif);
  const cx = imageWidth * 0.5;
  const cy = imageHeight * 0.5;
  const invF = 1 / Math.max(1, f);
  const h = calibration.mmToPx;

  const m1: Vec3 = {
    x: (h[0] - cx * h[6]) * invF,
    y: (h[3] - cy * h[6]) * invF,
    z: h[6],
  };
  const m2: Vec3 = {
    x: (h[1] - cx * h[7]) * invF,
    y: (h[4] - cy * h[7]) * invF,
    z: h[7],
  };
  const m3: Vec3 = {
    x: (h[2] - cx * h[8]) * invF,
    y: (h[5] - cy * h[8]) * invF,
    z: h[8],
  };

  const n1 = norm3(m1);
  const n2 = norm3(m2);
  if (n1 < 1e-12 || n2 < 1e-12) return null;

  let scale = Math.sqrt(n1 * n2);
  const zCenter =
    (m1.z * (ID1_WIDTH_MM * 0.5) + m2.z * (ID1_HEIGHT_MM * 0.5) + m3.z) / scale;
  if (zCenter < 0) scale = -scale;

  const r1Raw = scale3(m1, 1 / scale);
  const r2Raw = scale3(m2, 1 / scale);
  const tRaw = scale3(m3, 1 / scale);

  let r3 = normalize3(cross3(r1Raw, r2Raw));
  if (!r3) return null;
  if (dot3(tRaw, r3) < 0) {
    r3 = scale3(r3, -1);
  }

  // Symmetric Procrustes orthonormalization of r1, r2 inside the plane orthogonal to r3
  const u1 = normalize3(sub3(r1Raw, scale3(r3, dot3(r1Raw, r3))));
  const u2 = normalize3(sub3(r2Raw, scale3(r3, dot3(r2Raw, r3))));
  if (!u1 || !u2) return null;

  let r1: Vec3;
  let r2: Vec3;
  const b1 = normalize3(add3(u1, u2));
  const b2 = normalize3(sub3(u2, u1));
  if (b1 && b2) {
    const r1Cand = normalize3(sub3(b1, b2));
    r1 = r1Cand ?? u1;
    r2 = cross3(r3, r1);
    if (dot3(r2, u2) < 0) {
      r1 = scale3(r1, -1);
      r2 = cross3(r3, r1);
    }
  } else {
    r1 = u1;
    r2 = cross3(r3, r1);
  }

  const tCenterLinear = solveTranslationLinear(calibration.quad, r1, r2, f, cx, cy);
  const t = tCenterLinear
    ? sub3(
        sub3(tCenterLinear, scale3(r1, ID1_WIDTH_MM * 0.5)),
        scale3(r2, ID1_HEIGHT_MM * 0.5),
      )
    : tRaw;

  const rmsErrorPx = computeRmsReprojectionError(calibration.quad, r1, r2, t, f, cx, cy);
  if (!Number.isFinite(rmsErrorPx)) return null;

  return { r1, r2, r3, t, rmsErrorPx };
}

/**
 * Solves 4-DoF Gravity-Locked Card PnP ([yaw, tx, ty, tz] with plane normal r3
 * locked to unit downward gravity) via Levenberg-Marquardt over the 4 ID-1 card corners.
 */
export function solveGravityLockedCardPnP(
  quad: Quad,
  imageWidth: number,
  imageHeight: number,
  focalLengthPx: number,
  gravityDown: Vec3,
  initialPose?: CameraPose | null,
): CameraPose | null {
  const r3 = normalize3(gravityDown);
  if (!r3) return null;

  const cx = imageWidth * 0.5;
  const cy = imageHeight * 0.5;
  const f = Math.max(1, focalLengthPx);

  // Build right-handed orthonormal tangent basis (e1, e2) with e1 x e2 = r3
  const helper: Vec3 = Math.abs(r3.x) < 0.9 ? { x: 1, y: 0, z: 0 } : { x: 0, y: 1, z: 0 };
  const e1 = normalize3(sub3(helper, scale3(r3, dot3(helper, r3))));
  if (!e1) return null;
  const e2 = cross3(r3, e1);

  // Initialize yaw from initialPose or from quad long-edge direction
  let yaw = 0;
  if (initialPose) {
    yaw = Math.atan2(dot3(initialPose.r1, e2), dot3(initialPose.r1, e1));
  } else {
    const dx = quad[1].x - quad[0].x;
    const dy = quad[1].y - quad[0].y;
    const approx: Vec3 = { x: dx, y: dy, z: 0 };
    yaw = Math.atan2(dot3(approx, e2), dot3(approx, e1));
  }

  const basisAt = (theta: number) => {
    const c = Math.cos(theta);
    const s = Math.sin(theta);
    const r1: Vec3 = {
      x: c * e1.x + s * e2.x,
      y: c * e1.y + s * e2.y,
      z: c * e1.z + s * e2.z,
    };
    const r2: Vec3 = {
      x: -s * e1.x + c * e2.x,
      y: -s * e1.y + c * e2.y,
      z: -s * e1.z + c * e2.z,
    };
    return { r1, r2 };
  };

  const initBasis = basisAt(yaw);
  let tCenter = solveTranslationLinear(quad, initBasis.r1, initBasis.r2, f, cx, cy);
  if (!tCenter && initialPose) {
    tCenter = add3(
      add3(initialPose.t, scale3(initialPose.r1, ID1_WIDTH_MM * 0.5)),
      scale3(initialPose.r2, ID1_HEIGHT_MM * 0.5),
    );
  }
  if (!tCenter || tCenter.z <= 1) return null;

  const evalCost = (theta: number, tc: Vec3): number => {
    const { r1, r2 } = basisAt(theta);
    let cost = 0;
    for (let i = 0; i < 4; i++) {
      const wx = CARD_CENTERED_MM[i].x;
      const wy = CARD_CENTERED_MM[i].y;
      const X = wx * r1.x + wy * r2.x + tc.x;
      const Y = wx * r1.y + wy * r2.y + tc.y;
      const Z = wx * r1.z + wy * r2.z + tc.z;
      if (Z <= 1e-3) return Infinity;
      const du = cx + (f * X) / Z - quad[i].x;
      const dv = cy + (f * Y) / Z - quad[i].y;
      cost += du * du + dv * dv;
    }
    return cost;
  };

  let curCost = evalCost(yaw, tCenter);
  if (!Number.isFinite(curCost)) return null;

  let lambda = 1e-3;
  const jtj = new Float64Array(16);
  const jtr = new Float64Array(4);
  const damped = new Float64Array(16);
  const negGrad = new Float64Array(4);
  const ju = new Float64Array(4);
  const jv = new Float64Array(4);

  for (let iter = 0; iter < 20; iter++) {
    const { r1, r2 } = basisAt(yaw);
    jtj.fill(0);
    jtr.fill(0);

    for (let i = 0; i < 4; i++) {
      const wx = CARD_CENTERED_MM[i].x;
      const wy = CARD_CENTERED_MM[i].y;
      const X = wx * r1.x + wy * r2.x + tCenter.x;
      const Y = wx * r1.y + wy * r2.y + tCenter.y;
      const Z = wx * r1.z + wy * r2.z + tCenter.z;
      const invZ = 1 / Z;
      const fInvZ = f * invZ;
      const ux = X * invZ;
      const vy = Y * invZ;

      const ru = cx + f * ux - quad[i].x;
      const rv = cy + f * vy - quad[i].y;

      // dP/dyaw = wx * r2 - wy * r1
      const dPx = wx * r2.x - wy * r1.x;
      const dPy = wx * r2.y - wy * r1.y;
      const dPz = wx * r2.z - wy * r1.z;

      ju[0] = fInvZ * (dPx - ux * dPz);
      ju[1] = fInvZ;
      ju[2] = 0;
      ju[3] = -fInvZ * ux;

      jv[0] = fInvZ * (dPy - vy * dPz);
      jv[1] = 0;
      jv[2] = fInvZ;
      jv[3] = -fInvZ * vy;

      for (let r = 0; r < 4; r++) {
        jtr[r] += ju[r] * ru + jv[r] * rv;
        for (let c = r; c < 4; c++) {
          const val = ju[r] * ju[c] + jv[r] * jv[c];
          jtj[r * 4 + c] += val;
          if (r !== c) jtj[c * 4 + r] += val;
        }
      }
    }

    let accepted = false;
    for (let attempt = 0; attempt < 6; attempt++) {
      damped.set(jtj);
      for (let d = 0; d < 4; d++) {
        const diag = damped[d * 4 + d];
        damped[d * 4 + d] = diag + lambda * Math.max(diag, 1e-6) + 1e-9;
        negGrad[d] = -jtr[d];
      }

      const step = solveLinearSystem(damped, negGrad, 4);
      if (!step) {
        lambda = Math.min(1e7, lambda * 10);
        continue;
      }

      const nextYaw = yaw + step[0];
      const nextTc: Vec3 = {
        x: tCenter.x + step[1],
        y: tCenter.y + step[2],
        z: tCenter.z + step[3],
      };
      const nextCost = evalCost(nextYaw, nextTc);

      if (nextCost < curCost) {
        const improvement = curCost - nextCost;
        yaw = nextYaw;
        tCenter = nextTc;
        curCost = nextCost;
        lambda = Math.max(1e-7, lambda * 0.3);
        accepted = true;
        if (
          improvement <= 1e-12 * Math.max(1, curCost) ||
          Math.hypot(step[0], step[1], step[2], step[3]) < 1e-9
        ) {
          iter = 20;
        }
        break;
      }

      lambda = Math.min(1e7, lambda * 5);
    }

    if (!accepted) break;
  }

  const finalBasis = basisAt(yaw);
  const tOrigin = sub3(
    sub3(tCenter, scale3(finalBasis.r1, ID1_WIDTH_MM * 0.5)),
    scale3(finalBasis.r2, ID1_HEIGHT_MM * 0.5),
  );

  // Ensure card plane stays below camera along r3 (t . r3 > 0)
  if (dot3(tOrigin, r3) <= 0) return null;

  return {
    r1: finalBasis.r1,
    r2: finalBasis.r2,
    r3,
    t: tOrigin,
    rmsErrorPx: Math.sqrt(curCost / 4),
  };
}

function hasValidExifFocal(exif?: PhotoExif | null): boolean {
  const f35 = exif?.focalLengthIn35mmFilm;
  return f35 !== undefined && Number.isFinite(f35) && f35 >= 8 && f35 <= 400;
}

/**
 * Creates a full 3D vertical height calibration from a calibrated ID-1 card quad,
 * camera intrinsics (EXIF FocalLengthIn35mmFilm or 26mm fallback), and optional
 * phone gravity vector (from live camera sensors or Apple MakerNote).
 */
export function createHeightCalibration(
  calibration: CardCalibration,
  imageWidth: number,
  imageHeight: number,
  exif?: PhotoExif | null,
  capturedGravity?: CapturedGravity | null,
): HeightCalibration | null {
  const cardPose = decomposeCardPose(calibration, imageWidth, imageHeight, exif);
  if (!cardPose) return null;

  const focalLengthPx = estimateFocalLengthPx(imageWidth, imageHeight, exif);
  const cx = imageWidth * 0.5;
  const cy = imageHeight * 0.5;
  const missingExifFocal = !hasValidExifFocal(exif);

  const effectiveGravity = capturedGravity ?? exif?.gravity ?? null;
  const gDown = effectiveGravity
    ? normalize3({
        x: effectiveGravity.gx,
        y: effectiveGravity.gy,
        z: effectiveGravity.gz,
      })
    : null;

  let pose = cardPose;
  let hasGravitySensor = false;
  let usedGravityLock = false;
  let slantedSurface = false;
  let gravityDisagreementDeg: number | null = null;
  let gravitySource: GravitySource | null = null;

  if (gDown && effectiveGravity) {
    hasGravitySensor = true;
    gravitySource = effectiveGravity.source;
    const cosAngle = clamp(dot3(gDown, cardPose.r3), -1, 1);
    gravityDisagreementDeg = (Math.acos(cosAngle) * 180) / Math.PI;

    if (gravityDisagreementDeg <= GRAVITY_CONSISTENCY_MAX_DEG) {
      const lockedPose = solveGravityLockedCardPnP(
        calibration.quad,
        imageWidth,
        imageHeight,
        focalLengthPx,
        gDown,
        cardPose,
      );
      if (lockedPose) {
        pose = lockedPose;
        usedGravityLock = true;
      }
    } else {
      slantedSurface = true;
    }
  }

  const upVector: Vec3 = {
    x: -pose.r3.x,
    y: -pose.r3.y,
    z: -pose.r3.z,
  };

  const vanishingPointUp: Vec3 = {
    x: focalLengthPx * upVector.x + cx * upVector.z,
    y: focalLengthPx * upVector.y + cy * upVector.z,
    z: upVector.z,
  };

  const cameraElevationDeg = (Math.asin(clamp(pose.r3.z, -1, 1)) * 180) / Math.PI;
  const nearTopDown = cameraElevationDeg > NEAR_TOP_DOWN_ELEVATION_DEG;

  return {
    imageWidth,
    imageHeight,
    focalLengthPx,
    cx,
    cy,
    pose,
    upVector,
    vanishingPointUp,
    hasGravitySensor,
    usedGravityLock,
    slantedSurface,
    missingExifFocal,
    nearTopDown,
    cameraElevationDeg,
    gravityDisagreementDeg,
    gravitySource,
  };
}

/**
 * Back-projects an image pixel lying on the Z = 0 card plane into camera 3D coordinates (mm).
 */
export function backprojectPointToCardPlane(
  heightCal: HeightCalibration,
  pixel: Point,
): Vec3 | null {
  const { focalLengthPx: f, cx, cy, pose } = heightCal;
  const d: Vec3 = {
    x: (pixel.x - cx) / f,
    y: (pixel.y - cy) / f,
    z: 1,
  };
  const denom = dot3(pose.r3, d);
  const numer = dot3(pose.r3, pose.t);
  if (denom <= 1e-5 || numer <= 1e-5) return null;

  const lambda = numer / denom;
  if (!Number.isFinite(lambda) || lambda <= 1 || lambda > 50000) return null;

  return scale3(d, lambda);
}

/**
 * Computes exact closed-form single-view vertical height (mm) of a vertical segment
 * rising from `basePx` (resting on the Z = 0 card plane) to `topPx`:
 *   h = -((B_c x d_t) . (up_c x d_t)) / ||up_c x d_t||^2
 */
export function estimateVerticalHeightMm(
  heightCal: HeightCalibration,
  basePx: Point,
  topPx: Point,
): number | null {
  const baseCam = backprojectPointToCardPlane(heightCal, basePx);
  if (!baseCam) return null;

  const { focalLengthPx: f, cx, cy, upVector } = heightCal;
  const dTop: Vec3 = {
    x: (topPx.x - cx) / f,
    y: (topPx.y - cy) / f,
    z: 1,
  };

  const c1 = cross3(baseCam, dTop);
  const c2 = cross3(upVector, dTop);
  const denom = dot3(c2, c2);
  if (!Number.isFinite(denom) || denom < 1e-12) return null;

  const h = -dot3(c1, c2) / denom;
  if (!Number.isFinite(h) || h < -1e-2) return null;
  const clampedH = h < 0 ? 0 : h;

  const topZ = baseCam.z + clampedH * upVector.z;
  if (topZ <= 1) return null;

  return clampedH;
}

/**
 * Projects a 3D vertical point at height `heightMm` above `basePx` back into image pixels.
 */
export function projectHeightAboveBase(
  heightCal: HeightCalibration,
  basePx: Point,
  heightMm: number,
): Point | null {
  if (!Number.isFinite(heightMm) || heightMm < 0) return null;
  const baseCam = backprojectPointToCardPlane(heightCal, basePx);
  if (!baseCam) return null;
  const topCam = add3(baseCam, scale3(heightCal.upVector, heightMm));
  if (topCam.z <= 1) return null;
  return {
    x: heightCal.cx + (heightCal.focalLengthPx * topCam.x) / topCam.z,
    y: heightCal.cy + (heightCal.focalLengthPx * topCam.y) / topCam.z,
  };
}

/**
 * Returns the exact 2D unit ray direction in image pixels from `basePx` toward
 * increasing positive height along `upVector`, together with the maximum ray length
 * inside image bounds (and strictly before any finite zenith vanishing point).
 */
export function getVerticalRayFromBase(
  heightCal: HeightCalibration,
  basePx: Point,
): { dir: Point; maxRayLengthPx: number } {
  const { vanishingPointUp: v, imageWidth: w, imageHeight: h } = heightCal;
  const rx = v.x - basePx.x * v.z;
  const ry = v.y - basePx.y * v.z;
  const rLen = Math.hypot(rx, ry);

  const dir: Point = rLen > 1e-6 ? { x: rx / rLen, y: ry / rLen } : { x: 0, y: -1 };

  // Compute maximum positive ray parameter s inside [0, w] x [0, h]
  let maxS = Math.hypot(w, h);
  if (dir.x > 1e-9) {
    maxS = Math.min(maxS, (w - basePx.x) / dir.x);
  } else if (dir.x < -1e-9) {
    maxS = Math.min(maxS, -basePx.x / dir.x);
  }
  if (dir.y > 1e-9) {
    maxS = Math.min(maxS, (h - basePx.y) / dir.y);
  } else if (dir.y < -1e-9) {
    maxS = Math.min(maxS, -basePx.y / dir.y);
  }

  // When looking upward (v.z > 0), the zenith vanishing point lies ahead along +dir at h = +inf.
  if (v.z > 1e-6) {
    const vpX = v.x / v.z;
    const vpY = v.y / v.z;
    const distToVp = (vpX - basePx.x) * dir.x + (vpY - basePx.y) * dir.y;
    if (distToVp > 0) {
      maxS = Math.min(maxS, distToVp * 0.92);
    }
  }

  return { dir, maxRayLengthPx: Math.max(0, maxS) };
}

/**
 * Projects a raw pointer image coordinate onto the physically vertical 2D ray
 * rising from `basePx` toward the vertical vanishing point, clamped to [0, maxRayLengthPx].
 */
export function projectPointOntoVerticalRay(
  heightCal: HeightCalibration,
  basePx: Point,
  rawTopPx: Point,
): VerticalRayProjection {
  const { dir, maxRayLengthPx } = getVerticalRayFromBase(heightCal, basePx);
  const rawS = (rawTopPx.x - basePx.x) * dir.x + (rawTopPx.y - basePx.y) * dir.y;
  const s = clamp(rawS, 0, maxRayLengthPx);
  return {
    point: {
      x: basePx.x + s * dir.x,
      y: basePx.y + s * dir.y,
    },
    dir,
    distanceAlongRayPx: s,
    maxRayLengthPx,
  };
}

function sampleRgbaChannelBilinear(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  x: number,
  y: number,
  channel: 0 | 1 | 2,
): number {
  const cx = clamp(x, 0, width - 1.0001);
  const cy = clamp(y, 0, height - 1.0001);
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = Math.min(width - 1, x0 + 1);
  const y1 = Math.min(height - 1, y0 + 1);
  const wx = cx - x0;
  const wy = cy - y0;

  const p00 = (y0 * width + x0) * 4 + channel;
  const p10 = (y0 * width + x1) * 4 + channel;
  const p01 = (y1 * width + x0) * 4 + channel;
  const p11 = (y1 * width + x1) * 4 + channel;

  return (
    rgba[p00] * (1 - wx) * (1 - wy) +
    rgba[p10] * wx * (1 - wy) +
    rgba[p01] * (1 - wx) * wy +
    rgba[p11] * wx * wy
  );
}

/**
 * Projects `rawTopPx` onto the 2D vertical ray `basePx -> v_up` and optionally snaps
 * sub-pixel to the strongest top silhouette edge crossing the ray within `searchRadiusPx`.
 * Samples directly from `rgba` and `edgeIndex.lines` without materializing `photo.luma`.
 */
export function snapAlongVerticalRay(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  edgeIndex: EdgeSnapIndex | null,
  heightCal: HeightCalibration,
  basePx: Point,
  rawTopPx: Point,
  searchRadiusPx: number,
  snapEnabled: boolean,
): VerticalRaySnapResult {
  const proj = projectPointOntoVerticalRay(heightCal, basePx, rawTopPx);
  const { dir, distanceAlongRayPx: s0, maxRayLengthPx } = proj;

  if (!snapEnabled || searchRadiusPx <= 0.5 || maxRayLengthPx <= 1) {
    return {
      point: proj.point,
      rayDir: dir,
      snapped: false,
      kind: 'none',
      distancePx: Infinity,
    };
  }

  // 1. Check detected straight edges crossing the vertical ray at a non-glancing angle
  if (edgeIndex && edgeIndex.lines.length > 0) {
    let bestS = -1;
    let bestScore = Infinity;
    let bestDist = Infinity;
    let bestTangent: Point | undefined;

    for (let i = 0; i < edgeIndex.lines.length; i++) {
      const line = edgeIndex.lines[i];
      const det = dir.x * line.ty - dir.y * line.tx;
      if (Math.abs(det) < 0.3) continue; // Ignore lines nearly parallel to the vertical ray

      const dx = line.a.x - basePx.x;
      const dy = line.a.y - basePx.y;
      const sHit = (dx * line.ty - dy * line.tx) / det;
      const tHit = (dx * dir.y - dy * dir.x) / det;

      if (sHit < 0 || sHit > maxRayLengthPx) continue;
      if (tHit < -3 || tHit > line.lengthPx + 3) continue;

      const dist = Math.abs(sHit - s0);
      if (dist > searchRadiusPx) continue;

      const strengthWeight =
        0.75 + 0.25 * Math.min(3, line.strength / Math.max(1, edgeIndex.edgeThresh));
      const score = dist / strengthWeight;
      if (score < bestScore) {
        bestScore = score;
        bestS = sHit;
        bestDist = dist;
        bestTangent = { x: line.tx, y: line.ty };
      }
    }

    if (bestS >= 0) {
      return {
        point: { x: basePx.x + bestS * dir.x, y: basePx.y + bestS * dir.y },
        rayDir: dir,
        snapped: true,
        kind: 'edge',
        distancePx: bestDist,
        tangent: bestTangent,
      };
    }
  }

  // 2. Full-resolution 1D directional RGB contrast peak along the vertical ray (handles curved rims)
  const step = 0.5;
  const sMin = Math.max(0, s0 - searchRadiusPx);
  const sMax = Math.min(maxRayLengthPx, s0 + searchRadiusPx);
  const count = Math.floor((sMax - sMin) / step) + 1;
  if (count < 3) {
    return {
      point: proj.point,
      rayDir: dir,
      snapped: false,
      kind: 'none',
      distancePx: Infinity,
    };
  }

  const perpX = -dir.y;
  const perpY = dir.x;
  const grads = new Float32Array(count);
  let maxGrad = 0;

  for (let k = 0; k < count; k++) {
    const s = sMin + k * step;
    const xPlus = basePx.x + (s + 1) * dir.x;
    const yPlus = basePx.y + (s + 1) * dir.y;
    const xMinus = basePx.x + (s - 1) * dir.x;
    const yMinus = basePx.y + (s - 1) * dir.y;

    let gBest = 0;
    for (let ch = 0 as 0 | 1 | 2; ch < 3; ch = (ch + 1) as 0 | 1 | 2) {
      // Average 3 lateral taps (-1, 0, +1 px) perpendicular to the ray to suppress sensor noise
      let vPlus = 0;
      let vMinus = 0;
      for (let lat = -1; lat <= 1; lat++) {
        const lx = lat * perpX;
        const ly = lat * perpY;
        vPlus += sampleRgbaChannelBilinear(rgba, width, height, xPlus + lx, yPlus + ly, ch);
        vMinus += sampleRgbaChannelBilinear(rgba, width, height, xMinus + lx, yMinus + ly, ch);
      }
      const diff = Math.abs(vPlus - vMinus) / 3;
      if (diff > gBest) gBest = diff;
    }

    grads[k] = gBest;
    if (gBest > maxGrad) maxGrad = gBest;
  }

  const gradThresh = Math.max(18, maxGrad * 0.35);
  let bestK = -1;
  let bestScore = Infinity;

  for (let k = 1; k < count - 1; k++) {
    const g = grads[k];
    if (g < gradThresh) continue;
    if (g < grads[k - 1] || g <= grads[k + 1]) continue;

    const s = sMin + k * step;
    const dist = Math.abs(s - s0);
    const score = dist / (0.7 + 0.3 * Math.min(3, g / gradThresh));
    if (score < bestScore) {
      bestScore = score;
      bestK = k;
    }
  }

  if (bestK >= 1) {
    const gm = grads[bestK - 1];
    const g0 = grads[bestK];
    const gp = grads[bestK + 1];
    const denom = gm - 2 * g0 + gp;
    const sub =
      Math.abs(denom) > 1e-6 ? clamp((0.5 * (gm - gp)) / denom, -0.5, 0.5) : 0;
    const sSnapped = clamp(sMin + (bestK + sub) * step, 0, maxRayLengthPx);
    return {
      point: { x: basePx.x + sSnapped * dir.x, y: basePx.y + sSnapped * dir.y },
      rayDir: dir,
      snapped: true,
      kind: 'edge',
      distancePx: Math.abs(sSnapped - s0),
      tangent: { x: perpX, y: perpY },
    };
  }

  return {
    point: proj.point,
    rayDir: dir,
    snapped: false,
    kind: 'none',
    distancePx: Infinity,
  };
}
