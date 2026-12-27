import { describe, expect, it } from 'vitest';
import type { CapturedGravity } from '../../types';
import { estimateFocalLengthPx, type PhotoExif } from '../../utils/exif';
import { buildEdgeSnapIndex } from '../edgeSnap';
import {
  createCardCalibration,
  ID1_HEIGHT_MM,
  ID1_WIDTH_MM,
} from '../homography';
import {
  createHeightCalibration,
  deviceOrientationToCameraGravity,
  deviceUpToCameraGravity,
  estimateVerticalHeightMm,
  GRAVITY_CONSISTENCY_MAX_DEG,
  projectHeightAboveBase,
  projectPointOntoVerticalRay,
  snapAlongVerticalRay,
  solveGravityLockedCardPnP,
  type Vec3,
} from '../height';
import type { Point, Quad } from '../types';

/**
 * Deterministic PRNG (Mulberry32) for reproducible Monte Carlo jitter tests.
 */
function mulberry32(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianNoise(rng: () => number, sigma: number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * sigma;
}

interface SyntheticTableScene {
  imageWidth: number;
  imageHeight: number;
  focalPx: number;
  exif: PhotoExif;
  quad: Quad;
  gravityDown: CapturedGravity;
  /** True camera-frame downward plane normal */
  planeDown: Vec3;
  projectWorldPoint: (wx: number, wy: number, heightMm: number) => Point;
}

/**
 * Builds an exact synthetic pinhole camera looking down at a flat table plane (Z = 0)
 * at elevation `elevationDeg` above the table, optional camera roll, card yaw,
 * camera distance `distanceMm`, and optional table slant `surfaceSlantDeg`.
 */
function createSyntheticScene(options: {
  elevationDeg: number;
  rollDeg?: number;
  cardYawDeg?: number;
  distanceMm?: number;
  cardOffsetXMm?: number;
  cardOffsetYMm?: number;
  surfaceSlantDeg?: number;
  f35?: number;
  imageWidth?: number;
  imageHeight?: number;
}): SyntheticTableScene {
  const imageWidth = options.imageWidth ?? 1600;
  const imageHeight = options.imageHeight ?? 1200;
  const f35 = options.f35 ?? 26;
  const exif: PhotoExif = { focalLengthIn35mmFilm: f35, isUltrawide: f35 < 18 };
  const focalPx = estimateFocalLengthPx(imageWidth, imageHeight, exif);
  const cx = imageWidth * 0.5;
  const cy = imageHeight * 0.5;

  const elev = (options.elevationDeg * Math.PI) / 180;
  const roll = ((options.rollDeg ?? 0) * Math.PI) / 180;
  const yaw = ((options.cardYawDeg ?? 0) * Math.PI) / 180;
  const slant = ((options.surfaceSlantDeg ?? 0) * Math.PI) / 180;
  const dist = options.distanceMm ?? 480;

  // World-downward gravity vector in unrolled camera coords: (0, cos(elev), sin(elev))
  const gUnrolled: Vec3 = { x: 0, y: Math.cos(elev), z: Math.sin(elev) };
  // Apply camera roll around Z_c
  const cosR = Math.cos(roll);
  const sinR = Math.sin(roll);
  const rotateRoll = (v: Vec3): Vec3 => ({
    x: v.x * cosR - v.y * sinR,
    y: v.x * sinR + v.y * cosR,
    z: v.z,
  });

  const gDown = rotateRoll(gUnrolled);

  // Plane downward normal: optionally slanted by `surfaceSlantDeg` around camera X axis
  const planeElev = elev + slant;
  const planeDown = rotateRoll({ x: 0, y: Math.cos(planeElev), z: Math.sin(planeElev) });

  // Orthonormal plane basis (e1, e2) with e1 x e2 = planeDown
  const e1Base = rotateRoll({ x: 1, y: 0, z: 0 });
  const e2Base = rotateRoll({ x: 0, y: Math.sin(planeElev), z: -Math.cos(planeElev) });

  // Card axes rotated by cardYaw in the plane
  const cosY = Math.cos(yaw);
  const sinY = Math.sin(yaw);
  const r1: Vec3 = {
    x: cosY * e1Base.x + sinY * e2Base.x,
    y: cosY * e1Base.y + sinY * e2Base.y,
    z: cosY * e1Base.z + sinY * e2Base.z,
  };
  const r2: Vec3 = {
    x: -sinY * e1Base.x + cosY * e2Base.x,
    y: -sinY * e1Base.y + cosY * e2Base.y,
    z: -sinY * e1Base.z + cosY * e2Base.z,
  };
  const upVec: Vec3 = { x: -planeDown.x, y: -planeDown.y, z: -planeDown.z };

  const cardCenterCam: Vec3 = {
    x: options.cardOffsetXMm ?? 0,
    y: options.cardOffsetYMm ?? 0,
    z: dist,
  };
  const tOrigin: Vec3 = {
    x: cardCenterCam.x - (ID1_WIDTH_MM * 0.5) * r1.x - (ID1_HEIGHT_MM * 0.5) * r2.x,
    y: cardCenterCam.y - (ID1_WIDTH_MM * 0.5) * r1.y - (ID1_HEIGHT_MM * 0.5) * r2.y,
    z: cardCenterCam.z - (ID1_WIDTH_MM * 0.5) * r1.z - (ID1_HEIGHT_MM * 0.5) * r2.z,
  };

  const projectWorldPoint = (wx: number, wy: number, heightMm: number): Point => {
    const X = tOrigin.x + wx * r1.x + wy * r2.x + heightMm * upVec.x;
    const Y = tOrigin.y + wx * r1.y + wy * r2.y + heightMm * upVec.y;
    const Z = tOrigin.z + wx * r1.z + wy * r2.z + heightMm * upVec.z;
    return {
      x: cx + (focalPx * X) / Z,
      y: cy + (focalPx * Y) / Z,
    };
  };

  const quad: Quad = [
    projectWorldPoint(0, 0, 0),
    projectWorldPoint(ID1_WIDTH_MM, 0, 0),
    projectWorldPoint(ID1_WIDTH_MM, ID1_HEIGHT_MM, 0),
    projectWorldPoint(0, ID1_HEIGHT_MM, 0),
  ];

  return {
    imageWidth,
    imageHeight,
    focalPx,
    exif,
    quad,
    gravityDown: { gx: gDown.x, gy: gDown.y, gz: gDown.z, source: 'gravity-sensor' },
    planeDown,
    projectWorldPoint,
  };
}

describe('3D vertical height geometry & 4-DoF gravity-locked card PnP', () => {
  it('recovers exact synthetic 3D vertical heights across 15°, 30°, 45°, and 60° elevations', () => {
    for (const elevationDeg of [15, 30, 45, 60]) {
      const scene = createSyntheticScene({
        elevationDeg,
        rollDeg: 4,
        cardYawDeg: 18,
        distanceMm: 520,
      });

      const cardCal = createCardCalibration(scene.quad)!;
      expect(cardCal).not.toBeNull();

      for (const gravity of [null, scene.gravityDown]) {
        const hCal = createHeightCalibration(
          cardCal,
          scene.imageWidth,
          scene.imageHeight,
          scene.exif,
          gravity,
        )!;
        expect(hCal).not.toBeNull();
        expect(hCal.cameraElevationDeg).toBeCloseTo(elevationDeg, 1);
        expect(hCal.nearTopDown).toBe(false);
        expect(hCal.slantedSurface).toBe(false);

        for (const [wx, wy, trueHeightMm] of [
          [120, 20, 100],
          [-80, -30, 150],
          [40, 90, 210],
        ] as const) {
          const basePx = scene.projectWorldPoint(wx, wy, 0);
          const topPx = scene.projectWorldPoint(wx, wy, trueHeightMm);
          const estMm = estimateVerticalHeightMm(hCal, basePx, topPx);
          expect(estMm).not.toBeNull();
          const relErr = Math.abs(estMm! - trueHeightMm) / trueHeightMm;
          expect(relErr).toBeLessThan(0.002);
        }
      }
    }
  });

  it('dramatically reduces wide-shot height error vs raw 8-DoF DLT under 0.5 px corner jitter', () => {
    // Wide-shot card (~115 px wide) at 30 deg elevation with 150 mm tall object
    const scene = createSyntheticScene({
      elevationDeg: 30,
      rollDeg: 2,
      cardYawDeg: 12,
      distanceMm: 880,
      cardOffsetXMm: -90,
      cardOffsetYMm: 60,
    });

    const cardWidthPx = Math.hypot(
      scene.quad[1].x - scene.quad[0].x,
      scene.quad[1].y - scene.quad[0].y,
    );
    expect(cardWidthPx).toBeGreaterThan(95);
    expect(cardWidthPx).toBeLessThan(140);

    const trueHeightMm = 150;
    const basePx = scene.projectWorldPoint(140, -20, 0);
    const topPx = scene.projectWorldPoint(140, -20, trueHeightMm);

    const rng = mulberry32(42);
    const trials = 80;
    const dltErrors: number[] = [];
    const gravityErrors: number[] = [];

    for (let t = 0; t < trials; t++) {
      const jitteredQuad: Quad = [
        {
          x: scene.quad[0].x + gaussianNoise(rng, 0.5),
          y: scene.quad[0].y + gaussianNoise(rng, 0.5),
        },
        {
          x: scene.quad[1].x + gaussianNoise(rng, 0.5),
          y: scene.quad[1].y + gaussianNoise(rng, 0.5),
        },
        {
          x: scene.quad[2].x + gaussianNoise(rng, 0.5),
          y: scene.quad[2].y + gaussianNoise(rng, 0.5),
        },
        {
          x: scene.quad[3].x + gaussianNoise(rng, 0.5),
          y: scene.quad[3].y + gaussianNoise(rng, 0.5),
        },
      ];

      const cardCal = createCardCalibration(jitteredQuad);
      if (!cardCal) continue;

      const dltCal = createHeightCalibration(
        cardCal,
        scene.imageWidth,
        scene.imageHeight,
        scene.exif,
        null,
      )!;
      const dltH = estimateVerticalHeightMm(dltCal, basePx, topPx);

      // Direct 4-DoF gravity-locked PnP with realistic 0.5 deg sensor noise
      const gravNoiseRad = (gaussianNoise(rng, 0.5) * Math.PI) / 180;
      const noisyGravity: Vec3 = {
        x: scene.gravityDown.gx + gravNoiseRad * 0.5,
        y: scene.gravityDown.gy + gravNoiseRad * 0.5,
        z: scene.gravityDown.gz - gravNoiseRad * 0.5,
      };
      const pnpPose = solveGravityLockedCardPnP(
        cardCal.quad,
        scene.imageWidth,
        scene.imageHeight,
        scene.focalPx,
        noisyGravity,
        dltCal.pose,
      )!;
      expect(pnpPose).not.toBeNull();

      const lockedCal = {
        ...dltCal,
        pose: pnpPose,
        upVector: { x: -pnpPose.r3.x, y: -pnpPose.r3.y, z: -pnpPose.r3.z },
      };
      const gravH = estimateVerticalHeightMm(lockedCal, basePx, topPx);

      if (dltH !== null && gravH !== null) {
        dltErrors.push(Math.abs(dltH - trueHeightMm) / trueHeightMm);
        gravityErrors.push(Math.abs(gravH - trueHeightMm) / trueHeightMm);
      }
    }

    dltErrors.sort((a, b) => a - b);
    gravityErrors.sort((a, b) => a - b);

    const p90Idx = Math.floor(dltErrors.length * 0.9);
    const dltP90 = dltErrors[p90Idx];
    const gravP90 = gravityErrors[p90Idx];

    expect(dltP90).toBeGreaterThan(0.08);
    expect(gravP90).toBeLessThan(0.03);
    expect(dltP90 / gravP90).toBeGreaterThan(5);
  });

  it('locks to gravity when disagreement <= 8° and falls back to card normal with slantedSurface=true when > 8°', () => {
    // 1) Level card with slight 3 deg sensor bias (<= 8 deg) -> locks to gravity
    const levelScene = createSyntheticScene({ elevationDeg: 35, distanceMm: 420 });
    const levelCardCal = createCardCalibration(levelScene.quad)!;
    const smallBiasRad = (3 * Math.PI) / 180;
    const biasedGravity: CapturedGravity = {
      gx: levelScene.gravityDown.gx,
      gy:
        levelScene.gravityDown.gy * Math.cos(smallBiasRad) -
        levelScene.gravityDown.gz * Math.sin(smallBiasRad),
      gz:
        levelScene.gravityDown.gy * Math.sin(smallBiasRad) +
        levelScene.gravityDown.gz * Math.cos(smallBiasRad),
      source: 'gravity-sensor',
    };

    const locked = createHeightCalibration(
      levelCardCal,
      levelScene.imageWidth,
      levelScene.imageHeight,
      levelScene.exif,
      biasedGravity,
    )!;
    expect(locked.hasGravitySensor).toBe(true);
    expect(locked.usedGravityLock).toBe(true);
    expect(locked.slantedSurface).toBe(false);
    expect(locked.gravityDisagreementDeg).toBeLessThanOrEqual(GRAVITY_CONSISTENCY_MAX_DEG);

    // 2) Card resting on a 14 deg slanted ramp (> 8 deg disagreement) -> fallback to card normal
    const rampScene = createSyntheticScene({
      elevationDeg: 30,
      surfaceSlantDeg: 14,
      distanceMm: 420,
    });
    const rampCardCal = createCardCalibration(rampScene.quad)!;
    const rampCal = createHeightCalibration(
      rampCardCal,
      rampScene.imageWidth,
      rampScene.imageHeight,
      rampScene.exif,
      rampScene.gravityDown,
    )!;

    expect(rampCal.hasGravitySensor).toBe(true);
    expect(rampCal.usedGravityLock).toBe(false);
    expect(rampCal.slantedSurface).toBe(true);
    expect(rampCal.gravityDisagreementDeg!).toBeGreaterThan(GRAVITY_CONSISTENCY_MAX_DEG);

    // Height measured perpendicular to the slanted card plane remains accurate
    const basePx = rampScene.projectWorldPoint(90, 10, 0);
    const topPx = rampScene.projectWorldPoint(90, 10, 120);
    const estMm = estimateVerticalHeightMm(rampCal, basePx, topPx);
    expect(estMm).not.toBeNull();
    expect(Math.abs(estMm! - 120) / 120).toBeLessThan(0.01);
  });

  it('constrains and clamps top handle projections strictly onto the 2D vertical ray', () => {
    const scene = createSyntheticScene({ elevationDeg: 35, rollDeg: 6, distanceMm: 460 });
    const cardCal = createCardCalibration(scene.quad)!;
    const hCal = createHeightCalibration(
      cardCal,
      scene.imageWidth,
      scene.imageHeight,
      scene.exif,
      scene.gravityDown,
    )!;

    const basePx = scene.projectWorldPoint(130, 10, 0);
    const trueTopPx = scene.projectWorldPoint(130, 10, 140);

    // Pulling cursor far sideways off the vertical ray still projects right onto the vertical line
    const offsetCursor: Point = { x: trueTopPx.x + 120, y: trueTopPx.y };
    const projected = projectPointOntoVerticalRay(hCal, basePx, offsetCursor);

    // Cross product of (projected - base) and (trueTop - base) must be ~0 (collinear)
    const v1x = projected.point.x - basePx.x;
    const v1y = projected.point.y - basePx.y;
    const v2x = trueTopPx.x - basePx.x;
    const v2y = trueTopPx.y - basePx.y;
    const cross = Math.abs(v1x * v2y - v1y * v2x) / (Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y));
    expect(cross).toBeLessThan(1e-4);

    // Dragging below the base clamps cleanly to s = 0 (at base)
    const belowCursor: Point = { x: basePx.x, y: basePx.y + 180 };
    const clampedBelow = projectPointOntoVerticalRay(hCal, basePx, belowCursor);
    expect(clampedBelow.distanceAlongRayPx).toBe(0);
    expect(clampedBelow.point.x).toBeCloseTo(basePx.x, 5);
    expect(clampedBelow.point.y).toBeCloseTo(basePx.y, 5);

    // Dragging far past the top of the image clamps within image bounds
    const aboveCursor: Point = { x: basePx.x, y: -5000 };
    const clampedAbove = projectPointOntoVerticalRay(hCal, basePx, aboveCursor);
    expect(clampedAbove.point.x).toBeGreaterThanOrEqual(-1e-6);
    expect(clampedAbove.point.x).toBeLessThanOrEqual(scene.imageWidth + 1e-6);
    expect(clampedAbove.point.y).toBeGreaterThanOrEqual(-1e-6);
    expect(clampedAbove.point.y).toBeLessThanOrEqual(scene.imageHeight + 1e-6);

    // Round-trip projection of a height above base matches trueTopPx
    const roundTrip = projectHeightAboveBase(hCal, basePx, 140)!;
    expect(roundTrip).not.toBeNull();
    expect(Math.hypot(roundTrip.x - trueTopPx.x, roundTrip.y - trueTopPx.y)).toBeLessThan(0.5);
  });

  it('snaps sub-pixel along the vertical ray directly from rgba without luma allocation', () => {
    const width = 400;
    const height = 300;
    const rgba = new Uint8ClampedArray(width * height * 4);
    // Light background (220), dark vertical object from y=90..240, x=170..230
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const inside = x >= 170 && x <= 230 && y >= 90 && y <= 240;
        const val = inside ? 32 : 225;
        const idx = (y * width + x) * 4;
        rgba[idx] = val;
        rgba[idx + 1] = val;
        rgba[idx + 2] = val;
        rgba[idx + 3] = 255;
      }
    }

    const scene = createSyntheticScene({
      elevationDeg: 30,
      distanceMm: 450,
      imageWidth: width,
      imageHeight: height,
    });
    const cardCal = createCardCalibration(scene.quad)!;
    const hCal = createHeightCalibration(
      cardCal,
      width,
      height,
      scene.exif,
      scene.gravityDown,
    )!;
    const edgeIndex = buildEdgeSnapIndex({ rgba, width, height });

    const basePx = { x: 200, y: 240 };
    const rawNearTop = { x: 215, y: 94.2 }; // 4.2 px below top rim + lateral drift

    const snapped = snapAlongVerticalRay(
      rgba,
      width,
      height,
      edgeIndex,
      hCal,
      basePx,
      rawNearTop,
      9,
      true,
    );
    expect(snapped.snapped).toBe(true);
    expect(snapped.kind).toBe('edge');
    // Snaps tightly to the top edge around y = 90 while staying strictly on the vertical ray
    expect(Math.abs(snapped.point.y - 90)).toBeLessThan(1.5);
    expect(Math.abs(snapped.point.x - 200)).toBeLessThan(1.5);

    // When snapEnabled is false, stays projected on ray without snapping
    const unsnapped = snapAlongVerticalRay(
      rgba,
      width,
      height,
      edgeIndex,
      hCal,
      basePx,
      rawNearTop,
      9,
      false,
    );
    expect(unsnapped.snapped).toBe(false);
    expect(unsnapped.kind).toBe('none');
    expect(unsnapped.point.y).toBeCloseTo(94.2, 1);
  });

  it('reports all diagnostic warning flags accurately (no gravity, missing focal, nearTopDown)', () => {
    // 1) Uploaded photo with no EXIF and no gravity at 35 deg elevation
    const uploadScene = createSyntheticScene({ elevationDeg: 35, distanceMm: 440 });
    const uploadCardCal = createCardCalibration(uploadScene.quad)!;
    const uploadCal = createHeightCalibration(
      uploadCardCal,
      uploadScene.imageWidth,
      uploadScene.imageHeight,
      null,
      null,
    )!;
    expect(uploadCal.hasGravitySensor).toBe(false);
    expect(uploadCal.usedGravityLock).toBe(false);
    expect(uploadCal.missingExifFocal).toBe(true);
    expect(uploadCal.nearTopDown).toBe(false);
    expect(uploadCal.slantedSurface).toBe(false);

    // 2) Near top-down shot at 74 deg elevation -> nearTopDown = true
    const steepScene = createSyntheticScene({ elevationDeg: 74, distanceMm: 440 });
    const steepCardCal = createCardCalibration(steepScene.quad)!;
    const steepCal = createHeightCalibration(
      steepCardCal,
      steepScene.imageWidth,
      steepScene.imageHeight,
      steepScene.exif,
      steepScene.gravityDown,
    )!;
    expect(steepCal.hasGravitySensor).toBe(true);
    expect(steepCal.missingExifFocal).toBe(false);
    expect(steepCal.cameraElevationDeg).toBeGreaterThan(70);
    expect(steepCal.nearTopDown).toBe(true);
  });

  it('maps GravitySensor and DeviceOrientationEvent readings across screen orientations', () => {
    // Upright portrait (0 deg): GravitySensor reports (0, +9.81, 0), DeviceOrientation beta=90, gamma=0
    const gPortrait = deviceUpToCameraGravity(0, 9.81, 0, 0, 'gravity-sensor')!;
    expect(gPortrait.gx).toBeCloseTo(0, 5);
    expect(gPortrait.gy).toBeCloseTo(1, 5);
    expect(gPortrait.gz).toBeCloseTo(0, 5);

    const oPortrait = deviceOrientationToCameraGravity(90, 0, 0)!;
    expect(oPortrait.gx).toBeCloseTo(0, 5);
    expect(oPortrait.gy).toBeCloseTo(1, 5);
    expect(oPortrait.gz).toBeCloseTo(0, 5);

    // Portrait tilted 30 deg down looking at a table (beta = 60, gamma = 0)
    const oTilted = deviceOrientationToCameraGravity(60, 0, 0)!;
    expect(oTilted.gx).toBeCloseTo(0, 5);
    expect(oTilted.gy).toBeCloseTo(Math.cos(Math.PI / 6), 5);
    expect(oTilted.gz).toBeCloseTo(Math.sin(Math.PI / 6), 5);

    // Landscape-primary (90 deg CCW): upright GravitySensor reports (+9.81, 0, 0), beta=0, gamma=-90
    const gLand90 = deviceUpToCameraGravity(9.81, 0, 0, 90, 'gravity-sensor')!;
    expect(gLand90.gx).toBeCloseTo(0, 5);
    expect(gLand90.gy).toBeCloseTo(1, 5);
    expect(gLand90.gz).toBeCloseTo(0, 5);

    const oLand90 = deviceOrientationToCameraGravity(0, -90, 90)!;
    expect(oLand90.gx).toBeCloseTo(0, 5);
    expect(oLand90.gy).toBeCloseTo(1, 5);
    expect(oLand90.gz).toBeCloseTo(0, 5);

    // Landscape-secondary (270 deg): upright GravitySensor reports (-9.81, 0, 0)
    const gLand270 = deviceUpToCameraGravity(-9.81, 0, 0, 270, 'gravity-sensor')!;
    expect(gLand270.gx).toBeCloseTo(0, 5);
    expect(gLand270.gy).toBeCloseTo(1, 5);
    expect(gLand270.gz).toBeCloseTo(0, 5);

    // Upside-down portrait (180 deg): upright GravitySensor reports (0, -9.81, 0)
    const gUpsideDown = deviceUpToCameraGravity(0, -9.81, 0, 180, 'gravity-sensor')!;
    expect(gUpsideDown.gx).toBeCloseTo(0, 5);
    expect(gUpsideDown.gy).toBeCloseTo(1, 5);
    expect(gUpsideDown.gz).toBeCloseTo(0, 5);
  });
});
