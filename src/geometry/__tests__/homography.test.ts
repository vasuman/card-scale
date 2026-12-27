import { describe, expect, it } from 'vitest';
import {
  computeHomography,
  createCardCalibration,
  ID1_HEIGHT_MM,
  ID1_WIDTH_MM,
  measureSegmentMm,
  orderCornersLongEdgeFirst,
  projectPoint,
} from '../homography';
import type { HomographyMatrix, Point, Quad } from '../types';

/**
 * Projects 2D plane coordinates (X, Y) in mm through a synthetic pinhole camera
 * with tilt/roll/yaw into pixel coordinates.
 */
function syntheticCameraProject(
  pMm: Point,
  focalPx: number,
  cx: number,
  cy: number,
  tiltXDeg: number,
  tiltYDeg: number,
  rollDeg: number,
  zDistMm: number,
): Point {
  const rx = (tiltXDeg * Math.PI) / 180;
  const ry = (tiltYDeg * Math.PI) / 180;
  const rz = (rollDeg * Math.PI) / 180;

  // Center card around plane origin
  const x0 = pMm.x - ID1_WIDTH_MM * 0.5;
  const y0 = pMm.y - ID1_HEIGHT_MM * 0.5;

  // Roll around Z
  const x1 = x0 * Math.cos(rz) - y0 * Math.sin(rz);
  const y1 = x0 * Math.sin(rz) + y0 * Math.cos(rz);
  const z1 = 0;

  // Tilt around X
  const x2 = x1;
  const y2 = y1 * Math.cos(rx) - z1 * Math.sin(rx);
  const z2 = y1 * Math.sin(rx) + z1 * Math.cos(rx);

  // Tilt around Y
  const x3 = x2 * Math.cos(ry) + z2 * Math.sin(ry);
  const y3 = y2;
  const z3 = -x2 * Math.sin(ry) + z2 * Math.cos(ry) + zDistMm;

  return {
    x: cx + (focalPx * x3) / z3,
    y: cy + (focalPx * y3) / z3,
  };
}

describe('homography & calibration', () => {
  it('recovers perspective-warped ID-1 card and external coplanar segments within < 0.1% error', () => {
    const project = (p: Point) =>
      syntheticCameraProject(p, 1100, 600, 800, 32, -18, 27, 420);

    const cardWorld: Quad = [
      { x: 0, y: 0 },
      { x: ID1_WIDTH_MM, y: 0 },
      { x: ID1_WIDTH_MM, y: ID1_HEIGHT_MM },
      { x: 0, y: ID1_HEIGHT_MM },
    ];
    const cardPixels: Quad = [
      project(cardWorld[0]),
      project(cardWorld[1]),
      project(cardWorld[2]),
      project(cardWorld[3]),
    ];

    const calibration = createCardCalibration(cardPixels);
    expect(calibration).not.toBeNull();

    const testSegments: Array<{ a: Point; b: Point; expectedMm: number }> = [
      { a: { x: 0, y: 0 }, b: { x: ID1_WIDTH_MM, y: 0 }, expectedMm: ID1_WIDTH_MM },
      { a: { x: 0, y: 0 }, b: { x: 0, y: ID1_HEIGHT_MM }, expectedMm: ID1_HEIGHT_MM },
      {
        a: { x: 0, y: 0 },
        b: { x: ID1_WIDTH_MM, y: ID1_HEIGHT_MM },
        expectedMm: Math.hypot(ID1_WIDTH_MM, ID1_HEIGHT_MM),
      },
      // External coplanar object: 165 mm pen placed away from the card
      { a: { x: -40, y: 95 }, b: { x: 125, y: 95 }, expectedMm: 165.0 },
      // External diagonal object: 210 mm x 148 mm A5 sheet diagonal
      { a: { x: 110, y: -60 }, b: { x: 258, y: 150 }, expectedMm: Math.hypot(148, 210) },
    ];

    for (const seg of testSegments) {
      const measured = measureSegmentMm(calibration!, project(seg.a), project(seg.b));
      expect(measured).not.toBeNull();
      const relErr = Math.abs(measured! - seg.expectedMm) / seg.expectedMm;
      expect(relErr).toBeLessThan(0.001);
    }
  });

  it('orders corners consistently regardless of input permutation or card orientation', () => {
    const base: Quad = [
      { x: 100, y: 200 },
      { x: 271.2, y: 200 },
      { x: 271.2, y: 307.96 },
      { x: 100, y: 307.96 },
    ];

    const permutations: Quad[] = [
      base,
      [base[1], base[2], base[3], base[0]],
      [base[2], base[3], base[0], base[1]],
      [base[3], base[2], base[1], base[0]],
      [base[0], base[2], base[1], base[3]],
    ];

    const expected = orderCornersLongEdgeFirst(base);
    for (const perm of permutations) {
      const ordered = orderCornersLongEdgeFirst(perm);
      for (let i = 0; i < 4; i++) {
        expect(ordered[i].x).toBeCloseTo(expected[i].x, 6);
        expect(ordered[i].y).toBeCloseTo(expected[i].y, 6);
      }
      // Edge 0-1 must be the long edge
      const d01 = Math.hypot(ordered[1].x - ordered[0].x, ordered[1].y - ordered[0].y);
      const d12 = Math.hypot(ordered[2].x - ordered[1].x, ordered[2].y - ordered[1].y);
      expect(d01).toBeGreaterThan(d12);
    }
  });

  it('inverts and round-trips homography accurately', () => {
    const src: Point[] = [
      { x: 120, y: 150 },
      { x: 310, y: 135 },
      { x: 345, y: 265 },
      { x: 105, y: 275 },
    ];
    const dst: Point[] = [
      { x: 0, y: 0 },
      { x: ID1_WIDTH_MM, y: 0 },
      { x: ID1_WIDTH_MM, y: ID1_HEIGHT_MM },
      { x: 0, y: ID1_HEIGHT_MM },
    ];

    const h: HomographyMatrix = computeHomography(src, dst);
    for (let i = 0; i < 4; i++) {
      const projected = projectPoint(h, src[i]);
      expect(projected).not.toBeNull();
      expect(projected!.x).toBeCloseTo(dst[i].x, 5);
      expect(projected!.y).toBeCloseTo(dst[i].y, 5);
    }
  });

  it('rejects self-intersecting (bowtie) quads', () => {
    const bowtie: Quad = [
      { x: 0, y: 0 },
      { x: 100, y: 100 },
      { x: 100, y: 0 },
      { x: 0, y: 100 },
    ];
    expect(createCardCalibration(bowtie)).toBeNull();
  });
});
