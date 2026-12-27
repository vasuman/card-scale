import { describe, expect, it } from 'vitest';
import {
  computeHomography,
  createCardCalibration,
  ID1_CORNER_RADIUS_MM,
  ID1_HEIGHT_MM,
  ID1_WIDTH_MM,
  measureSegmentMm,
  projectPoint,
} from '../homography';
import { refineCardQuad } from '../refine';
import type { Quad } from '../types';

/**
 * Signed distance to an ISO/IEC 7810 ID-1 rounded rectangle in card-plane mm
 * centered on [0, 85.60] x [0, 53.98] with 3.18 mm corner radius.
 * Negative inside the card, positive outside.
 */
function roundedId1SdfMm(xMm: number, yMm: number): number {
  const r = ID1_CORNER_RADIUS_MM;
  const hx = ID1_WIDTH_MM * 0.5 - r;
  const hy = ID1_HEIGHT_MM * 0.5 - r;
  const qx = Math.abs(xMm - ID1_WIDTH_MM * 0.5) - hx;
  const qy = Math.abs(yMm - ID1_HEIGHT_MM * 0.5) - hy;
  return (
    Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) +
    Math.min(Math.max(qx, qy), 0) -
    r
  );
}

/**
 * Renders a perspective-projected anti-aliased rounded-corner ID-1 card onto
 * a synthetic grayscale luma buffer with optional edge occlusion/glare.
 */
function renderSyntheticRoundedCard(
  width: number,
  height: number,
  trueCornersPx: Quad,
  withGlareOutlier = false,
): Float32Array {
  const cardWorld: Quad = [
    { x: 0, y: 0 },
    { x: ID1_WIDTH_MM, y: 0 },
    { x: ID1_WIDTH_MM, y: ID1_HEIGHT_MM },
    { x: 0, y: ID1_HEIGHT_MM },
  ];
  const pxToMm = computeHomography(trueCornersPx, cardWorld);
  const luma = new Float32Array(width * height);

  const sub = 4;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let inside = 0;
      for (let sy = 0; sy < sub; sy++) {
        for (let sx = 0; sx < sub; sx++) {
          const pMm = projectPoint(pxToMm, {
            x: x + (sx + 0.5) / sub - 0.5,
            y: y + (sy + 0.5) / sub - 0.5,
          });
          if (pMm && roundedId1SdfMm(pMm.x, pMm.y) <= 0) {
            inside++;
          }
        }
      }
      const coverage = inside / (sub * sub);
      // Dark card (luma 42) on bright desk (luma 218)
      let val = 218 * (1 - coverage) + 42 * coverage;

      if (withGlareOutlier) {
        const pMm = projectPoint(pxToMm, { x, y });
        // Add a local bright glare patch interrupting ~12% of the top edge
        if (pMm && pMm.x > 34 && pMm.x < 44 && pMm.y > -4 && pMm.y < 6) {
          val = 235;
        }
      }

      luma[y * width + x] = val;
    }
  }
  return luma;
}

describe('middle-65% Huber-IRLS straight-edge refinement', () => {
  it('recovers sharp virtual corners on a rounded-corner ID-1 card to < 0.3% scale error', () => {
    const width = 640;
    const height = 480;

    // Perspective-tilted true sharp virtual corners of the ID-1 card
    const trueCorners: Quad = [
      { x: 148.3, y: 126.7 },
      { x: 452.6, y: 109.2 },
      { x: 484.1, y: 298.8 },
      { x: 132.4, y: 317.5 },
    ];

    const luma = renderSyntheticRoundedCard(width, height, trueCorners);

    // Perturb rough corners by +/- 4-6 px (simulating coarse mask + rounded corner shrinkage)
    const roughCorners: Quad = [
      { x: trueCorners[0].x + 5.2, y: trueCorners[0].y + 4.4 },
      { x: trueCorners[1].x - 4.8, y: trueCorners[1].y + 3.9 },
      { x: trueCorners[2].x - 5.5, y: trueCorners[2].y - 4.1 },
      { x: trueCorners[3].x + 4.6, y: trueCorners[3].y - 5.0 },
    ];

    const refined = refineCardQuad(luma, width, height, roughCorners);
    expect(refined.snappedEdges).toBe(4);
    expect(refined.meanResidualPx).toBeLessThan(0.25);

    for (let i = 0; i < 4; i++) {
      const errPx = Math.hypot(
        refined.quad[i].x - trueCorners[i].x,
        refined.quad[i].y - trueCorners[i].y,
      );
      expect(errPx).toBeLessThan(0.4);
    }

    // Compare scale accuracy on a known external coplanar 150 mm segment
    const trueCal = createCardCalibration(trueCorners)!;
    const refinedCal = createCardCalibration(refined.quad)!;
    const naiveShrunkCal = createCardCalibration(roughCorners)!;

    const segA = projectPoint(trueCal.mmToPx, { x: -20, y: 75 })!;
    const segB = projectPoint(trueCal.mmToPx, { x: 130, y: 75 })!;
    const expectedMm = 150.0;

    const refinedMm = measureSegmentMm(refinedCal, segA, segB)!;
    const naiveMm = measureSegmentMm(naiveShrunkCal, segA, segB)!;

    const refinedRelErr = Math.abs(refinedMm - expectedMm) / expectedMm;
    const naiveRelErr = Math.abs(naiveMm - expectedMm) / expectedMm;

    expect(refinedRelErr).toBeLessThan(0.003); // < 0.3% error
    expect(refinedRelErr).toBeLessThan(naiveRelErr * 0.1);
  });

  it('stays accurate even with a localized glare outlier interrupting an edge', () => {
    const width = 640;
    const height = 480;
    const trueCorners: Quad = [
      { x: 160.5, y: 140.2 },
      { x: 430.8, y: 134.6 },
      { x: 446.2, y: 304.9 },
      { x: 149.1, y: 312.4 },
    ];

    const luma = renderSyntheticRoundedCard(width, height, trueCorners, true);
    const roughCorners: Quad = [
      { x: trueCorners[0].x + 3.5, y: trueCorners[0].y + 3.2 },
      { x: trueCorners[1].x - 3.0, y: trueCorners[1].y + 2.8 },
      { x: trueCorners[2].x - 3.8, y: trueCorners[2].y - 3.1 },
      { x: trueCorners[3].x + 3.2, y: trueCorners[3].y - 2.9 },
    ];

    const refined = refineCardQuad(luma, width, height, roughCorners);
    expect(refined.snappedEdges).toBe(4);
    for (let i = 0; i < 4; i++) {
      const errPx = Math.hypot(
        refined.quad[i].x - trueCorners[i].x,
        refined.quad[i].y - trueCorners[i].y,
      );
      expect(errPx).toBeLessThan(0.5);
    }
  });
});
