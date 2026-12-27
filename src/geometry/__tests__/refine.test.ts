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
import { extractLuma, refineCardQuad, registerRgbaForLuma, sampleBilinear } from '../refine';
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

/**
 * Renders a perspective-projected anti-aliased rounded-corner ID-1 card onto
 * a packed RGBA buffer with arbitrary foreground/background RGB colors and an
 * optional high-contrast interior stripe near the top edge.
 */
function renderSyntheticColoredCardRgba(
  width: number,
  height: number,
  trueCornersPx: Quad,
  cardRgb: readonly [number, number, number],
  bgRgb: readonly [number, number, number],
  withInteriorStripe = false,
): Uint8ClampedArray {
  const cardWorld: Quad = [
    { x: 0, y: 0 },
    { x: ID1_WIDTH_MM, y: 0 },
    { x: ID1_WIDTH_MM, y: ID1_HEIGHT_MM },
    { x: 0, y: ID1_HEIGHT_MM },
  ];
  const pxToMm = computeHomography(trueCornersPx, cardWorld);
  const rgba = new Uint8ClampedArray(width * height * 4);

  const sub = 4;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let inside = 0;
      let stripe = 0;
      for (let sy = 0; sy < sub; sy++) {
        for (let sx = 0; sx < sub; sx++) {
          const pMm = projectPoint(pxToMm, {
            x: x + (sx + 0.5) / sub - 0.5,
            y: y + (sy + 0.5) / sub - 0.5,
          });
          if (pMm && roundedId1SdfMm(pMm.x, pMm.y) <= 0) {
            inside++;
            if (withInteriorStripe && pMm.y > 4.2 && pMm.y < 7.2 && pMm.x > 8 && pMm.x < 78) {
              stripe++;
            }
          }
        }
      }
      const coverage = inside / (sub * sub);
      const stripeCov = stripe / (sub * sub);

      let r = bgRgb[0] * (1 - coverage) + cardRgb[0] * coverage;
      let g = bgRgb[1] * (1 - coverage) + cardRgb[1] * coverage;
      let b = bgRgb[2] * (1 - coverage) + cardRgb[2] * coverage;

      if (stripeCov > 0) {
        r = r * (1 - stripeCov) + 240 * stripeCov;
        g = g * (1 - stripeCov) + 240 * stripeCov;
        b = b * (1 - stripeCov) + 240 * stripeCov;
      }

      const idx = (y * width + x) * 4;
      rgba[idx] = Math.round(r);
      rgba[idx + 1] = Math.round(g);
      rgba[idx + 2] = Math.round(b);
      rgba[idx + 3] = 255;
    }
  }
  return rgba;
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

  it('snaps an isoluminant dark-blue card on a matching-luma dark desk using RGB/Lab gradients', () => {
    const width = 480;
    const height = 360;
    const trueCorners: Quad = [
      { x: 112.4, y: 94.2 },
      { x: 342.8, y: 86.5 },
      { x: 368.1, y: 232.6 },
      { x: 96.7, y: 244.8 },
    ];

    // Dark navy card (luma = 45.9) on warm charcoal desk (luma = 45.9): ~0 luma contrast!
    const cardRgb = [26, 44, 124] as const;
    const bgRgb = [56, 44, 36] as const;
    const rgba = renderSyntheticColoredCardRgba(width, height, trueCorners, cardRgb, bgRgb);
    const luma = extractLuma(rgba, width, height);

    const roughCorners: Quad = [
      { x: trueCorners[0].x + 4.2, y: trueCorners[0].y + 3.6 },
      { x: trueCorners[1].x - 4.0, y: trueCorners[1].y + 3.1 },
      { x: trueCorners[2].x - 4.5, y: trueCorners[2].y - 3.4 },
      { x: trueCorners[3].x + 3.9, y: trueCorners[3].y - 3.8 },
    ];

    // Luma-only refinement is blind on an isoluminant boundary.
    const lumaOnly = refineCardQuad(luma, width, height, roughCorners);
    expect(lumaOnly.snappedEdges).toBe(0);

    // Max-channel RGB/Lab refinement locks all 4 edges cleanly to sub-pixel precision.
    const colorRefined = refineCardQuad(rgba, width, height, roughCorners);
    expect(colorRefined.snappedEdges).toBe(4);
    expect(colorRefined.meanResidualPx).toBeLessThan(0.25);

    for (let i = 0; i < 4; i++) {
      const errPx = Math.hypot(
        colorRefined.quad[i].x - trueCorners[i].x,
        colorRefined.quad[i].y - trueCorners[i].y,
      );
      expect(errPx).toBeLessThan(0.45);
    }

    const trueCal = createCardCalibration(trueCorners)!;
    const refinedCal = createCardCalibration(colorRefined.quad)!;
    const segA = projectPoint(trueCal.mmToPx, { x: -15, y: 70 })!;
    const segB = projectPoint(trueCal.mmToPx, { x: 105, y: 70 })!;
    const measuredMm = measureSegmentMm(refinedCal, segA, segB)!;
    expect(Math.abs(measuredMm - 120) / 120).toBeLessThan(0.003);
  });

  it('snaps a crimson card on an isoluminant dark-green surface while rejecting interior stripes', () => {
    const width = 480;
    const height = 360;
    const trueCorners: Quad = [
      { x: 120.2, y: 98.4 },
      { x: 344.6, y: 95.1 },
      { x: 358.9, y: 236.7 },
      { x: 108.5, y: 241.3 },
    ];

    // Crimson red (luma = 56.4) on dark green (luma = 56.5) with a bright interior stripe.
    const cardRgb = [152, 30, 36] as const;
    const bgRgb = [34, 65, 38] as const;
    const rgba = renderSyntheticColoredCardRgba(width, height, trueCorners, cardRgb, bgRgb, true);

    const roughCorners: Quad = [
      { x: trueCorners[0].x + 2.5, y: trueCorners[0].y - 2.2 },
      { x: trueCorners[1].x - 2.4, y: trueCorners[1].y - 2.0 },
      { x: trueCorners[2].x - 2.6, y: trueCorners[2].y + 2.3 },
      { x: trueCorners[3].x + 2.3, y: trueCorners[3].y + 2.1 },
    ];

    const refined = refineCardQuad(rgba, width, height, roughCorners);
    expect(refined.snappedEdges).toBe(4);
    for (let i = 0; i < 4; i++) {
      const errPx = Math.hypot(
        refined.quad[i].x - trueCorners[i].x,
        refined.quad[i].y - trueCorners[i].y,
      );
      expect(errPx).toBeLessThan(0.6);
    }
  });

  it('centers dark-on-light and light-on-dark physical sRGB edges without gamma inward/outward bias', () => {
    const linearToSrgb255 = (lin: number): number => {
      const c = Math.max(0, Math.min(1, lin));
      const s = c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055;
      return Math.round(s * 255);
    };

    const renderOpticalSrgbCard = (
      width: number,
      height: number,
      trueCornersPx: Quad,
      cardLin: readonly [number, number, number],
      bgLin: readonly [number, number, number],
    ): Uint8ClampedArray => {
      const cardWorld: Quad = [
        { x: 0, y: 0 },
        { x: ID1_WIDTH_MM, y: 0 },
        { x: ID1_WIDTH_MM, y: ID1_HEIGHT_MM },
        { x: 0, y: ID1_HEIGHT_MM },
      ];
      const pxToMm = computeHomography(trueCornersPx, cardWorld);
      const rgba = new Uint8ClampedArray(width * height * 4);
      // Smooth optical PSF blur (sigma ~ 0.9 px) rendered in linear light, then sRGB-encoded.
      const psfSigmaMm = 0.25;
      const erfApprox = (z: number) => {
        const sign = z < 0 ? -1 : 1;
        const a = Math.abs(z);
        const t = 1 / (1 + 0.3275911 * a);
        const y =
          1 -
          (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t +
            0.254829592) *
            t) *
            Math.exp(-a * a);
        return sign * y;
      };

      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const pMm = projectPoint(pxToMm, { x, y });
          const sdf = pMm ? roundedId1SdfMm(pMm.x, pMm.y) : 10;
          const cov = 0.5 * (1 - erfApprox(sdf / (Math.SQRT2 * psfSigmaMm)));
          const idx = (y * width + x) * 4;
          rgba[idx] = linearToSrgb255(bgLin[0] * (1 - cov) + cardLin[0] * cov);
          rgba[idx + 1] = linearToSrgb255(bgLin[1] * (1 - cov) + cardLin[1] * cov);
          rgba[idx + 2] = linearToSrgb255(bgLin[2] * (1 - cov) + cardLin[2] * cov);
          rgba[idx + 3] = 255;
        }
      }
      return rgba;
    };

    const width = 560;
    const height = 420;
    const trueCorners: Quad = [
      { x: 140.4, y: 112.6 },
      { x: 398.7, y: 103.8 },
      { x: 422.5, y: 266.2 },
      { x: 126.9, y: 277.4 },
    ];
    const roughCorners: Quad = [
      { x: trueCorners[0].x + 3.5, y: trueCorners[0].y + 3.1 },
      { x: trueCorners[1].x - 3.2, y: trueCorners[1].y + 2.8 },
      { x: trueCorners[2].x - 3.8, y: trueCorners[2].y - 3.0 },
      { x: trueCorners[3].x + 3.1, y: trueCorners[3].y - 3.4 },
    ];

    const trueCal = createCardCalibration(trueCorners)!;
    const segA = projectPoint(trueCal.mmToPx, { x: -30, y: 80 })!;
    const segB = projectPoint(trueCal.mmToPx, { x: 270, y: 80 })!;
    const expectedMm = 300.0;

    const cardWidth = (q: Quad) => 0.5 * (Math.hypot(q[1].x - q[0].x, q[1].y - q[0].y) + Math.hypot(q[2].x - q[3].x, q[2].y - q[3].y));
    const cardHeight = (q: Quad) => 0.5 * (Math.hypot(q[2].x - q[1].x, q[2].y - q[1].y) + Math.hypot(q[3].x - q[0].x, q[3].y - q[0].y));

    // 1. Dark card (sRGB ~26) on bright desk (sRGB ~196): gamma space pulls edges inward ~0.25 px/edge.
    const darkOnLightRgba = renderOpticalSrgbCard(
      width,
      height,
      trueCorners,
      [0.01, 0.015, 0.025],
      [0.58, 0.55, 0.51],
    );
    const darkOnLightLuma = extractLuma(darkOnLightRgba, width, height);

    let darkRgbaQuad: Quad = trueCorners;
    for (const [idx, buf] of [darkOnLightRgba, darkOnLightLuma].entries()) {
      const res = refineCardQuad(buf, width, height, roughCorners);
      expect(res.snappedEdges).toBe(4);
      if (idx === 0) darkRgbaQuad = res.quad;
      for (let i = 0; i < 4; i++) {
        const errPx = Math.hypot(
          res.quad[i].x - trueCorners[i].x,
          res.quad[i].y - trueCorners[i].y,
        );
        expect(errPx).toBeLessThan(0.2);
      }
      const cal = createCardCalibration(res.quad)!;
      const measuredMm = measureSegmentMm(cal, segA, segB)!;
      expect(Math.abs(measuredMm - expectedMm) / expectedMm).toBeLessThan(0.0025);
    }

    // 2. Light card (sRGB ~220) on dark desk (sRGB ~28): opposite contrast polarity must also stay unbiased.
    const lightOnDarkRgba = renderOpticalSrgbCard(
      width,
      height,
      trueCorners,
      [0.58, 0.55, 0.51],
      [0.01, 0.015, 0.025],
    );
    const lightRes = refineCardQuad(lightOnDarkRgba, width, height, roughCorners);
    expect(lightRes.snappedEdges).toBe(4);
    for (let i = 0; i < 4; i++) {
      const errPx = Math.hypot(
        lightRes.quad[i].x - trueCorners[i].x,
        lightRes.quad[i].y - trueCorners[i].y,
      );
      expect(errPx).toBeLessThan(0.2);
    }
    const lightCal = createCardCalibration(lightRes.quad)!;
    const lightMeasuredMm = measureSegmentMm(lightCal, segA, segB)!;
    expect(Math.abs(lightMeasuredMm - expectedMm) / expectedMm).toBeLessThan(0.0025);

    // Opposite polarities must yield matching card dimensions (in gamma space they diverge by ~1 px).
    expect(Math.abs(cardWidth(darkRgbaQuad) - cardWidth(lightRes.quad))).toBeLessThan(0.1);
    expect(Math.abs(cardHeight(darkRgbaQuad) - cardHeight(lightRes.quad))).toBeLessThan(0.1);
  });

  it('reads registered RGBA directly without touching a deferred luma view', () => {
    const width = 480;
    const height = 360;
    const trueCorners: Quad = [
      { x: 112.4, y: 94.2 },
      { x: 342.8, y: 86.5 },
      { x: 368.1, y: 232.6 },
      { x: 96.7, y: 244.8 },
    ];
    const rgba = renderSyntheticColoredCardRgba(width, height, trueCorners, [26, 44, 124], [56, 44, 36]);
    const roughCorners: Quad = [
      { x: trueCorners[0].x + 3.5, y: trueCorners[0].y + 3.1 },
      { x: trueCorners[1].x - 3.2, y: trueCorners[1].y + 2.8 },
      { x: trueCorners[2].x - 3.8, y: trueCorners[2].y - 3.0 },
      { x: trueCorners[3].x + 3.1, y: trueCorners[3].y - 3.4 },
    ];

    const guardedLuma = new Proxy(new Float32Array(0), {
      get() {
        throw new Error('Deferred luma buffer should not be accessed when RGBA is registered');
      },
    });
    registerRgbaForLuma(guardedLuma, rgba);

    const refined = refineCardQuad(guardedLuma, width, height, roughCorners);
    const direct = refineCardQuad(rgba, width, height, roughCorners);
    expect(refined.snappedEdges).toBe(4);
    expect(refined.quad).toEqual(direct.quad);

    const expectedLuma = extractLuma(rgba, width, height);
    expect(sampleBilinear(guardedLuma, width, height, 200.4, 150.6)).toBeCloseTo(
      sampleBilinear(expectedLuma, width, height, 200.4, 150.6),
      5,
    );
  });
});
