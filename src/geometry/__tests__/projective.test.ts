import { describe, expect, it } from 'vitest';
import { ID1_ASPECT_RATIO, ID1_HEIGHT_MM, ID1_WIDTH_MM } from '../homography';
import {
  analyzeProjectiveGeometry,
  selectBestCardCandidate,
  type CandidateEvaluationInput,
} from '../projective';
import type { Point, Quad } from '../types';

function projectRect(
  widthMm: number,
  heightMm: number,
  focalPx: number,
  cx: number,
  cy: number,
  tiltXDeg: number,
  tiltYDeg: number,
  rollDeg: number,
  zDistMm: number,
): Quad {
  const rx = (tiltXDeg * Math.PI) / 180;
  const ry = (tiltYDeg * Math.PI) / 180;
  const rz = (rollDeg * Math.PI) / 180;

  const corners: Point[] = [
    { x: 0, y: 0 },
    { x: widthMm, y: 0 },
    { x: widthMm, y: heightMm },
    { x: 0, y: heightMm },
  ];

  const projected = corners.map((p) => {
    const x0 = p.x - widthMm * 0.5;
    const y0 = p.y - heightMm * 0.5;
    const x1 = x0 * Math.cos(rz) - y0 * Math.sin(rz);
    const y1 = x0 * Math.sin(rz) + y0 * Math.cos(rz);
    const y2 = y1 * Math.cos(rx);
    const z2 = y1 * Math.sin(rx);
    const x3 = x1 * Math.cos(ry) + z2 * Math.sin(ry);
    const y3 = y2;
    const z3 = -x1 * Math.sin(ry) + z2 * Math.cos(ry) + zDistMm;
    return {
      x: cx + (focalPx * x3) / z3,
      y: cy + (focalPx * y3) / z3,
    };
  });

  return [projected[0], projected[1], projected[2], projected[3]];
}

describe('projective invariants & candidate re-ranking', () => {
  it('recovers true ID-1 rectified aspect ratio, tilt, and f^2 > 0 under strong 2-point perspective', () => {
    const imgW = 1600;
    const imgH = 1200;
    const f35 = 24;
    const focalPx = (Math.hypot(imgW, imgH) * f35) / 43.266615305567875;

    const cardQuad = projectRect(
      ID1_WIDTH_MM,
      ID1_HEIGHT_MM,
      focalPx,
      imgW * 0.5,
      imgH * 0.5,
      32,
      26,
      15,
      260,
    );

    const analysis = analyzeProjectiveGeometry(cardQuad, imgW, imgH, {
      focalLengthIn35mmFilm: f35,
      isUltrawide: false,
    });

    expect(analysis.vpWellConditioned).toBe(true);
    expect(analysis.vpOrthogonalityValid).toBe(true);
    expect(analysis.vpFSquared).not.toBeNull();
    expect(analysis.vpFSquared!).toBeGreaterThan(0);
    expect(analysis.rectifiedAspectRatio).toBeCloseTo(ID1_ASPECT_RATIO, 2);
    expect(analysis.aspectRatioRelError).toBeLessThan(0.01);
    expect(analysis.axisCosError).toBeLessThan(0.02);
    expect(analysis.tiltDeg).toBeGreaterThan(35);
    expect(analysis.tiltDeg).toBeLessThan(50);
  });

  it('flags geometrically impossible non-orthogonal quads with f^2 <= 0 when well-conditioned', () => {
    const imgW = 1200;
    const imgH = 900;

    // Both opposite edge pairs converge to vanishing points on the SAME side of the image center,
    // yielding (v1 - c) . (v2 - c) > 0 => f^2 < 0 (impossible for a planar rectangle).
    const skewedQuad: Quad = [
      { x: 560, y: 420 },
      { x: 860, y: 400 },
      { x: 960, y: 610 },
      { x: 640, y: 600 },
    ];

    const analysis = analyzeProjectiveGeometry(skewedQuad, imgW, imgH, null);
    expect(analysis.vpWellConditioned).toBe(true);
    expect(analysis.vpFSquared).not.toBeNull();
    expect(analysis.vpFSquared!).toBeLessThan(0);
    expect(analysis.vpOrthogonalityValid).toBe(false);
  });

  it('does not falsely penalize near-fronto-parallel or small cards for ill-conditioned VPs', () => {
    const imgW = 1200;
    const imgH = 900;
    const smallQuad: Quad = [
      { x: 300, y: 400 },
      { x: 386, y: 401 },
      { x: 385, y: 455 },
      { x: 300, y: 454 },
    ];

    const analysis = analyzeProjectiveGeometry(smallQuad, imgW, imgH, null);
    expect(analysis.vpWellConditioned).toBe(false);
    expect(analysis.vpOrthogonalityValid).toBe(true);
    expect(analysis.aspectRatioRelError).toBeLessThan(0.05);
  });

  it('re-ranks a true ID-1 card ahead of higher-ML-score smartphone and coaster distractors', () => {
    const imgW = 1600;
    const imgH = 1200;
    const f35 = 24;
    const focalPx = (Math.hypot(imgW, imgH) * f35) / 43.266615305567875;
    const exif = { focalLengthIn35mmFilm: f35, isUltrawide: false };

    const phoneQuad = projectRect(150, 70, focalPx, imgW * 0.5, imgH * 0.5, 25, -10, 5, 380);
    const coasterQuad = projectRect(90, 90, focalPx, imgW * 0.5, imgH * 0.5, 25, -10, 5, 380);
    const cardQuad = projectRect(
      ID1_WIDTH_MM,
      ID1_HEIGHT_MM,
      focalPx,
      imgW * 0.5,
      imgH * 0.5,
      25,
      -10,
      5,
      380,
    );

    const candidates: CandidateEvaluationInput<string>[] = [
      {
        payload: 'phone',
        mlScore: 0.84,
        roughQuad: phoneQuad,
        fillRatio: 0.96,
        refined: { quad: phoneQuad, meanResidualPx: 0.14, snappedEdges: 4 },
      },
      {
        payload: 'coaster',
        mlScore: 0.79,
        roughQuad: coasterQuad,
        fillRatio: 0.96,
        refined: { quad: coasterQuad, meanResidualPx: 0.14, snappedEdges: 4 },
      },
      {
        payload: 'id1-card',
        mlScore: 0.56,
        roughQuad: cardQuad,
        fillRatio: 0.95,
        refined: { quad: cardQuad, meanResidualPx: 0.14, snappedEdges: 4 },
      },
    ];

    const best = selectBestCardCandidate(candidates, imgW, imgH, exif);
    expect(best).not.toBeNull();
    expect(best!.payload).toBe('id1-card');
  });

  it('re-ranks an orthogonal ID-1 card ahead of a higher-ML-score skewed distractor (f^2 <= 0)', () => {
    const imgW = 1200;
    const imgH = 900;
    const f35 = 26;
    const focalPx = (Math.hypot(imgW, imgH) * f35) / 43.266615305567875;

    const skewedQuad: Quad = [
      { x: 560, y: 420 },
      { x: 860, y: 400 },
      { x: 960, y: 610 },
      { x: 640, y: 600 },
    ];
    const realCard = projectRect(
      ID1_WIDTH_MM,
      ID1_HEIGHT_MM,
      focalPx,
      imgW * 0.5,
      imgH * 0.5,
      30,
      -20,
      18,
      280,
    );

    const best = selectBestCardCandidate(
      [
        {
          payload: 'skewed-distractor',
          mlScore: 0.88,
          roughQuad: skewedQuad,
          fillRatio: 0.96,
          refined: { quad: skewedQuad, meanResidualPx: 0.12, snappedEdges: 4 },
        },
        {
          payload: 'real-card',
          mlScore: 0.52,
          roughQuad: realCard,
          fillRatio: 0.95,
          refined: { quad: realCard, meanResidualPx: 0.15, snappedEdges: 4 },
        },
      ],
      imgW,
      imgH,
      { focalLengthIn35mmFilm: f35, isUltrawide: false },
    );

    expect(best).not.toBeNull();
    expect(best!.payload).toBe('real-card');
  });
});
