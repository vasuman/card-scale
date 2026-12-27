import { describe, expect, it } from 'vitest';
import {
  computeHomography,
  distance,
  ID1_CORNER_RADIUS_MM,
  ID1_HEIGHT_MM,
  ID1_WIDTH_MM,
  orderCornersLongEdgeFirst,
  projectPoint,
} from '../homography';
import { convexHull, extractQuadFromMask, fitOrientationGroupedQuad, minAreaRect } from '../quad';
import type { Point, Quad } from '../types';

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

describe('quad extraction, orientation-grouped trapezoid & rotating calipers', () => {
  it('computes convex hull and minimum-area bounding rectangle for a rotated rectangle', () => {
    const cx = 140;
    const cy = 110;
    const halfW = 85.6;
    const halfH = 53.98;
    const angle = (31 * Math.PI) / 180;
    const cos = Math.cos(angle);
    const sin = Math.sin(angle);

    const points: Point[] = [];
    for (let ix = -10; ix <= 10; ix++) {
      for (let iy = -10; iy <= 10; iy++) {
        const lx = (ix / 10) * halfW;
        const ly = (iy / 10) * halfH;
        points.push({
          x: cx + lx * cos - ly * sin,
          y: cy + lx * sin + ly * cos,
        });
      }
    }

    const hull = convexHull(points);
    expect(hull.length).toBe(4);

    const rect = minAreaRect(hull);
    expect(rect).not.toBeNull();
    expect(rect!.area).toBeCloseTo(2 * halfW * (2 * halfH), 3);
  });

  it('extracts the primary rotated card mask while ignoring isolated noise specks', () => {
    const w = 220;
    const h = 180;
    const mask = new Uint8Array(w * h);

    const cx = 110;
    const cy = 90;
    const halfW = 55;
    const halfH = 34.7;
    const angle = (-22 * Math.PI) / 180;
    const cos = Math.cos(angle);
    const sin = Math.sin(angle);

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const dx = x - cx;
        const dy = y - cy;
        const lx = dx * cos + dy * sin;
        const ly = -dx * sin + dy * cos;
        if (Math.abs(lx) <= halfW && Math.abs(ly) <= halfH) {
          mask[y * w + x] = 1;
        }
      }
    }

    // Add isolated noise specks outside the card.
    mask[4 * w + 5] = 1;
    mask[4 * w + 6] = 1;
    mask[170 * w + 210] = 1;

    const extracted = extractQuadFromMask(mask, w, h, 20, 30, 1);
    expect(extracted).not.toBeNull();
    expect(extracted!.fillRatio).toBeGreaterThan(0.95);

    const longEdge = distance(extracted!.quad[0], extracted!.quad[1]);
    const shortEdge = distance(extracted!.quad[1], extracted!.quad[2]);
    expect(longEdge).toBeCloseTo(2 * halfW, 0);
    expect(shortEdge).toBeCloseTo(2 * halfH, 0);
  });

  it('initializes strongly foreshortened rounded-corner trapezoids far better than minAreaRect', () => {
    const w = 320;
    const h = 240;
    const mask = new Uint8Array(w * h);

    // Strongly foreshortened keystone trapezoid (far top edge ~40% shorter than near bottom edge).
    const trueCorners = orderCornersLongEdgeFirst([
      { x: 96, y: 54 },
      { x: 224, y: 62 },
      { x: 278, y: 186 },
      { x: 42, y: 174 },
    ]);

    const cardWorld: Quad = [
      { x: 0, y: 0 },
      { x: ID1_WIDTH_MM, y: 0 },
      { x: ID1_WIDTH_MM, y: ID1_HEIGHT_MM },
      { x: 0, y: ID1_HEIGHT_MM },
    ];
    const pxToMm = computeHomography(trueCorners, cardWorld);

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const pMm = projectPoint(pxToMm, { x, y });
        if (pMm && roundedId1SdfMm(pMm.x, pMm.y) <= 0) {
          mask[y * w + x] = 1;
        }
      }
    }

    const extracted = extractQuadFromMask(mask, w, h, 0, 0, 1);
    expect(extracted).not.toBeNull();
    expect(extracted!.fillRatio).toBeGreaterThan(0.94);

    // Verify all 4 trapezoid corners sit within < 1.5 px of the true sharp virtual corners.
    const maxTrapCornerErr = Math.max(
      ...trueCorners.map((c, i) => distance(c, extracted!.quad[i])),
    );
    expect(maxTrapCornerErr).toBeLessThan(1.5);

    // Confirm minAreaRect on the same mask suffers large keystone error (> 15 px).
    const boundaryPts: Point[] = [];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (mask[y * w + x]) boundaryPts.push({ x, y });
      }
    }
    const rect = minAreaRect(convexHull(boundaryPts))!;
    const rectOrdered = orderCornersLongEdgeFirst(rect.corners);
    const maxRectCornerErr = Math.max(
      ...trueCorners.map((c, i) => distance(c, rectOrdered[i])),
    );
    expect(maxRectCornerErr).toBeGreaterThan(15);
    expect(maxTrapCornerErr).toBeLessThan(maxRectCornerErr * 0.15);
  });

  it('resists localized boundary bumps when fitting an orientation-grouped trapezoid', () => {
    const w = 260;
    const h = 200;
    const mask = new Uint8Array(w * h);

    const trueCorners = orderCornersLongEdgeFirst([
      { x: 64, y: 46 },
      { x: 186, y: 40 },
      { x: 214, y: 152 },
      { x: 38, y: 160 },
    ]);
    const cardWorld: Quad = [
      { x: 0, y: 0 },
      { x: ID1_WIDTH_MM, y: 0 },
      { x: ID1_WIDTH_MM, y: ID1_HEIGHT_MM },
      { x: 0, y: ID1_HEIGHT_MM },
    ];
    const pxToMm = computeHomography(trueCorners, cardWorld);

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const pMm = projectPoint(pxToMm, { x, y });
        if (pMm && roundedId1SdfMm(pMm.x, pMm.y) <= 0) {
          mask[y * w + x] = 1;
        }
      }
    }

    // Add a small 3x3 mask protrusion on the top edge that pushes the convex hull outward.
    for (let dy = -3; dy <= 0; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const x = 125 + dx;
        const y = 42 + dy;
        mask[y * w + x] = 1;
      }
    }

    const extracted = extractQuadFromMask(mask, w, h, 0, 0, 1);
    expect(extracted).not.toBeNull();
    const maxErr = Math.max(...trueCorners.map((c, i) => distance(c, extracted!.quad[i])));
    expect(maxErr).toBeLessThan(2.0);
  });

  it('returns null from fitOrientationGroupedQuad on degenerate < 4 vertex hulls', () => {
    expect(
      fitOrientationGroupedQuad([
        { x: 0, y: 0 },
        { x: 10, y: 0 },
        { x: 5, y: 10 },
      ]),
    ).toBeNull();
  });
});
