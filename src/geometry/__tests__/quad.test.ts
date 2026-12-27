import { describe, expect, it } from 'vitest';
import { distance } from '../homography';
import { convexHull, extractQuadFromMask, minAreaRect } from '../quad';
import type { Point } from '../types';

describe('quad extraction & rotating calipers', () => {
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
});
