import { describe, expect, it } from 'vitest';
import {
  buildEdgeSnapIndex,
  findNearestAutoEdge,
  getObjectEdgeLines,
  snapImagePoint,
} from '../edgeSnap';
import type { Quad } from '../types';

function createSyntheticDeskScene(width: number, height: number): {
  rgba: Uint8ClampedArray;
  cardQuad: Quad;
  objectRect: { x0: number; y0: number; x1: number; y1: number };
} {
  const rgba = new Uint8ClampedArray(width * height * 4);
  // Warm neutral desk background
  for (let i = 0; i < width * height; i++) {
    rgba[i * 4] = 195;
    rgba[i * 4 + 1] = 186;
    rgba[i * 4 + 2] = 175;
    rgba[i * 4 + 3] = 255;
  }

  // Reference card in bottom-left
  const card = { x0: 60, y0: 280, x1: 160, y1: 343 };
  for (let y = card.y0; y <= card.y1; y++) {
    for (let x = card.x0; x <= card.x1; x++) {
      const p = (y * width + x) * 4;
      rgba[p] = 35;
      rgba[p + 1] = 48;
      rgba[p + 2] = 70;
    }
  }

  // Target flat object (e.g. notebook) in upper-right with crisp straight edges and corners
  const objectRect = { x0: 220, y0: 80, x1: 440, y1: 230 };
  for (let y = objectRect.y0; y <= objectRect.y1; y++) {
    for (let x = objectRect.x0; x <= objectRect.x1; x++) {
      const p = (y * width + x) * 4;
      rgba[p] = 32;
      rgba[p + 1] = 36;
      rgba[p + 2] = 42;
    }
  }

  const cardQuad: Quad = [
    { x: card.x0, y: card.y0 },
    { x: card.x1, y: card.y0 },
    { x: card.x1, y: card.y1 },
    { x: card.x1, y: card.y1 },
  ];
  cardQuad[3] = { x: card.x0, y: card.y1 };

  return { rgba, cardQuad, objectRect };
}

describe('edgeSnap (magnetic corner/edge snap & auto-edge)', () => {
  it('magnetically snaps to nearby corners with priority over edges', () => {
    const { rgba, objectRect } = createSyntheticDeskScene(520, 420);
    const index = buildEdgeSnapIndex({ rgba, width: 520, height: 420 });

    // Approach within 7 px of the object's top-left corner (220, 80)
    const snapped = snapImagePoint(index, { x: objectRect.x0 + 6, y: objectRect.y0 - 5 }, 16);
    expect(snapped.snapped).toBe(true);
    expect(snapped.kind).toBe('corner');
    expect(Math.hypot(snapped.point.x - objectRect.x0, snapped.point.y - objectRect.y0)).toBeLessThan(2.5);
  });

  it('magnetically snaps to crisp edges away from corners and breaks away outside radius', () => {
    const { rgba, objectRect } = createSyntheticDeskScene(520, 420);
    const index = buildEdgeSnapIndex({ rgba, width: 520, height: 420 });

    // Approach the middle of the top edge (x = 330, y = 80) from 6 px above
    const onEdge = snapImagePoint(index, { x: 330, y: objectRect.y0 - 6 }, 14);
    expect(onEdge.snapped).toBe(true);
    expect(onEdge.kind).toBe('edge');
    expect(Math.abs(onEdge.point.y - objectRect.y0)).toBeLessThan(2.0);

    // Far away in empty desk background -> smooth breakaway (no snap)
    const emptyDesk = snapImagePoint(index, { x: 40, y: 40 }, 14);
    expect(emptyDesk.snapped).toBe(false);
    expect(emptyDesk.kind).toBe('none');
    expect(emptyDesk.point).toEqual({ x: 40, y: 40 });
  });

  it('detects prominent straight object edges for one-tap auto-edge while filtering out the reference card', () => {
    const { rgba, cardQuad, objectRect } = createSyntheticDeskScene(520, 420);
    const index = buildEdgeSnapIndex({ rgba, width: 520, height: 420 });

    const objectLines = getObjectEdgeLines(index, cardQuad);
    expect(objectLines.length).toBeGreaterThanOrEqual(4);

    // Tapping near the object's top edge (length = 220 px) returns the full straight edge
    const hit = findNearestAutoEdge(index, { x: 330, y: objectRect.y0 + 5 }, 22, cardQuad);
    expect(hit).not.toBeNull();
    expect(hit!.lengthPx).toBeGreaterThan(205);
    expect(hit!.lengthPx).toBeLessThan(230);

    // Tapping on the reference card itself is filtered out
    const cardHit = findNearestAutoEdge(index, { x: 110, y: 280 }, 18, cardQuad);
    expect(cardHit).toBeNull();
  });

  it('detects isoluminant color edges via max-channel RGB gradients', () => {
    const w = 240;
    const h = 200;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const p = (y * w + x) * 4;
        if (x < 120) {
          // Red-tinted side (~luma 100)
          rgba[p] = 190;
          rgba[p + 1] = 75;
          rgba[p + 2] = 75;
        } else {
          // Blue-tinted side (~luma 100, virtually identical grayscale luma!)
          rgba[p] = 75;
          rgba[p + 1] = 95;
          rgba[p + 2] = 220;
        }
        rgba[p + 3] = 255;
      }
    }

    const index = buildEdgeSnapIndex({ rgba, width: w, height: h });
    const snapped = snapImagePoint(index, { x: 125, y: 100 }, 12);
    expect(snapped.snapped).toBe(true);
    expect(Math.abs(snapped.point.x - 120)).toBeLessThan(2.0);
  });
});
