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

  it('extends rounded-corner fillets to outer virtual corners for both Snap and Auto-edge', () => {
    // Use >640px image so work-space downscaling and invScale are also exercised.
    const w = 960;
    const h = 720;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      rgba[i * 4] = 200;
      rgba[i * 4 + 1] = 192;
      rgba[i * 4 + 2] = 182;
      rgba[i * 4 + 3] = 255;
    }

    // Rounded-corner laptop-like rectangle: 360 x 240 px with R = 22 px fillets
    // (exceeds the old 10 * invScale = 15 px cap while staying proportional to edge length).
    const rect = { x0: 260, y0: 190, x1: 620, y1: 430 };
    const radius = 22;
    const cx = 0.5 * (rect.x0 + rect.x1);
    const cy = 0.5 * (rect.y0 + rect.y1);
    const hx = 0.5 * (rect.x1 - rect.x0) - radius;
    const hy = 0.5 * (rect.y1 - rect.y0) - radius;

    for (let y = rect.y0 - 2; y <= rect.y1 + 2; y++) {
      for (let x = rect.x0 - 2; x <= rect.x1 + 2; x++) {
        const qx = Math.abs(x - cx) - hx;
        const qy = Math.abs(y - cy) - hy;
        const sdf = Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0) - radius;
        const cov = Math.max(0, Math.min(1, 0.5 - sdf));
        if (cov > 0) {
          const p = (y * w + x) * 4;
          rgba[p] = Math.round(200 * (1 - cov) + 34 * cov);
          rgba[p + 1] = Math.round(192 * (1 - cov) + 38 * cov);
          rgba[p + 2] = Math.round(182 * (1 - cov) + 46 * cov);
        }
      }
    }

    const index = buildEdgeSnapIndex({ rgba, width: w, height: h });

    // Points + Snap should lock cleanly onto all 4 outer virtual corners rather than fillet blobs.
    const virtualCorners = [
      { x: rect.x0, y: rect.y0 },
      { x: rect.x1, y: rect.y0 },
      { x: rect.x1, y: rect.y1 },
      { x: rect.x0, y: rect.y1 },
    ];
    for (const vc of virtualCorners) {
      const snapped = snapImagePoint(index, { x: vc.x + 5, y: vc.y + 4 }, 18);
      expect(snapped.snapped).toBe(true);
      expect(snapped.kind).toBe('corner');
      expect(Math.hypot(snapped.point.x - vc.x, snapped.point.y - vc.y)).toBeLessThan(2.5);
    }

    // Auto-edge on the bottom straight edge should extend across both R=22 fillets to full 360 px width.
    const bottomEdge = findNearestAutoEdge(index, { x: cx, y: rect.y1 + 4 }, 24);
    expect(bottomEdge).not.toBeNull();
    expect(bottomEdge!.lengthPx).toBeGreaterThan(355);
    expect(bottomEdge!.lengthPx).toBeLessThan(365);

    const leftEnd = bottomEdge!.a.x < bottomEdge!.b.x ? bottomEdge!.a : bottomEdge!.b;
    const rightEnd = bottomEdge!.a.x < bottomEdge!.b.x ? bottomEdge!.b : bottomEdge!.a;
    expect(Math.hypot(leftEnd.x - rect.x0, leftEnd.y - rect.y1)).toBeLessThan(2.5);
    expect(Math.hypot(rightEnd.x - rect.x1, rightEnd.y - rect.y1)).toBeLessThan(2.5);
  });

  it('guards against spurious virtual corners and Auto-edge bridging across empty gaps between separate objects', () => {
    const w = 600;
    const h = 440;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      rgba[i * 4] = 205;
      rgba[i * 4 + 1] = 198;
      rgba[i * 4 + 2] = 188;
      rgba[i * 4 + 3] = 255;
    }

    // Object A on the left (bottom edge ends at x=250, y=300)
    const objA = { x0: 80, y0: 150, x1: 250, y1: 300 };
    // Object B shifted across a 22 px empty gap (left edge starts at x=272, y=130..278)
    // Their extended lines would cross in empty desk at (272, 300), 22 px past each endpoint.
    const objB = { x0: 272, y0: 130, x1: 450, y1: 278 };

    for (const r of [objA, objB]) {
      for (let y = r.y0; y <= r.y1; y++) {
        for (let x = r.x0; x <= r.x1; x++) {
          const p = (y * w + x) * 4;
          rgba[p] = 30;
          rgba[p + 1] = 34;
          rgba[p + 2] = 40;
        }
      }
    }

    const index = buildEdgeSnapIndex({ rgba, width: w, height: h });

    // No spurious virtual corner should exist at the empty-space intersection (272, 300)
    const emptyCross = snapImagePoint(index, { x: 272, y: 300 }, 10);
    expect(emptyCross.kind).not.toBe('corner');

    // Auto-edge on Object A's bottom edge must stay at ~170 px and never bridge across to x=272
    const edgeA = findNearestAutoEdge(index, { x: 165, y: objA.y1 + 3 }, 20);
    expect(edgeA).not.toBeNull();
    expect(edgeA!.lengthPx).toBeGreaterThan(164);
    expect(edgeA!.lengthPx).toBeLessThan(176);
    const maxX = Math.max(edgeA!.a.x, edgeA!.b.x);
    expect(Math.abs(maxX - objA.x1)).toBeLessThan(3.0);
  });

  it('scales working resolution up to 1024 px while preserving rounded-corner virtual intersections on high-res photos', () => {
    const w = 1600;
    const h = 1200;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      rgba[i * 4] = 202;
      rgba[i * 4 + 1] = 194;
      rgba[i * 4 + 2] = 184;
      rgba[i * 4 + 3] = 255;
    }

    const rect = { x0: 420, y0: 300, x1: 1120, y1: 760 };
    const radius = 36;
    const cx = 0.5 * (rect.x0 + rect.x1);
    const cy = 0.5 * (rect.y0 + rect.y1);
    const hx = 0.5 * (rect.x1 - rect.x0) - radius;
    const hy = 0.5 * (rect.y1 - rect.y0) - radius;

    for (let y = rect.y0 - 2; y <= rect.y1 + 2; y++) {
      for (let x = rect.x0 - 2; x <= rect.x1 + 2; x++) {
        const qx = Math.abs(x - cx) - hx;
        const qy = Math.abs(y - cy) - hy;
        const sdf =
          Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0) - radius;
        const cov = Math.max(0, Math.min(1, 0.5 - sdf));
        if (cov > 0) {
          const p = (y * w + x) * 4;
          rgba[p] = Math.round(202 * (1 - cov) + 32 * cov);
          rgba[p + 1] = Math.round(194 * (1 - cov) + 36 * cov);
          rgba[p + 2] = Math.round(184 * (1 - cov) + 44 * cov);
        }
      }
    }

    const index = buildEdgeSnapIndex({ rgba, width: w, height: h });
    expect(index.workW).toBe(1024);
    expect(index.workH).toBe(768);

    const virtualCorners = [
      { x: rect.x0, y: rect.y0 },
      { x: rect.x1, y: rect.y0 },
      { x: rect.x1, y: rect.y1 },
      { x: rect.x0, y: rect.y1 },
    ];
    for (const vc of virtualCorners) {
      const snapped = snapImagePoint(index, { x: vc.x + 6, y: vc.y + 5 }, 24);
      expect(snapped.snapped).toBe(true);
      expect(snapped.kind).toBe('corner');
      expect(Math.hypot(snapped.point.x - vc.x, snapped.point.y - vc.y)).toBeLessThan(2.5);
    }

    const bottomEdge = findNearestAutoEdge(index, { x: cx, y: rect.y1 + 5 }, 30);
    expect(bottomEdge).not.toBeNull();
    expect(bottomEdge!.lengthPx).toBeGreaterThan(694);
    expect(bottomEdge!.lengthPx).toBeLessThan(706);
  });

  it('captures moderate-contrast curved edge ridges down to 0.65 * edgeThresh without false snaps in flat regions', () => {
    const w = 320;
    const h = 240;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      rgba[i * 4] = 200;
      rgba[i * 4 + 1] = 196;
      rgba[i * 4 + 2] = 190;
      rgba[i * 4 + 3] = 255;
    }

    // High-contrast anchor box on the left sets a solid adaptive edgeThresh
    for (let y = 40; y <= 180; y++) {
      for (let x = 25; x <= 115; x++) {
        const p = (y * w + x) * 4;
        rgba[p] = 25;
        rgba[p + 1] = 28;
        rgba[p + 2] = 34;
      }
    }

    // Moderate-contrast circle on the right (curved boundary hits the NMS ridge fallback path)
    const cx = 225;
    const cy = 120;
    const rad = 44;
    for (let y = 60; y <= 180; y++) {
      for (let x = 165; x <= 285; x++) {
        if (Math.hypot(x - cx, y - cy) <= rad) {
          const p = (y * w + x) * 4;
          rgba[p] = 168;
          rgba[p + 1] = 164;
          rgba[p + 2] = 158;
        }
      }
    }

    const index = buildEdgeSnapIndex({ rgba, width: w, height: h });
    const nearRim = snapImagePoint(index, { x: cx + rad + 6, y: cy }, 12);
    expect(nearRim.snapped).toBe(true);
    expect(nearRim.kind).toBe('edge');
    expect(Math.abs(nearRim.point.x - (cx + rad))).toBeLessThan(2.5);

    const flatRegion = snapImagePoint(index, { x: cx, y: cy }, 12);
    expect(flatRegion.snapped).toBe(false);
    expect(flatRegion.kind).toBe('none');
  });

  it('honors per-target snap filters for corners-only, edges-only, and all-off', () => {
    const { rgba, objectRect } = createSyntheticDeskScene(520, 420);
    const index = buildEdgeSnapIndex({ rgba, width: 520, height: 420 });

    // Point near top-left corner along the top edge: normally pulls into the corner
    const nearCornerOnEdge = { x: objectRect.x0 + 6, y: objectRect.y0 - 3 };
    const both = snapImagePoint(index, nearCornerOnEdge, 14, { corners: true, edges: true });
    expect(both.snapped).toBe(true);
    expect(both.kind).toBe('corner');

    // Disabling Corners lets the point glide and snap cleanly onto the Edge without pulling to the corner
    const edgesOnly = snapImagePoint(index, nearCornerOnEdge, 14, { corners: false, edges: true });
    expect(edgesOnly.snapped).toBe(true);
    expect(edgesOnly.kind).toBe('edge');
    expect(Math.abs(edgesOnly.point.y - objectRect.y0)).toBeLessThan(2.0);
    expect(Math.abs(edgesOnly.point.x - nearCornerOnEdge.x)).toBeLessThan(2.0);

    // Disabling Edges snaps only to Corners and ignores the middle of an edge
    const midTopEdge = { x: 330, y: objectRect.y0 - 4 };
    const cornersOnlyMid = snapImagePoint(index, midTopEdge, 14, { corners: true, edges: false });
    expect(cornersOnlyMid.snapped).toBe(false);
    expect(cornersOnlyMid.kind).toBe('none');
    expect(cornersOnlyMid.point).toEqual(midTopEdge);

    const cornersOnlyCorner = snapImagePoint(index, nearCornerOnEdge, 14, {
      corners: true,
      edges: false,
    });
    expect(cornersOnlyCorner.snapped).toBe(true);
    expect(cornersOnlyCorner.kind).toBe('corner');
    expect(
      Math.hypot(cornersOnlyCorner.point.x - objectRect.x0, cornersOnlyCorner.point.y - objectRect.y0),
    ).toBeLessThan(2.5);

    // Disabling both disables snapping completely
    const allOff = snapImagePoint(index, nearCornerOnEdge, 14, { corners: false, edges: false });
    expect(allOff.snapped).toBe(false);
    expect(allOff.kind).toBe('none');
    expect(allOff.point).toEqual(nearCornerOnEdge);
  });
});
