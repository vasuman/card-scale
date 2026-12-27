import { describe, expect, it } from 'vitest';
import { buildEdgeSnapIndex } from '../../geometry/edgeSnap';
import {
  getLoupeSnapRadiusPx,
  getLoupeTargetCanvasPoint,
  MAX_LOUPE_CORNER_SNAP_RADIUS_IMG_PX,
  MAX_LOUPE_SNAP_RADIUS_IMG_PX,
  readSnapPreference,
  resolveLoupeSnap,
  shouldApplySnap,
  shouldShowSnapToggle,
  SNAP_PREFERENCE_STORAGE_KEY,
  writeSnapPreference,
} from '../loupeSnap';

function createSharpRectIndex(width = 400, height = 300) {
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    rgba[i * 4] = 215;
    rgba[i * 4 + 1] = 210;
    rgba[i * 4 + 2] = 205;
    rgba[i * 4 + 3] = 255;
  }

  const rect = { x0: 120, y0: 80, x1: 300, y1: 220 };
  for (let y = rect.y0; y <= rect.y1; y++) {
    for (let x = rect.x0; x <= rect.x1; x++) {
      const p = (y * width + x) * 4;
      rgba[p] = 28;
      rgba[p + 1] = 32;
      rgba[p + 2] = 38;
    }
  }

  return {
    index: buildEdgeSnapIndex({ rgba, width, height }),
    rect,
    width,
    height,
  };
}

describe('loupeSnap', () => {
  describe('getLoupeSnapRadiusPx', () => {
    it('caps image-pixel capture radius to 9 px at fit zoom so corners stay <= 10.5 px', () => {
      for (const scale of [0.25, 0.4, 0.55, 1.0, 1.5]) {
        const radius = getLoupeSnapRadiusPx(scale);
        expect(radius).toBe(MAX_LOUPE_SNAP_RADIUS_IMG_PX);
        expect(radius * 1.15).toBeLessThanOrEqual(MAX_LOUPE_CORNER_SNAP_RADIUS_IMG_PX);
      }
    });

    it('shrinks below 9 image px when zoomed in beyond 14 / 9 scale', () => {
      expect(getLoupeSnapRadiusPx(2)).toBeCloseTo(7, 5);
      expect(getLoupeSnapRadiusPx(3.5)).toBeCloseTo(4, 5);
      expect(getLoupeSnapRadiusPx(7)).toBeCloseTo(2, 5);
    });

    it('guards non-positive or non-finite scales safely', () => {
      expect(getLoupeSnapRadiusPx(0)).toBe(MAX_LOUPE_SNAP_RADIUS_IMG_PX);
      expect(getLoupeSnapRadiusPx(-2)).toBe(MAX_LOUPE_SNAP_RADIUS_IMG_PX);
      expect(getLoupeSnapRadiusPx(Number.NaN)).toBe(MAX_LOUPE_SNAP_RADIUS_IMG_PX);
    });
  });

  describe('resolveLoupeSnap & Alt bypass', () => {
    it('only snaps when within the capped image-pixel radius at fit zoom', () => {
      const { index, rect, width, height } = createSharpRectIndex();
      const fitScale = 0.4; // Uncapped 14 / 0.4 = 35 image px

      // 14 image px above the top edge should NOT snap with the 9 px cap
      const farFromEdge = resolveLoupeSnap(
        index,
        { x: 210, y: rect.y0 - 14 },
        { snapEnabled: true, altKey: false, viewScale: fitScale, imageWidth: width, imageHeight: height },
      );
      expect(farFromEdge.snapped).toBe(false);
      expect(farFromEdge.kind).toBe('none');
      expect(farFromEdge.point).toEqual({ x: 210, y: rect.y0 - 14 });

      // 13 image px diagonally from top-left corner (> 10.5 px) should NOT snap
      const farFromCorner = resolveLoupeSnap(
        index,
        { x: rect.x0 - 10, y: rect.y0 - 9 },
        { snapEnabled: true, altKey: false, viewScale: fitScale, imageWidth: width, imageHeight: height },
      );
      expect(farFromCorner.snapped).toBe(false);
      expect(farFromCorner.kind).toBe('none');

      // 6 image px above the top edge SHOULD snap to the edge
      const nearEdge = resolveLoupeSnap(
        index,
        { x: 210, y: rect.y0 - 6 },
        { snapEnabled: true, altKey: false, viewScale: fitScale, imageWidth: width, imageHeight: height },
      );
      expect(nearEdge.snapped).toBe(true);
      expect(nearEdge.kind).toBe('edge');
      expect(Math.abs(nearEdge.point.y - rect.y0)).toBeLessThan(2);

      // 6 image px from the top-left corner SHOULD snap to the corner
      const nearCorner = resolveLoupeSnap(
        index,
        { x: rect.x0 - 4, y: rect.y0 - 4 },
        { snapEnabled: true, altKey: false, viewScale: fitScale, imageWidth: width, imageHeight: height },
      );
      expect(nearCorner.snapped).toBe(true);
      expect(nearCorner.kind).toBe('corner');
      expect(nearCorner.distancePx).toBeLessThanOrEqual(MAX_LOUPE_CORNER_SNAP_RADIUS_IMG_PX);
    });

    it('bypasses snapping when Alt is held without requiring snapEnabled to change', () => {
      const { index, rect, width, height } = createSharpRectIndex();
      const rawPoint = { x: rect.x0 - 4, y: rect.y0 - 4 };

      expect(shouldApplySnap(true, false)).toBe(true);
      expect(shouldApplySnap(true, true)).toBe(false);
      expect(shouldApplySnap(false, false)).toBe(false);
      expect(shouldApplySnap(false, true)).toBe(false);

      const snapped = resolveLoupeSnap(index, rawPoint, {
        snapEnabled: true,
        altKey: false,
        viewScale: 0.4,
        imageWidth: width,
        imageHeight: height,
      });
      expect(snapped.snapped).toBe(true);

      const bypassed = resolveLoupeSnap(index, rawPoint, {
        snapEnabled: true,
        altKey: true,
        viewScale: 0.4,
        imageWidth: width,
        imageHeight: height,
      });
      expect(bypassed.snapped).toBe(false);
      expect(bypassed.kind).toBe('none');
      expect(bypassed.point).toEqual(rawPoint);

      const disabled = resolveLoupeSnap(index, rawPoint, {
        snapEnabled: false,
        altKey: false,
        viewScale: 0.4,
        imageWidth: width,
        imageHeight: height,
      });
      expect(disabled.snapped).toBe(false);
      expect(disabled.kind).toBe('none');
      expect(disabled.point).toEqual(rawPoint);
    });
  });

  describe('snap preference localStorage persistence', () => {
    it('defaults to true when storage is empty or unavailable', () => {
      const backing = new Map<string, string>();
      const storage = {
        getItem: (key: string) => backing.get(key) ?? null,
        setItem: (key: string, val: string) => {
          backing.set(key, val);
        },
      };

      expect(readSnapPreference(null)).toBe(true);
      expect(readSnapPreference(storage)).toBe(true);

      writeSnapPreference(false, storage);
      expect(backing.get(SNAP_PREFERENCE_STORAGE_KEY)).toBe('false');
      expect(readSnapPreference(storage)).toBe(false);

      writeSnapPreference(true, storage);
      expect(backing.get(SNAP_PREFERENCE_STORAGE_KEY)).toBe('true');
      expect(readSnapPreference(storage)).toBe(true);
    });

    it('never throws when storage access is blocked or restricted', () => {
      const throwingStorage = {
        getItem: () => {
          throw new Error('SecurityError: storage denied');
        },
        setItem: () => {
          throw new Error('QuotaExceededError: storage blocked');
        },
      };

      expect(() => readSnapPreference(throwingStorage)).not.toThrow();
      expect(readSnapPreference(throwingStorage)).toBe(true);
      expect(() => writeSnapPreference(false, throwingStorage)).not.toThrow();
      expect(() => writeSnapPreference(false, null)).not.toThrow();
    });
  });

  describe('Points-only visibility and loupe target offset', () => {
    it('shows the Snap toggle only in Measure -> Points mode', () => {
      expect(shouldShowSnapToggle('measure', 'points')).toBe(true);
      expect(shouldShowSnapToggle('measure', 'height')).toBe(true);
      expect(shouldShowSnapToggle('measure', 'edges')).toBe(false);
      expect(shouldShowSnapToggle('card', 'points')).toBe(false);
      expect(shouldShowSnapToggle('card', 'height')).toBe(false);
      expect(shouldShowSnapToggle('card', 'edges')).toBe(false);
    });

    it('maps snapped target points to their exact offset inside the loupe canvas', () => {
      // Loupe size 136 (center 68), zoom 3.5x: +4 px X, -2 px Y -> (82, 61)
      const pt = getLoupeTargetCanvasPoint({ x: 100, y: 200 }, { x: 104, y: 198 }, 136, 3.5);
      expect(pt.x).toBeCloseTo(82, 5);
      expect(pt.y).toBeCloseTo(61, 5);

      const centered = getLoupeTargetCanvasPoint({ x: 100, y: 200 }, null, 136, 3.5);
      expect(centered).toEqual({ x: 68, y: 68 });
    });
  });
});
