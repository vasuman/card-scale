import { describe, expect, it } from 'vitest';
import { buildEdgeSnapIndex } from '../../geometry/edgeSnap';
import {
  DEFAULT_SNAP_SETTINGS,
  getLoupeSnapRadiusPx,
  getLoupeTargetCanvasPoint,
  getSnapPillState,
  isSnapActive,
  MAX_LOUPE_CORNER_SNAP_RADIUS_IMG_PX,
  MAX_LOUPE_SNAP_RADIUS_IMG_PX,
  readSnapPreference,
  readSnapSettings,
  resolveLoupeSnap,
  shouldApplySnap,
  shouldShowSnapToggle,
  SNAP_PREFERENCE_STORAGE_KEY,
  SNAP_SETTINGS_STORAGE_KEY,
  toggleSnapMaster,
  toggleSnapTarget,
  writeSnapPreference,
  writeSnapSettings,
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
    it('caps image-pixel capture radius to 12 px at fit zoom so corners stay <= 14.5 px', () => {
      for (const scale of [0.25, 0.4, 0.55, 1.0, 1.5]) {
        const radius = getLoupeSnapRadiusPx(scale);
        expect(radius).toBe(MAX_LOUPE_SNAP_RADIUS_IMG_PX);
        expect(radius * 1.2).toBeLessThanOrEqual(MAX_LOUPE_CORNER_SNAP_RADIUS_IMG_PX);
      }
    });

    it('shrinks below 12 image px when zoomed in beyond 18 / 12 scale', () => {
      expect(getLoupeSnapRadiusPx(2)).toBeCloseTo(9, 5);
      expect(getLoupeSnapRadiusPx(3)).toBeCloseTo(6, 5);
      expect(getLoupeSnapRadiusPx(6)).toBeCloseTo(3, 5);
    });

    it('guards non-positive or non-finite scales safely', () => {
      expect(getLoupeSnapRadiusPx(0)).toBe(MAX_LOUPE_SNAP_RADIUS_IMG_PX);
      expect(getLoupeSnapRadiusPx(-2)).toBe(MAX_LOUPE_SNAP_RADIUS_IMG_PX);
      expect(getLoupeSnapRadiusPx(Number.NaN)).toBe(MAX_LOUPE_SNAP_RADIUS_IMG_PX);
    });
  });

  describe('resolveLoupeSnap & Alt bypass', () => {
    it('snaps decisively within the 12 px edge / 14.5 px corner cap and releases cleanly outside', () => {
      const { index, rect, width, height } = createSharpRectIndex();
      const fitScale = 0.4; // Uncapped 18 / 0.4 = 45 image px

      // 17 image px above the top edge should NOT snap with the 12 px cap
      const farFromEdge = resolveLoupeSnap(
        index,
        { x: 210, y: rect.y0 - 17 },
        { snapEnabled: true, altKey: false, viewScale: fitScale, imageWidth: width, imageHeight: height },
      );
      expect(farFromEdge.snapped).toBe(false);
      expect(farFromEdge.kind).toBe('none');
      expect(farFromEdge.point).toEqual({ x: 210, y: rect.y0 - 17 });

      // ~18.4 image px diagonally from top-left corner (> 14.5 px) should NOT snap
      const farFromCorner = resolveLoupeSnap(
        index,
        { x: rect.x0 - 13, y: rect.y0 - 13 },
        { snapEnabled: true, altKey: false, viewScale: fitScale, imageWidth: width, imageHeight: height },
      );
      expect(farFromCorner.snapped).toBe(false);
      expect(farFromCorner.kind).toBe('none');

      // 10 image px above the top edge SHOULD snap decisively to the edge
      const nearEdge = resolveLoupeSnap(
        index,
        { x: 210, y: rect.y0 - 10 },
        { snapEnabled: true, altKey: false, viewScale: fitScale, imageWidth: width, imageHeight: height },
      );
      expect(nearEdge.snapped).toBe(true);
      expect(nearEdge.kind).toBe('edge');
      expect(Math.abs(nearEdge.point.y - rect.y0)).toBeLessThan(2);

      // ~11.3 image px diagonally from the top-left corner SHOULD snap to the corner
      const nearCorner = resolveLoupeSnap(
        index,
        { x: rect.x0 - 8, y: rect.y0 - 8 },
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
      expect(shouldShowSnapToggle('measure', 'edges')).toBe(false);
      expect(shouldShowSnapToggle('card', 'points')).toBe(false);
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

  describe('per-target snap filtering, master toggling, and settings persistence', () => {
    it('filters resolveLoupeSnap by snapTargets (edges-only, corners-only, all-off)', () => {
      const { index, rect, width, height } = createSharpRectIndex();
      const nearCornerOnEdge = { x: rect.x0 + 6, y: rect.y0 - 3 };
      const midTopEdge = { x: 210, y: rect.y0 - 4 };

      const edgesOnly = resolveLoupeSnap(index, nearCornerOnEdge, {
        snapEnabled: true,
        snapTargets: { corners: false, edges: true },
        altKey: false,
        viewScale: 0.4,
        imageWidth: width,
        imageHeight: height,
      });
      expect(edgesOnly.snapped).toBe(true);
      expect(edgesOnly.kind).toBe('edge');
      expect(Math.abs(edgesOnly.point.x - nearCornerOnEdge.x)).toBeLessThan(2);

      const cornersOnlyMid = resolveLoupeSnap(index, midTopEdge, {
        snapEnabled: true,
        snapTargets: { corners: true, edges: false },
        altKey: false,
        viewScale: 0.4,
        imageWidth: width,
        imageHeight: height,
      });
      expect(cornersOnlyMid.snapped).toBe(false);
      expect(cornersOnlyMid.kind).toBe('none');

      const cornersOnlyCorner = resolveLoupeSnap(index, nearCornerOnEdge, {
        snapEnabled: true,
        snapTargets: { corners: true, edges: false },
        altKey: false,
        viewScale: 0.4,
        imageWidth: width,
        imageHeight: height,
      });
      expect(cornersOnlyCorner.snapped).toBe(true);
      expect(cornersOnlyCorner.kind).toBe('corner');

      const allTargetsOff = resolveLoupeSnap(index, nearCornerOnEdge, {
        snapEnabled: true,
        snapTargets: { corners: false, edges: false },
        altKey: false,
        viewScale: 0.4,
        imageWidth: width,
        imageHeight: height,
      });
      expect(allTargetsOff.snapped).toBe(false);
      expect(allTargetsOff.kind).toBe('none');
    });

    it('preserves chosen subset across master off/on and reflects pill state accurately', () => {
      const start = {
        enabled: DEFAULT_SNAP_SETTINGS.enabled,
        targets: { ...DEFAULT_SNAP_SETTINGS.targets },
      };
      expect(getSnapPillState(start)).toMatchObject({
        active: true,
        partial: false,
        label: 'Snap on',
      });

      const edgesOnly = toggleSnapTarget(start, 'corners');
      expect(edgesOnly).toEqual({ enabled: true, targets: { corners: false, edges: true } });
      expect(getSnapPillState(edgesOnly)).toMatchObject({
        active: true,
        partial: true,
        label: 'Edges',
      });

      // Turning master off preserves the Edges-only subset
      const masterOff = toggleSnapMaster(edgesOnly);
      expect(masterOff).toEqual({ enabled: false, targets: { corners: false, edges: true } });
      expect(isSnapActive(masterOff)).toBe(false);
      expect(getSnapPillState(masterOff)).toMatchObject({
        active: false,
        partial: false,
        label: 'Snap off',
      });

      // Turning master back on restores Edges-only without resetting to both
      const masterRestored = toggleSnapMaster(masterOff);
      expect(masterRestored).toEqual({ enabled: true, targets: { corners: false, edges: true } });
      expect(getSnapPillState(masterRestored).label).toBe('Edges');

      // Turning off the last remaining target disables snap; toggling master back on re-enables both
      const noneOn = toggleSnapTarget(masterRestored, 'edges');
      expect(noneOn).toEqual({ enabled: false, targets: { corners: false, edges: false } });
      expect(isSnapActive(noneOn)).toBe(false);

      const reEnabledAll = toggleSnapMaster(noneOn);
      expect(reEnabledAll).toEqual({ enabled: true, targets: { corners: true, edges: true } });

      // Turning on a single target from master-off activates snapping for that target
      const cornersOnly = toggleSnapTarget(noneOn, 'corners');
      expect(cornersOnly).toEqual({ enabled: true, targets: { corners: true, edges: false } });
      expect(getSnapPillState(cornersOnly)).toMatchObject({
        active: true,
        partial: true,
        label: 'Corners',
      });
    });

    it('persists snap settings in localStorage and migrates legacy boolean preference', () => {
      const backing = new Map<string, string>();
      const storage = {
        getItem: (key: string) => backing.get(key) ?? null,
        setItem: (key: string, val: string) => {
          backing.set(key, val);
        },
      };

      // Legacy false boolean migrates cleanly to enabled: false with default targets
      backing.set(SNAP_PREFERENCE_STORAGE_KEY, 'false');
      expect(readSnapSettings(storage)).toEqual({
        enabled: false,
        targets: { corners: true, edges: true },
      });

      const custom = { enabled: true, targets: { corners: false, edges: true } };
      writeSnapSettings(custom, storage);
      expect(backing.get(SNAP_SETTINGS_STORAGE_KEY)).toBe(JSON.stringify(custom));
      expect(backing.get(SNAP_PREFERENCE_STORAGE_KEY)).toBe('true');
      expect(readSnapSettings(storage)).toEqual(custom);

      // Malformed JSON falls back cleanly to default settings
      backing.set(SNAP_SETTINGS_STORAGE_KEY, '{not-valid-json');
      expect(readSnapSettings(storage)).toEqual({
        enabled: true,
        targets: { corners: true, edges: true },
      });
    });
  });
});
