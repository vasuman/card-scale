import { snapImagePoint, type EdgeSnapIndex, type SnapResult } from '../geometry/edgeSnap';
import type { Point } from '../geometry/types';

export const SNAP_RADIUS_CSS_PX = 14;
export const MAX_LOUPE_SNAP_RADIUS_IMG_PX = 9;
export const MAX_LOUPE_CORNER_SNAP_RADIUS_IMG_PX = 10.5;
export const SNAP_PREFERENCE_STORAGE_KEY = 'card-scale:snap-enabled';

export type WorkspaceMode = 'card' | 'measure';
export type MeasureTool = 'points' | 'edges' | 'height';

type StorageReader = Pick<Storage, 'getItem'>;
type StorageWriter = Pick<Storage, 'setItem'>;

function clampPoint(p: Point, width: number, height: number): Point {
  return {
    x: Math.max(0, Math.min(width, p.x)),
    y: Math.max(0, Math.min(height, p.y)),
  };
}

export function readSnapPreference(storage?: StorageReader | null): boolean {
  try {
    const target =
      storage !== undefined
        ? storage
        : typeof window !== 'undefined'
          ? window.localStorage
          : null;
    if (!target) return true;
    const raw = target.getItem(SNAP_PREFERENCE_STORAGE_KEY);
    if (raw === 'false' || raw === '0') return false;
    if (raw === 'true' || raw === '1') return true;
    return true;
  } catch {
    return true;
  }
}

export function writeSnapPreference(enabled: boolean, storage?: StorageWriter | null): void {
  try {
    const target =
      storage !== undefined
        ? storage
        : typeof window !== 'undefined'
          ? window.localStorage
          : null;
    if (!target) return;
    target.setItem(SNAP_PREFERENCE_STORAGE_KEY, enabled ? 'true' : 'false');
  } catch {
    // Ignore storage errors in restricted or private browsing contexts.
  }
}

export function shouldShowSnapToggle(mode: WorkspaceMode, measureTool: MeasureTool): boolean {
  return mode === 'measure' && (measureTool === 'points' || measureTool === 'height');
}

export function shouldApplySnap(snapEnabled: boolean, altKey: boolean): boolean {
  return snapEnabled && !altKey;
}

export function getLoupeSnapRadiusPx(viewScale: number): number {
  const safeScale =
    Number.isFinite(viewScale) && viewScale > 0 ? Math.max(0.1, viewScale) : 0.1;
  return Math.min(SNAP_RADIUS_CSS_PX / safeScale, MAX_LOUPE_SNAP_RADIUS_IMG_PX);
}

export interface ResolveLoupeSnapOptions {
  snapEnabled: boolean;
  altKey: boolean;
  viewScale: number;
  imageWidth: number;
  imageHeight: number;
}

export function resolveLoupeSnap(
  edgeIndex: EdgeSnapIndex,
  rawPoint: Point,
  options: ResolveLoupeSnapOptions,
): SnapResult {
  const clampedRaw = clampPoint(rawPoint, options.imageWidth, options.imageHeight);
  if (!shouldApplySnap(options.snapEnabled, options.altKey)) {
    return {
      point: clampedRaw,
      kind: 'none',
      snapped: false,
      distancePx: Infinity,
    };
  }

  const radiusImgPx = getLoupeSnapRadiusPx(options.viewScale);
  const res = snapImagePoint(edgeIndex, clampedRaw, radiusImgPx);

  if (
    res.snapped &&
    res.kind === 'corner' &&
    res.distancePx > MAX_LOUPE_CORNER_SNAP_RADIUS_IMG_PX
  ) {
    return {
      point: clampedRaw,
      kind: 'none',
      snapped: false,
      distancePx: Infinity,
    };
  }

  return {
    ...res,
    point: clampPoint(res.point, options.imageWidth, options.imageHeight),
  };
}

export function getLoupeTargetCanvasPoint(
  centerImagePoint: Point,
  targetImagePoint: Point | null | undefined,
  loupeSize: number,
  zoomFactor: number,
): Point {
  const center = loupeSize * 0.5;
  if (!targetImagePoint) {
    return { x: center, y: center };
  }
  return {
    x: center + (targetImagePoint.x - centerImagePoint.x) * zoomFactor,
    y: center + (targetImagePoint.y - centerImagePoint.y) * zoomFactor,
  };
}
