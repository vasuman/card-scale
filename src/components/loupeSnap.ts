import {
  DEFAULT_SNAP_TARGETS,
  snapImagePoint,
  type EdgeSnapIndex,
  type SnapResult,
  type SnapTargets,
} from '../geometry/edgeSnap';
import type { Point } from '../geometry/types';

export const SNAP_RADIUS_CSS_PX = 18;
export const MAX_LOUPE_SNAP_RADIUS_IMG_PX = 12;
export const MAX_LOUPE_CORNER_SNAP_RADIUS_IMG_PX = 14.5;
export const SNAP_PREFERENCE_STORAGE_KEY = 'card-scale:snap-enabled';
export const SNAP_SETTINGS_STORAGE_KEY = 'card-scale:snap-settings';

export type WorkspaceMode = 'card' | 'measure';
export type MeasureTool = 'points' | 'edges';
export type SnapTargetKey = keyof SnapTargets;

export interface SnapSettings {
  enabled: boolean;
  targets: SnapTargets;
}

export const DEFAULT_SNAP_SETTINGS: Readonly<SnapSettings> = {
  enabled: true,
  targets: {
    corners: true,
    edges: true,
  },
};

export interface SnapPillState {
  active: boolean;
  partial: boolean;
  label: string;
  tooltip: string;
}

type StorageReader = Pick<Storage, 'getItem'>;
type StorageWriter = Pick<Storage, 'setItem'>;

function clampPoint(p: Point, width: number, height: number): Point {
  return {
    x: Math.max(0, Math.min(width, p.x)),
    y: Math.max(0, Math.min(height, p.y)),
  };
}

function cloneDefaultSettings(): SnapSettings {
  return {
    enabled: DEFAULT_SNAP_SETTINGS.enabled,
    targets: { ...DEFAULT_SNAP_SETTINGS.targets },
  };
}

export function isSnapActive(settings: SnapSettings): boolean {
  return settings.enabled && (settings.targets.corners || settings.targets.edges);
}

export function toggleSnapMaster(settings: SnapSettings): SnapSettings {
  if (isSnapActive(settings)) {
    return {
      enabled: false,
      targets: { ...settings.targets },
    };
  }
  const hasAnyTarget = settings.targets.corners || settings.targets.edges;
  return {
    enabled: true,
    targets: hasAnyTarget ? { ...settings.targets } : { ...DEFAULT_SNAP_TARGETS },
  };
}

export function toggleSnapTarget(settings: SnapSettings, target: SnapTargetKey): SnapSettings {
  const nextTargets: SnapTargets = {
    ...settings.targets,
    [target]: !settings.targets[target],
  };
  const anyTargetOn = nextTargets.corners || nextTargets.edges;
  return {
    enabled: nextTargets[target] ? true : settings.enabled && anyTargetOn,
    targets: nextTargets,
  };
}

export function getSnapPillState(settings: SnapSettings): SnapPillState {
  if (!isSnapActive(settings)) {
    return {
      active: false,
      partial: false,
      label: 'Snap off',
      tooltip: 'Snap is off — click to choose snap targets',
    };
  }
  const { corners, edges } = settings.targets;
  if (corners && edges) {
    return {
      active: true,
      partial: false,
      label: 'Snap on',
      tooltip: 'Corners and edges snap is on (hold Alt while dragging to bypass)',
    };
  }
  if (corners) {
    return {
      active: true,
      partial: true,
      label: 'Corners',
      tooltip: 'Corners-only snap is on (hold Alt while dragging to bypass)',
    };
  }
  return {
    active: true,
    partial: true,
    label: 'Edges',
    tooltip: 'Edges-only snap is on (hold Alt while dragging to bypass)',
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

export function readSnapSettings(storage?: StorageReader | null): SnapSettings {
  try {
    const target =
      storage !== undefined
        ? storage
        : typeof window !== 'undefined'
          ? window.localStorage
          : null;
    if (!target) return cloneDefaultSettings();
    const rawJson = target.getItem(SNAP_SETTINGS_STORAGE_KEY);
    if (rawJson) {
      const parsed = JSON.parse(rawJson) as {
        enabled?: unknown;
        targets?: { corners?: unknown; edges?: unknown };
      };
      if (
        parsed &&
        typeof parsed === 'object' &&
        typeof parsed.enabled === 'boolean' &&
        parsed.targets &&
        typeof parsed.targets.corners === 'boolean' &&
        typeof parsed.targets.edges === 'boolean'
      ) {
        return {
          enabled: parsed.enabled,
          targets: {
            corners: parsed.targets.corners,
            edges: parsed.targets.edges,
          },
        };
      }
    }
    const legacyEnabled = readSnapPreference(target);
    return {
      enabled: legacyEnabled,
      targets: { ...DEFAULT_SNAP_TARGETS },
    };
  } catch {
    return cloneDefaultSettings();
  }
}

export function writeSnapSettings(
  settings: SnapSettings,
  storage?: StorageWriter | null,
): void {
  try {
    const target =
      storage !== undefined
        ? storage
        : typeof window !== 'undefined'
          ? window.localStorage
          : null;
    if (!target) return;
    target.setItem(SNAP_SETTINGS_STORAGE_KEY, JSON.stringify(settings));
    target.setItem(SNAP_PREFERENCE_STORAGE_KEY, isSnapActive(settings) ? 'true' : 'false');
  } catch {
    // Ignore storage errors in restricted or private browsing contexts.
  }
}

export function shouldShowSnapToggle(mode: WorkspaceMode, measureTool: MeasureTool): boolean {
  return mode === 'measure' && measureTool === 'points';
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
  snapTargets?: SnapTargets;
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
  const targets = options.snapTargets ?? DEFAULT_SNAP_TARGETS;
  const effectiveEnabled = options.snapEnabled && (targets.corners || targets.edges);
  if (!shouldApplySnap(effectiveEnabled, options.altKey)) {
    return {
      point: clampedRaw,
      kind: 'none',
      snapped: false,
      distancePx: Infinity,
    };
  }

  const radiusImgPx = getLoupeSnapRadiusPx(options.viewScale);
  const res = snapImagePoint(edgeIndex, clampedRaw, radiusImgPx, targets);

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
