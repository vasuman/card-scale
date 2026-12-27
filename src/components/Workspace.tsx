import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  buildEdgeSnapIndex,
  findNearestAutoEdge,
  getObjectEdgeLines,
  type DetectedEdgeLine,
  type SnapKind,
  type SnapResult,
} from '../geometry/edgeSnap';
import {
  createCardCalibration,
  distance,
  isConvexQuad,
  measureSegmentMm,
  orderCornersLongEdgeFirst,
} from '../geometry/homography';
import {
  backprojectPointToCardPlane,
  createHeightCalibration,
  estimateVerticalHeightMm,
  getVerticalRayFromBase,
  projectHeightAboveBase,
  projectPointOntoVerticalRay,
  snapAlongVerticalRay,
} from '../geometry/height';
import { refineCardQuad } from '../geometry/refine';
import { formatDistance, type Measurement, type Point, type Quad, type Unit } from '../geometry/types';
import { detectCardInCanvas, isCardDetectorReady } from '../ml/cardDetector';
import { CameraModal, requestTiltSensorPermission } from './CameraModal';
import {
  applyDetectionFallback,
  applyDetectionStage,
  applyDetectionSuccess,
  applyManualQuadEdit,
  applyResnapResult,
  createInitialDetectionState,
  getCardStatusCopy,
  getDetectingCopy,
  isDetectingPhase,
  type CardDetectionState,
} from './cardDetectionState';
import type { LoadedPhoto } from './imageLoader';
import { Loupe } from './Loupe';
import {
  getLoupeSnapRadiusPx,
  readSnapPreference,
  resolveLoupeSnap,
  shouldApplySnap,
  shouldShowSnapToggle,
  writeSnapPreference,
  type MeasureTool,
  type WorkspaceMode,
} from './loupeSnap';
import { MeasurementDrawer } from './MeasurementDrawer';

interface WorkspaceProps {
  photo: LoadedPhoto;
  onResetPhoto: () => void;
  onReplacePhoto?: (photo: LoadedPhoto) => void;
}

interface ViewTransform {
  scale: number;
  tx: number;
  ty: number;
}

interface LoupeState {
  imagePoint: Point;
  snappedPoint?: Point | null;
  clientPoint: Point;
  isTouch: boolean;
  label?: string | null;
  snapKind?: SnapKind;
  snapTangent?: Point | null;
  guideRayDir?: Point | null;
}

interface AimState {
  point: Point;
  snapKind: SnapKind;
  tangent?: Point;
  rayDir?: Point;
}

type DragAction =
  | { type: 'corner'; index: number }
  | {
      type: 'endpoint';
      id: string;
      end: 'a' | 'b';
      rawPoint: Point;
      clientPoint: Point;
      isTouch: boolean;
    }
  | {
      type: 'place-p1';
      rawPoint: Point;
      currentPoint: Point;
      clientPoint: Point;
      isTouch: boolean;
    }
  | {
      type: 'place-p2';
      rawPoint: Point;
      currentPoint: Point;
      clientPoint: Point;
      isTouch: boolean;
    }
  | {
      type: 'auto-edge';
      line: DetectedEdgeLine | null;
      downClient: Point;
      startTx: number;
      startTy: number;
      moved: boolean;
    }
  | {
      type: 'pan';
      downClient: Point;
      startTx: number;
      startTy: number;
    };

const AUTO_EDGE_RADIUS_CSS_PX = 28;
const CANVAS_MONO_FONT = '"IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace';

function getCanvasPillFont(fontSize: number): string {
  return `600 ${fontSize}px ${CANVAS_MONO_FONT}`;
}

function clampPoint(p: Point, width: number, height: number): Point {
  return {
    x: Math.max(0, Math.min(width, p.x)),
    y: Math.max(0, Math.min(height, p.y)),
  };
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
) {
  const rad = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

function drawPillLabel(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  fontSize: number,
  highlighted: boolean,
) {
  ctx.save();
  ctx.font = getCanvasPillFont(fontSize);
  const metrics = ctx.measureText(text);
  const padX = fontSize * 0.65;
  const padY = fontSize * 0.36;
  const w = metrics.width + padX * 2;
  const h = fontSize + padY * 2;

  const rx = x - w * 0.5;
  const ry = y - h * 0.5;

  drawRoundedRect(ctx, rx, ry, w, h, h * 0.5);
  ctx.save();
  ctx.shadowColor = 'rgba(0, 0, 0, 0.28)';
  ctx.shadowBlur = Math.max(4, fontSize * 0.45);
  ctx.shadowOffsetY = Math.max(1, fontSize * 0.1);
  ctx.fillStyle = highlighted ? '#ffffff' : 'rgba(17, 17, 17, 0.9)';
  ctx.fill();
  ctx.restore();

  ctx.lineWidth = Math.max(1, fontSize * 0.09);
  ctx.strokeStyle = highlighted ? 'rgba(17, 17, 17, 0.88)' : 'rgba(255, 255, 255, 0.26)';
  ctx.stroke();

  ctx.fillStyle = highlighted ? '#111111' : '#ffffff';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, x, y + fontSize * 0.04);
  ctx.restore();
}

function drawHeightMeasurement(
  ctx: CanvasRenderingContext2D,
  sa: Point,
  sb: Point,
  label: string | null,
  fontSize: number,
  strokeScale: number,
  highlighted: boolean,
  dashed = false,
) {
  const dx = sb.x - sa.x;
  const dy = sb.y - sa.y;
  const len = Math.hypot(dx, dy);
  const ux = len > 1e-4 ? dx / len : 0;
  const uy = len > 1e-4 ? dy / len : -1;
  const px = -uy;
  const py = ux;
  const capHalf = 8 * strokeScale;

  ctx.save();
  ctx.lineCap = 'round';
  if (dashed) ctx.setLineDash([6 * strokeScale, 5 * strokeScale]);

  // Main vertical ruler shaft
  ctx.beginPath();
  ctx.moveTo(sa.x, sa.y);
  ctx.lineTo(sb.x, sb.y);
  ctx.lineWidth = (highlighted ? 5.2 : 4.2) * strokeScale;
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.78)';
  ctx.stroke();
  ctx.lineWidth = (highlighted ? 2.5 : 2) * strokeScale;
  ctx.strokeStyle = '#7dd3fc';
  ctx.stroke();

  // Perpendicular end caps at base and top
  ctx.setLineDash([]);
  for (const ep of [sa, sb]) {
    ctx.beginPath();
    ctx.moveTo(ep.x - px * capHalf, ep.y - py * capHalf);
    ctx.lineTo(ep.x + px * capHalf, ep.y + py * capHalf);
    ctx.lineWidth = 4 * strokeScale;
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.75)';
    ctx.stroke();
    ctx.lineWidth = 1.9 * strokeScale;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
  }

  // Base anchor ring
  ctx.beginPath();
  ctx.arc(sa.x, sa.y, (highlighted ? 7 : 6) * strokeScale, 0, Math.PI * 2);
  ctx.fillStyle = highlighted ? '#ffffff' : 'rgba(17, 17, 17, 0.9)';
  ctx.fill();
  ctx.lineWidth = 2 * strokeScale;
  ctx.strokeStyle = highlighted ? '#0284c7' : '#7dd3fc';
  ctx.stroke();

  // Top handle dot
  ctx.beginPath();
  ctx.arc(sb.x, sb.y, (highlighted ? 6.5 : 5.5) * strokeScale, 0, Math.PI * 2);
  ctx.fillStyle = '#7dd3fc';
  ctx.fill();
  ctx.lineWidth = 2 * strokeScale;
  ctx.strokeStyle = '#111111';
  ctx.stroke();
  ctx.restore();

  if (label) {
    const mx = 0.5 * (sa.x + sb.x);
    const my = 0.5 * (sa.y + sb.y);
    const fullText = `↑ ${label}`;
    ctx.save();
    ctx.font = getCanvasPillFont(fontSize);
    const pillHalfW = ctx.measureText(fullText).width * 0.5 + fontSize * 0.65;
    ctx.restore();
    // Offset pill horizontally to the side of the vertical bar with clear breathing room
    let ox = px;
    let oy = py;
    if (ox < 0) {
      ox = -ox;
      oy = -oy;
    }
    const offset = pillHalfW + 14 * strokeScale;
    drawPillLabel(ctx, fullText, mx + ox * offset, my + oy * offset, fontSize, highlighted);
  }
}

let nextMeasurementId = 1;

export function Workspace({ photo, onResetPhoto, onReplacePhoto }: WorkspaceProps) {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [stageSize, setStageSize] = useState({ width: 0, height: 0 });
  const [view, setView] = useState<ViewTransform>({ scale: 1, tx: 0, ty: 0 });
  const fitScaleRef = useRef(1);

  const [detection, setDetection] = useState<CardDetectionState>(() =>
    createInitialDetectionState(isCardDetectorReady()),
  );
  const [mode, setMode] = useState<WorkspaceMode>('card');
  const [measureTool, setMeasureTool] = useState<MeasureTool>('points');
  const [snapEnabled, setSnapEnabled] = useState<boolean>(() => readSnapPreference());
  const [unit, setUnit] = useState<Unit>('cm');
  const [resnapFeedback, setResnapFeedback] = useState<string | null>(null);
  const [heightNoticeCollapsed, setHeightNoticeCollapsed] = useState(false);
  const [tiltCameraOpen, setTiltCameraOpen] = useState(false);
  const [fontReadyTick, setFontReadyTick] = useState(0);
  const resnapTimeoutRef = useRef<number | null>(null);

  const hasWebCamera =
    typeof navigator !== 'undefined' &&
    typeof navigator.mediaDevices?.getUserMedia === 'function';

  const quad = detection.quad;
  const detecting = isDetectingPhase(detection.phase);

  const [measurements, setMeasurements] = useState<Measurement[]>([]);
  const measurementsRef = useRef<Measurement[]>(measurements);
  measurementsRef.current = measurements;
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [draftStart, setDraftStart] = useState<Point | null>(null);
  const [aimState, setAimState] = useState<AimState | null>(null);
  const [hoverPoint, setHoverPoint] = useState<AimState | null>(null);
  const [previewEdge, setPreviewEdge] = useState<DetectedEdgeLine | null>(null);
  const [loupe, setLoupe] = useState<LoupeState | null>(null);

  const activePointersRef = useRef<Map<number, Point>>(new Map());
  const pinchStartRef = useRef<{
    dist: number;
    midLocal: Point;
    startView: ViewTransform;
  } | null>(null);
  const dragRef = useRef<DragAction | null>(null);
  const spacePressedRef = useRef(false);

  const calibration = useMemo(() => (quad ? createCardCalibration(quad) : null), [quad]);

  const heightCalibration = useMemo(
    () =>
      calibration
        ? createHeightCalibration(
            calibration,
            photo.width,
            photo.height,
            photo.exif,
            photo.capturedGravity,
          )
        : null,
    [calibration, photo],
  );

  const edgeIndex = useMemo(() => buildEdgeSnapIndex(photo.canvas), [photo]);
  const objectEdges = useMemo(
    () => (quad ? getObjectEdgeLines(edgeIndex, quad) : []),
    [edgeIndex, quad],
  );

  const distancesMm = useMemo(() => {
    const map = new Map<string, number | null>();
    if (!calibration) return map;
    for (const m of measurements) {
      if (m.kind === 'height') {
        map.set(
          m.id,
          heightCalibration ? estimateVerticalHeightMm(heightCalibration, m.a, m.b) : null,
        );
      } else {
        map.set(m.id, measureSegmentMm(calibration, m.a, m.b));
      }
    }
    return map;
  }, [calibration, heightCalibration, measurements]);

  const fitToStage = useCallback(
    (w: number, h: number) => {
      if (w <= 0 || h <= 0) return;
      const pad = 20;
      const availW = Math.max(40, w - pad * 2);
      const availH = Math.max(40, h - pad * 2);
      const scale = Math.min(availW / photo.width, availH / photo.height);
      fitScaleRef.current = scale;
      setView({
        scale,
        tx: (w - photo.width * scale) * 0.5,
        ty: (h - photo.height * scale) * 0.5,
      });
    },
    [photo.width, photo.height],
  );

  // Redraw stage canvas once self-hosted fonts finish loading so pills never stick on fallback.
  useEffect(() => {
    if (typeof document === 'undefined' || !('fonts' in document)) return;
    let cancelled = false;
    const bump = () => {
      if (!cancelled) setFontReadyTick((v) => v + 1);
    };
    void Promise.allSettled([
      document.fonts.ready,
      document.fonts.load('500 13px "IBM Plex Mono"'),
      document.fonts.load('600 13px "IBM Plex Mono"'),
    ]).then(bump);
    document.fonts.addEventListener?.('loadingdone', bump);
    return () => {
      cancelled = true;
      document.fonts.removeEventListener?.('loadingdone', bump);
    };
  }, []);

  // Observe stage container size.
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (!rect) return;
      const nextW = Math.round(rect.width);
      const nextH = Math.round(rect.height);
      setStageSize((prev) => {
        if (prev.width === 0 && prev.height === 0 && nextW > 0 && nextH > 0) {
          fitToStage(nextW, nextH);
        }
        return { width: nextW, height: nextH };
      });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [fitToStage]);

  // Run automatic card detection on photo load.
  useEffect(() => {
    let cancelled = false;
    if (resnapTimeoutRef.current !== null) {
      window.clearTimeout(resnapTimeoutRef.current);
      resnapTimeoutRef.current = null;
    }
    setDetection(createInitialDetectionState(isCardDetectorReady()));
    setMode('card');
    setMeasurements([]);
    setSelectedId(null);
    setDraftStart(null);
    setAimState(null);
    setHoverPoint(null);
    setPreviewEdge(null);
    setLoupe(null);
    setResnapFeedback(null);
    setHeightNoticeCollapsed(false);
    setTiltCameraOpen(false);

    detectCardInCanvas(photo.canvas, photo.luma, undefined, {
      onStage: (stage) => {
        if (cancelled) return;
        setDetection((prev) => applyDetectionStage(prev, stage));
      },
    })
      .then((res) => {
        if (cancelled) return;
        if (res.found && res.quad) {
          setDetection(applyDetectionSuccess(res.quad));
        } else {
          setDetection(applyDetectionFallback(photo.width, photo.height));
        }
      })
      .catch(() => {
        if (cancelled) return;
        setDetection(applyDetectionFallback(photo.width, photo.height));
      });

    return () => {
      cancelled = true;
      if (resnapTimeoutRef.current !== null) {
        window.clearTimeout(resnapTimeoutRef.current);
        resnapTimeoutRef.current = null;
      }
    };
  }, [photo]);

  const toggleSnap = useCallback(() => {
    const next = !snapEnabled;
    setSnapEnabled(next);
    writeSnapPreference(next);
  }, [snapEnabled]);

  const toScreen = useCallback(
    (p: Point): Point => ({
      x: p.x * view.scale + view.tx,
      y: p.y * view.scale + view.ty,
    }),
    [view],
  );

  const toImage = useCallback(
    (local: Point): Point => ({
      x: (local.x - view.tx) / view.scale,
      y: (local.y - view.ty) / view.scale,
    }),
    [view],
  );

  const applySnap = useCallback(
    (rawPoint: Point, altKey = false): SnapResult =>
      resolveLoupeSnap(edgeIndex, rawPoint, {
        snapEnabled,
        altKey,
        viewScale: view.scale,
        imageWidth: photo.width,
        imageHeight: photo.height,
      }),
    [snapEnabled, edgeIndex, view.scale, photo.width, photo.height],
  );

  const applyHeightTopSnap = useCallback(
    (basePx: Point, rawPoint: Point, altKey = false) => {
      if (!heightCalibration) return null;
      const proj = projectPointOntoVerticalRay(heightCalibration, basePx, rawPoint);
      const snapped = snapAlongVerticalRay(
        photo.rgba,
        photo.width,
        photo.height,
        edgeIndex,
        heightCalibration,
        basePx,
        rawPoint,
        getLoupeSnapRadiusPx(view.scale),
        shouldApplySnap(snapEnabled, altKey),
      );
      return { projPoint: proj.point, snapped };
    },
    [heightCalibration, photo.rgba, photo.width, photo.height, edgeIndex, view.scale, snapEnabled],
  );

  const applyDragSnap = useCallback(
    (
      drag: Extract<DragAction, { type: 'endpoint' | 'place-p1' | 'place-p2' }>,
      rawImg: Point,
      clientPoint: Point,
      isTouch: boolean,
      altKey: boolean,
    ) => {
      drag.rawPoint = rawImg;
      drag.clientPoint = clientPoint;
      drag.isTouch = isTouch;

      if (drag.type === 'endpoint') {
        const existing = measurementsRef.current.find((m) => m.id === drag.id);

        if (existing?.kind === 'height' && heightCalibration) {
          if (drag.end === 'b') {
            const topRes = applyHeightTopSnap(existing.a, rawImg, altKey);
            if (!topRes) return;
            const { projPoint, snapped } = topRes;
            const mm = estimateVerticalHeightMm(heightCalibration, existing.a, snapped.point);
            const liveLabel = mm !== null ? formatDistance(mm, unit) : null;
            setMeasurements((prev) =>
              prev.map((m) => (m.id === drag.id ? { ...m, b: snapped.point } : m)),
            );
            setLoupe({
              imagePoint: projPoint,
              snappedPoint: snapped.snapped ? snapped.point : null,
              clientPoint,
              isTouch,
              label: liveLabel,
              snapKind: snapped.kind,
              snapTangent: snapped.tangent,
              guideRayDir: snapped.rayDir,
            });
            return;
          }

          // Dragging Base of a height measurement: keep top aligned along the new vertical ray
          const snappedBase = applySnap(rawImg, altKey);
          if (!backprojectPointToCardPlane(heightCalibration, snappedBase.point)) return;
          const prevH = estimateVerticalHeightMm(heightCalibration, existing.a, existing.b);
          const nextB =
            (prevH !== null
              ? projectHeightAboveBase(heightCalibration, snappedBase.point, prevH)
              : null) ??
            projectPointOntoVerticalRay(heightCalibration, snappedBase.point, existing.b).point;
          const mm = estimateVerticalHeightMm(heightCalibration, snappedBase.point, nextB);
          const liveLabel = mm !== null ? formatDistance(mm, unit) : null;
          setMeasurements((prev) =>
            prev.map((m) =>
              m.id === drag.id ? { ...m, a: snappedBase.point, b: nextB } : m,
            ),
          );
          setLoupe({
            imagePoint: rawImg,
            snappedPoint: snappedBase.snapped ? snappedBase.point : null,
            clientPoint,
            isTouch,
            label: liveLabel,
            snapKind: snappedBase.kind,
            snapTangent: snappedBase.tangent,
          });
          return;
        }

        const snapped = applySnap(rawImg, altKey);
        let liveLabel: string | null = null;
        if (existing && calibration) {
          const nextA = drag.end === 'a' ? snapped.point : existing.a;
          const nextB = drag.end === 'b' ? snapped.point : existing.b;
          const mm = measureSegmentMm(calibration, nextA, nextB);
          liveLabel = mm !== null ? formatDistance(mm, unit) : null;
        }
        setMeasurements((prev) =>
          prev.map((m) => {
            if (m.id !== drag.id) return m;
            return drag.end === 'a' ? { ...m, a: snapped.point } : { ...m, b: snapped.point };
          }),
        );
        setLoupe({
          imagePoint: rawImg,
          snappedPoint: snapped.snapped ? snapped.point : null,
          clientPoint,
          isTouch,
          label: liveLabel,
          snapKind: snapped.kind,
          snapTangent: snapped.tangent,
        });
        return;
      }

      if (drag.type === 'place-p2' && measureTool === 'height' && heightCalibration && draftStart) {
        const topRes = applyHeightTopSnap(draftStart, rawImg, altKey);
        if (!topRes) return;
        const { projPoint, snapped } = topRes;
        drag.currentPoint = snapped.point;
        setAimState({
          point: snapped.point,
          snapKind: snapped.kind,
          tangent: snapped.tangent,
          rayDir: snapped.rayDir,
        });
        const mm = estimateVerticalHeightMm(heightCalibration, draftStart, snapped.point);
        setLoupe({
          imagePoint: projPoint,
          snappedPoint: snapped.snapped ? snapped.point : null,
          clientPoint,
          isTouch,
          label: mm !== null ? formatDistance(mm, unit) : null,
          snapKind: snapped.kind,
          snapTangent: snapped.tangent,
          guideRayDir: snapped.rayDir,
        });
        return;
      }

      const snapped = applySnap(rawImg, altKey);
      drag.currentPoint = snapped.point;
      setAimState({ point: snapped.point, snapKind: snapped.kind, tangent: snapped.tangent });

      let label: string | null = null;
      if (drag.type === 'place-p2' && calibration && draftStart) {
        const mm = measureSegmentMm(calibration, draftStart, snapped.point);
        label = mm !== null ? formatDistance(mm, unit) : null;
      }

      setLoupe({
        imagePoint: rawImg,
        snappedPoint: snapped.snapped ? snapped.point : null,
        clientPoint,
        isTouch,
        label,
        snapKind: snapped.kind,
        snapTangent: snapped.tangent,
      });
    },
    [applySnap, applyHeightTopSnap, calibration, heightCalibration, measureTool, draftStart, unit],
  );

  // Keyboard shortcuts: Escape cancels draft, Delete/Backspace removes selected, Space pans, Alt bypasses snap.
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code === 'Space') {
        spacePressedRef.current = true;
      } else if (e.key === 'Alt') {
        const drag = dragRef.current;
        if (
          drag &&
          (drag.type === 'endpoint' || drag.type === 'place-p1' || drag.type === 'place-p2')
        ) {
          e.preventDefault();
          applyDragSnap(drag, drag.rawPoint, drag.clientPoint, drag.isTouch, true);
        }
      } else if (e.key === 'Escape') {
        setDraftStart(null);
        setAimState(null);
        setPreviewEdge(null);
      } else if ((e.key === 'Backspace' || e.key === 'Delete') && mode === 'measure' && selectedId) {
        setMeasurements((prev) => prev.filter((m) => m.id !== selectedId));
        setSelectedId(null);
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === 'Space') {
        spacePressedRef.current = false;
      } else if (e.key === 'Alt') {
        const drag = dragRef.current;
        if (
          drag &&
          (drag.type === 'endpoint' || drag.type === 'place-p1' || drag.type === 'place-p2')
        ) {
          e.preventDefault();
          applyDragSnap(drag, drag.rawPoint, drag.clientPoint, drag.isTouch, false);
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, [mode, selectedId, applyDragSnap]);

  const zoomAt = useCallback((factor: number, anchorLocal: Point) => {
    setView((prev) => {
      const minScale = fitScaleRef.current * 0.55;
      const maxScale = fitScaleRef.current * 14;
      const nextScale = Math.max(minScale, Math.min(maxScale, prev.scale * factor));
      const ratio = nextScale / prev.scale;
      return {
        scale: nextScale,
        tx: anchorLocal.x - (anchorLocal.x - prev.tx) * ratio,
        ty: anchorLocal.y - (anchorLocal.y - prev.ty) * ratio,
      };
    });
  }, []);

  // Wheel zoom anchored at cursor.
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = el.getBoundingClientRect();
      const local = { x: e.clientX - rect.left, y: e.clientY - rect.top };
      const factor = Math.exp(-e.deltaY * 0.0018);
      zoomAt(factor, local);
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [zoomAt]);

  const handleResnap = () => {
    if (!quad || detecting) return;
    const res = refineCardQuad(photo.luma, photo.width, photo.height, quad);
    setDetection((prev) => applyResnapResult(prev, res.quad, res.snappedEdges));
    if (res.snappedEdges > 0) {
      setResnapFeedback('Edges aligned');
    } else {
      setResnapFeedback('No clearer edges');
    }
    if (resnapTimeoutRef.current !== null) {
      window.clearTimeout(resnapTimeoutRef.current);
    }
    resnapTimeoutRef.current = window.setTimeout(() => {
      resnapTimeoutRef.current = null;
      setResnapFeedback(null);
    }, 1800);
  };

  // Render full stage canvas (photo + card quad + edge hints + measurement overlays).
  useEffect(() => {
    void fontReadyTick;
    const canvas = canvasRef.current;
    if (!canvas || stageSize.width <= 0 || stageSize.height <= 0) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const pw = Math.round(stageSize.width * dpr);
    const ph = Math.round(stageSize.height * dpr);
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, stageSize.width, stageSize.height);

    // Draw photo
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(
      photo.canvas,
      view.tx,
      view.ty,
      photo.width * view.scale,
      photo.height * view.scale,
    );

    // Draw card outline only after detection resolves with a quad
    if (quad) {
      const screenQuad = quad.map(toScreen);

      ctx.save();
      ctx.beginPath();
      ctx.moveTo(screenQuad[0].x, screenQuad[0].y);
      for (let i = 1; i < 4; i++) ctx.lineTo(screenQuad[i].x, screenQuad[i].y);
      ctx.closePath();

      if (mode === 'card') {
        ctx.fillStyle = 'rgba(255, 255, 255, 0.1)';
        ctx.fill();
        ctx.lineWidth = 4;
        ctx.strokeStyle = 'rgba(0, 0, 0, 0.65)';
        ctx.stroke();
        ctx.lineWidth = 1.8;
        ctx.strokeStyle = '#ffffff';
        ctx.stroke();

        for (let i = 0; i < 4; i++) {
          const pt = screenQuad[i];
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, 7, 0, Math.PI * 2);
          ctx.fillStyle = 'rgba(17, 17, 17, 0.55)';
          ctx.fill();
          ctx.lineWidth = 3;
          ctx.strokeStyle = 'rgba(0, 0, 0, 0.7)';
          ctx.stroke();
          ctx.lineWidth = 1.6;
          ctx.strokeStyle = '#ffffff';
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(pt.x, pt.y, 1.8, 0, Math.PI * 2);
          ctx.fillStyle = '#ffffff';
          ctx.fill();
        }
      } else {
        ctx.setLineDash([5, 5]);
        ctx.lineWidth = 2.5;
        ctx.strokeStyle = 'rgba(0, 0, 0, 0.45)';
        ctx.stroke();
        ctx.lineWidth = 1.25;
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.8)';
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.restore();
    }

    // Subtle hints of tappable straight object edges in Auto-edge mode
    if (mode === 'measure' && measureTool === 'edges') {
      ctx.save();
      ctx.lineCap = 'round';
      const topHints = objectEdges.slice(0, 45);
      for (const edge of topHints) {
        const sa = toScreen(edge.a);
        const sb = toScreen(edge.b);
        ctx.beginPath();
        ctx.moveTo(sa.x, sa.y);
        ctx.lineTo(sb.x, sb.y);
        ctx.lineWidth = 3;
        ctx.strokeStyle = 'rgba(0, 0, 0, 0.22)';
        ctx.stroke();
        ctx.lineWidth = 1.15;
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.42)';
        ctx.stroke();
      }

      if (previewEdge) {
        const sa = toScreen(previewEdge.a);
        const sb = toScreen(previewEdge.b);
        ctx.beginPath();
        ctx.moveTo(sa.x, sa.y);
        ctx.lineTo(sb.x, sb.y);
        ctx.lineWidth = 5.5;
        ctx.strokeStyle = 'rgba(0, 0, 0, 0.8)';
        ctx.stroke();
        ctx.lineWidth = 2.6;
        ctx.strokeStyle = '#ffffff';
        ctx.stroke();

        for (const ep of [sa, sb]) {
          ctx.beginPath();
          ctx.arc(ep.x, ep.y, 5.5, 0, Math.PI * 2);
          ctx.fillStyle = '#ffffff';
          ctx.fill();
          ctx.lineWidth = 2;
          ctx.strokeStyle = '#111111';
          ctx.stroke();
        }

        if (calibration) {
          const mm = measureSegmentMm(calibration, previewEdge.a, previewEdge.b);
          if (mm !== null) {
            const mx = 0.5 * (sa.x + sb.x);
            const my = 0.5 * (sa.y + sb.y);
            const dx = sb.x - sa.x;
            const dy = sb.y - sa.y;
            const len = Math.hypot(dx, dy) || 1;
            let nx = -dy / len;
            let ny = dx / len;
            if (ny > 0) {
              nx = -nx;
              ny = -ny;
            }
            drawPillLabel(ctx, formatDistance(mm, unit), mx + nx * 22, my + ny * 22, 13, true);
          }
        }
      }
      ctx.restore();
    }

    // Draw committed measurements
    for (const m of measurements) {
      const sa = toScreen(m.a);
      const sb = toScreen(m.b);
      const isSelected = m.id === selectedId;
      const distMm = distancesMm.get(m.id) ?? null;

      if (m.kind === 'height') {
        drawHeightMeasurement(
          ctx,
          sa,
          sb,
          distMm !== null ? formatDistance(distMm, unit) : null,
          13,
          1,
          isSelected,
        );
        continue;
      }

      ctx.save();
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(sa.x, sa.y);
      ctx.lineTo(sb.x, sb.y);
      ctx.lineWidth = isSelected ? 5 : 4;
      ctx.strokeStyle = 'rgba(0, 0, 0, 0.72)';
      ctx.stroke();
      ctx.lineWidth = isSelected ? 2.4 : 1.8;
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();

      for (const ep of [sa, sb]) {
        ctx.beginPath();
        ctx.arc(ep.x, ep.y, isSelected ? 7.5 : 6, 0, Math.PI * 2);
        ctx.fillStyle = isSelected ? '#ffffff' : 'rgba(17, 17, 17, 0.9)';
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = isSelected ? '#111111' : '#ffffff';
        ctx.stroke();
      }
      ctx.restore();

      if (distMm !== null) {
        const mx = 0.5 * (sa.x + sb.x);
        const my = 0.5 * (sa.y + sb.y);
        const dx = sb.x - sa.x;
        const dy = sb.y - sa.y;
        const len = Math.hypot(dx, dy) || 1;
        let nx = -dy / len;
        let ny = dx / len;
        if (ny > 0) {
          nx = -nx;
          ny = -ny;
        }
        drawPillLabel(ctx, formatDistance(distMm, unit), mx + nx * 22, my + ny * 22, 13, isSelected);
      }
    }

    // Draw active Height vertical guide + live vertical ruler
    if (mode === 'measure' && measureTool === 'height') {
      const activeTarget = aimState ?? hoverPoint;

      if (draftStart && heightCalibration) {
        const sa = toScreen(draftStart);
        const { dir, maxRayLengthPx } = getVerticalRayFromBase(heightCalibration, draftStart);
        const rayEndImg = {
          x: draftStart.x + dir.x * maxRayLengthPx,
          y: draftStart.y + dir.y * maxRayLengthPx,
        };
        const rayEndScreen = toScreen(rayEndImg);

        // Subtle dashed full vertical vanishing ray guide rising from Base
        ctx.save();
        ctx.setLineDash([6, 6]);
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(sa.x, sa.y);
        ctx.lineTo(rayEndScreen.x, rayEndScreen.y);
        ctx.lineWidth = 3;
        ctx.strokeStyle = 'rgba(0, 0, 0, 0.45)';
        ctx.stroke();
        ctx.lineWidth = 1.4;
        ctx.strokeStyle = 'rgba(125, 211, 252, 0.85)';
        ctx.stroke();
        ctx.restore();

        if (activeTarget) {
          const sb = toScreen(activeTarget.point);
          const previewMm = estimateVerticalHeightMm(
            heightCalibration,
            draftStart,
            activeTarget.point,
          );
          drawHeightMeasurement(
            ctx,
            sa,
            sb,
            previewMm !== null ? formatDistance(previewMm, unit) : null,
            13,
            1,
            true,
            !aimState,
          );
        } else {
          // Committed Base anchor + label
          ctx.save();
          ctx.beginPath();
          ctx.arc(sa.x, sa.y, 7, 0, Math.PI * 2);
          ctx.fillStyle = '#ffffff';
          ctx.fill();
          ctx.lineWidth = 2.2;
          ctx.strokeStyle = '#0284c7';
          ctx.stroke();
          ctx.restore();
          drawPillLabel(ctx, 'Base', sa.x, sa.y + 22, 11, false);
        }
      } else if (aimState) {
        const sp = toScreen(aimState.point);
        ctx.save();
        ctx.beginPath();
        if (aimState.snapKind === 'corner') {
          const d = 7.5;
          ctx.moveTo(sp.x, sp.y - d);
          ctx.lineTo(sp.x + d, sp.y);
          ctx.lineTo(sp.x, sp.y + d);
          ctx.lineTo(sp.x - d, sp.y);
          ctx.closePath();
        } else {
          ctx.arc(sp.x, sp.y, 6.5, 0, Math.PI * 2);
        }
        ctx.fillStyle = '#ffffff';
        ctx.fill();
        ctx.lineWidth = 2.2;
        ctx.strokeStyle = '#0284c7';
        ctx.stroke();
        ctx.restore();
      }
    }

    // Draw active aiming marker (Point 1) or live ruler line + distance (Point 2)
    if (mode === 'measure' && measureTool === 'points') {
      const activeTarget = aimState ?? hoverPoint;

      if (draftStart) {
        const sa = toScreen(draftStart);

        if (activeTarget) {
          const sb = toScreen(activeTarget.point);
          ctx.save();
          if (!aimState) ctx.setLineDash([6, 5]);
          ctx.lineCap = 'round';
          ctx.beginPath();
          ctx.moveTo(sa.x, sa.y);
          ctx.lineTo(sb.x, sb.y);
          ctx.lineWidth = 4.2;
          ctx.strokeStyle = 'rgba(0, 0, 0, 0.72)';
          ctx.stroke();
          ctx.lineWidth = 2;
          ctx.strokeStyle = '#ffffff';
          ctx.stroke();
          ctx.restore();

          // Live target indicator
          ctx.save();
          ctx.beginPath();
          if (activeTarget.snapKind === 'corner') {
            const d = 7;
            ctx.moveTo(sb.x, sb.y - d);
            ctx.lineTo(sb.x + d, sb.y);
            ctx.lineTo(sb.x, sb.y + d);
            ctx.lineTo(sb.x - d, sb.y);
            ctx.closePath();
          } else {
            ctx.arc(sb.x, sb.y, 6, 0, Math.PI * 2);
          }
          ctx.fillStyle = '#ffffff';
          ctx.fill();
          ctx.lineWidth = 2;
          ctx.strokeStyle = '#111111';
          ctx.stroke();
          ctx.restore();

          if (calibration) {
            const previewMm = measureSegmentMm(calibration, draftStart, activeTarget.point);
            if (previewMm !== null) {
              const mx = 0.5 * (sa.x + sb.x);
              const my = 0.5 * (sa.y + sb.y);
              const dx = sb.x - sa.x;
              const dy = sb.y - sa.y;
              const len = Math.hypot(dx, dy) || 1;
              let nx = -dy / len;
              let ny = dx / len;
              if (ny > 0) {
                nx = -nx;
                ny = -ny;
              }
              drawPillLabel(
                ctx,
                formatDistance(previewMm, unit),
                mx + nx * 22,
                my + ny * 22,
                13,
                true,
              );
            }
          }
        }

        // Committed Point 1 handle
        ctx.save();
        ctx.beginPath();
        ctx.arc(sa.x, sa.y, 7, 0, Math.PI * 2);
        ctx.fillStyle = '#ffffff';
        ctx.fill();
        ctx.lineWidth = 2.2;
        ctx.strokeStyle = '#111111';
        ctx.stroke();
        ctx.restore();
      } else if (aimState) {
        // Point 1 live aiming indicator while dragging with loupe
        const sp = toScreen(aimState.point);
        ctx.save();
        ctx.beginPath();
        if (aimState.snapKind === 'corner') {
          const d = 7.5;
          ctx.moveTo(sp.x, sp.y - d);
          ctx.lineTo(sp.x + d, sp.y);
          ctx.lineTo(sp.x, sp.y + d);
          ctx.lineTo(sp.x - d, sp.y);
          ctx.closePath();
        } else {
          ctx.arc(sp.x, sp.y, 6.5, 0, Math.PI * 2);
        }
        ctx.fillStyle = '#ffffff';
        ctx.fill();
        ctx.lineWidth = 2.2;
        ctx.strokeStyle = '#111111';
        ctx.stroke();
        ctx.restore();
      }
    }

    ctx.restore();
  }, [
    photo,
    stageSize,
    view,
    quad,
    mode,
    measureTool,
    objectEdges,
    previewEdge,
    measurements,
    selectedId,
    distancesMm,
    unit,
    draftStart,
    aimState,
    hoverPoint,
    calibration,
    heightCalibration,
    toScreen,
    fontReadyTick,
  ]);

  const getLocalPoint = (e: React.PointerEvent<HTMLCanvasElement>): Point => {
    const rect = e.currentTarget.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Ignore capture failures on synthetic or already-ended pointers.
    }
    const local = getLocalPoint(e);
    activePointersRef.current.set(e.pointerId, local);

    // Two-finger pinch-zoom + pan cleanly cancels any pending point placement or drag
    if (activePointersRef.current.size === 2) {
      dragRef.current = null;
      setAimState(null);
      setPreviewEdge(null);
      setLoupe(null);
      const pts = Array.from(activePointersRef.current.values());
      pinchStartRef.current = {
        dist: Math.max(1, distance(pts[0], pts[1])),
        midLocal: { x: 0.5 * (pts[0].x + pts[1].x), y: 0.5 * (pts[0].y + pts[1].y) },
        startView: view,
      };
      return;
    }

    if (activePointersRef.current.size > 2) return;

    const isTouch = e.pointerType === 'touch';
    const hitRadius = isTouch ? 28 : 18;

    // Desktop pan via middle/right button or Space+drag
    if (!isTouch && (e.button === 1 || e.button === 2 || spacePressedRef.current)) {
      dragRef.current = {
        type: 'pan',
        downClient: { x: e.clientX, y: e.clientY },
        startTx: view.tx,
        startTy: view.ty,
      };
      return;
    }

    if (mode === 'card') {
      if (quad && !detecting) {
        let bestCorner = -1;
        let bestDist = hitRadius;
        for (let i = 0; i < 4; i++) {
          const d = distance(local, toScreen(quad[i]));
          if (d < bestDist) {
            bestDist = d;
            bestCorner = i;
          }
        }

        if (bestCorner >= 0) {
          dragRef.current = { type: 'corner', index: bestCorner };
          setLoupe({
            imagePoint: quad[bestCorner],
            clientPoint: { x: e.clientX, y: e.clientY },
            isTouch,
          });
          return;
        }
      }

      dragRef.current = {
        type: 'pan',
        downClient: { x: e.clientX, y: e.clientY },
        startTx: view.tx,
        startTy: view.ty,
      };
      return;
    }

    // Measure mode: always allow dragging any existing measurement endpoint with the loupe
    let bestHit: { id: string; end: 'a' | 'b'; pt: Point } | null = null;
    let bestDist = hitRadius;
    for (const m of measurements) {
      for (const end of ['a', 'b'] as const) {
        const d = distance(local, toScreen(m[end]));
        if (d < bestDist) {
          bestDist = d;
          bestHit = { id: m.id, end, pt: m[end] };
        }
      }
    }

    if (bestHit) {
      const existing = measurements.find((m) => m.id === bestHit.id);
      setSelectedId(bestHit.id);
      setDraftStart(null);
      setAimState(null);
      setPreviewEdge(null);
      const clientPoint = { x: e.clientX, y: e.clientY };
      dragRef.current = {
        type: 'endpoint',
        id: bestHit.id,
        end: bestHit.end,
        rawPoint: bestHit.pt,
        clientPoint,
        isTouch,
      };
      const distMm = distancesMm.get(bestHit.id) ?? null;
      if (existing?.kind === 'height' && bestHit.end === 'b' && heightCalibration) {
        const topRes = applyHeightTopSnap(existing.a, bestHit.pt, e.altKey);
        setLoupe({
          imagePoint: topRes ? topRes.projPoint : bestHit.pt,
          snappedPoint: topRes?.snapped.snapped ? topRes.snapped.point : null,
          clientPoint,
          isTouch,
          label: distMm !== null ? formatDistance(distMm, unit) : null,
          snapKind: topRes?.snapped.kind ?? 'none',
          snapTangent: topRes?.snapped.tangent,
          guideRayDir: topRes?.snapped.rayDir,
        });
      } else {
        const snap = applySnap(bestHit.pt, e.altKey);
        setLoupe({
          imagePoint: bestHit.pt,
          snappedPoint: snap.snapped ? snap.point : null,
          clientPoint,
          isTouch,
          label: distMm !== null ? formatDistance(distMm, unit) : null,
          snapKind: snap.kind,
          snapTangent: snap.tangent,
        });
      }
      return;
    }

    if (measureTool === 'edges') {
      const rawImg = clampPoint(toImage(local), photo.width, photo.height);
      const hitEdge = findNearestAutoEdge(
        edgeIndex,
        rawImg,
        AUTO_EDGE_RADIUS_CSS_PX / Math.max(0.1, view.scale),
        quad,
      );
      if (hitEdge) {
        setPreviewEdge(hitEdge);
        dragRef.current = {
          type: 'auto-edge',
          line: hitEdge,
          downClient: { x: e.clientX, y: e.clientY },
          startTx: view.tx,
          startTy: view.ty,
          moved: false,
        };
      } else {
        setPreviewEdge(null);
        dragRef.current = {
          type: 'pan',
          downClient: { x: e.clientX, y: e.clientY },
          startTx: view.tx,
          startTy: view.ty,
        };
      }
      return;
    }

    // Measure -> Points mode: press-and-drag magnifier loupe for BOTH Point 1 and Point 2
    const rawImg = clampPoint(toImage(local), photo.width, photo.height);
    const snapped = applySnap(rawImg, e.altKey);
    const clientPoint = { x: e.clientX, y: e.clientY };

    // Allow repositioning draftStart if user grabs it directly
    if (draftStart && distance(local, toScreen(draftStart)) < hitRadius) {
      setDraftStart(null);
      dragRef.current = {
        type: 'place-p1',
        rawPoint: rawImg,
        currentPoint: snapped.point,
        clientPoint,
        isTouch,
      };
      setAimState({ point: snapped.point, snapKind: snapped.kind, tangent: snapped.tangent });
      setLoupe({
        imagePoint: rawImg,
        snappedPoint: snapped.snapped ? snapped.point : null,
        clientPoint,
        isTouch,
        snapKind: snapped.kind,
        snapTangent: snapped.tangent,
      });
      return;
    }

    if (!draftStart) {
      dragRef.current = {
        type: 'place-p1',
        rawPoint: rawImg,
        currentPoint: snapped.point,
        clientPoint,
        isTouch,
      };
      setAimState({ point: snapped.point, snapKind: snapped.kind, tangent: snapped.tangent });
      setLoupe({
        imagePoint: rawImg,
        snappedPoint: snapped.snapped ? snapped.point : null,
        clientPoint,
        isTouch,
        snapKind: snapped.kind,
        snapTangent: snapped.tangent,
      });
    } else if (measureTool === 'height' && heightCalibration) {
      const topRes = applyHeightTopSnap(draftStart, rawImg, e.altKey);
      if (!topRes) return;
      const { projPoint, snapped: topSnapped } = topRes;
      dragRef.current = {
        type: 'place-p2',
        rawPoint: rawImg,
        currentPoint: topSnapped.point,
        clientPoint,
        isTouch,
      };
      const mm = estimateVerticalHeightMm(heightCalibration, draftStart, topSnapped.point);
      setAimState({
        point: topSnapped.point,
        snapKind: topSnapped.kind,
        tangent: topSnapped.tangent,
        rayDir: topSnapped.rayDir,
      });
      setLoupe({
        imagePoint: projPoint,
        snappedPoint: topSnapped.snapped ? topSnapped.point : null,
        clientPoint,
        isTouch,
        label: mm !== null ? formatDistance(mm, unit) : null,
        snapKind: topSnapped.kind,
        snapTangent: topSnapped.tangent,
        guideRayDir: topSnapped.rayDir,
      });
    } else {
      dragRef.current = {
        type: 'place-p2',
        rawPoint: rawImg,
        currentPoint: snapped.point,
        clientPoint,
        isTouch,
      };
      const mm = calibration ? measureSegmentMm(calibration, draftStart, snapped.point) : null;
      setAimState({ point: snapped.point, snapKind: snapped.kind, tangent: snapped.tangent });
      setLoupe({
        imagePoint: rawImg,
        snappedPoint: snapped.snapped ? snapped.point : null,
        clientPoint,
        isTouch,
        label: mm !== null ? formatDistance(mm, unit) : null,
        snapKind: snapped.kind,
        snapTangent: snapped.tangent,
      });
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const local = getLocalPoint(e);

    if (activePointersRef.current.has(e.pointerId)) {
      activePointersRef.current.set(e.pointerId, local);
    }

    if (activePointersRef.current.size === 2 && pinchStartRef.current) {
      const pts = Array.from(activePointersRef.current.values());
      const curDist = Math.max(1, distance(pts[0], pts[1]));
      const curMid = { x: 0.5 * (pts[0].x + pts[1].x), y: 0.5 * (pts[0].y + pts[1].y) };
      const { dist, midLocal, startView } = pinchStartRef.current;

      const minScale = fitScaleRef.current * 0.55;
      const maxScale = fitScaleRef.current * 14;
      const nextScale = Math.max(minScale, Math.min(maxScale, startView.scale * (curDist / dist)));
      const ratio = nextScale / startView.scale;

      setView({
        scale: nextScale,
        tx: curMid.x - (midLocal.x - startView.tx) * ratio,
        ty: curMid.y - (midLocal.y - startView.ty) * ratio,
      });
      return;
    }

    const drag = dragRef.current;
    if (!drag) {
      if (mode === 'measure' && e.pointerType === 'mouse') {
        const rawImg = clampPoint(toImage(local), photo.width, photo.height);
        if (measureTool === 'edges') {
          const hitEdge = findNearestAutoEdge(
            edgeIndex,
            rawImg,
            AUTO_EDGE_RADIUS_CSS_PX / Math.max(0.1, view.scale),
            quad,
          );
          setPreviewEdge(hitEdge);
          if (hoverPoint) setHoverPoint(null);
        } else if (draftStart) {
          if (measureTool === 'height' && heightCalibration) {
            const topRes = applyHeightTopSnap(draftStart, rawImg, e.altKey);
            if (topRes) {
              setHoverPoint({
                point: topRes.snapped.point,
                snapKind: topRes.snapped.kind,
                tangent: topRes.snapped.tangent,
                rayDir: topRes.snapped.rayDir,
              });
            }
          } else {
            const snapped = applySnap(rawImg, e.altKey);
            setHoverPoint({ point: snapped.point, snapKind: snapped.kind, tangent: snapped.tangent });
          }
        } else if (hoverPoint) {
          setHoverPoint(null);
        }
      }
      return;
    }

    const isTouch = e.pointerType === 'touch';

    if (drag.type === 'corner') {
      if (!quad) return;
      const nextImg = clampPoint(toImage(local), photo.width, photo.height);
      const nextQuad: Quad = [quad[0], quad[1], quad[2], quad[3]];
      nextQuad[drag.index] = nextImg;
      if (isConvexQuad(nextQuad)) {
        setDetection((prev) => applyManualQuadEdit(prev, nextQuad));
        setLoupe({
          imagePoint: nextImg,
          clientPoint: { x: e.clientX, y: e.clientY },
          isTouch,
        });
      }
      return;
    }

    if (drag.type === 'endpoint' || drag.type === 'place-p1' || drag.type === 'place-p2') {
      const rawImg = clampPoint(toImage(local), photo.width, photo.height);
      applyDragSnap(drag, rawImg, { x: e.clientX, y: e.clientY }, isTouch, e.altKey);
      return;
    }

    if (drag.type === 'auto-edge') {
      const dx = e.clientX - drag.downClient.x;
      const dy = e.clientY - drag.downClient.y;
      if (!drag.moved && Math.hypot(dx, dy) > 12) {
        drag.moved = true;
        drag.line = null;
        setPreviewEdge(null);
      }
      if (drag.moved) {
        setView((prev) => ({
          ...prev,
          tx: drag.startTx + dx,
          ty: drag.startTy + dy,
        }));
      }
      return;
    }

    if (drag.type === 'pan') {
      const dx = e.clientX - drag.downClient.x;
      const dy = e.clientY - drag.downClient.y;
      setView((prev) => ({
        ...prev,
        tx: drag.startTx + dx,
        ty: drag.startTy + dy,
      }));
    }
  };

  const finishPointer = (e: React.PointerEvent<HTMLCanvasElement>, cancelled = false) => {
    activePointersRef.current.delete(e.pointerId);
    if (activePointersRef.current.size < 2) {
      pinchStartRef.current = null;
    }

    const drag = dragRef.current;
    dragRef.current = null;
    setLoupe(null);
    setAimState(null);

    if (cancelled || !drag) {
      setPreviewEdge(null);
      return;
    }

    if (drag.type === 'corner') {
      setDetection((prev) =>
        prev.quad ? applyManualQuadEdit(prev, orderCornersLongEdgeFirst(prev.quad)) : prev,
      );
      return;
    }

    if (drag.type === 'place-p1') {
      if (measureTool === 'height' && heightCalibration) {
        if (!backprojectPointToCardPlane(heightCalibration, drag.currentPoint)) {
          setResnapFeedback('Place base on surface');
          if (resnapTimeoutRef.current !== null) {
            window.clearTimeout(resnapTimeoutRef.current);
          }
          resnapTimeoutRef.current = window.setTimeout(() => {
            resnapTimeoutRef.current = null;
            setResnapFeedback(null);
          }, 2200);
          return;
        }
      }
      setDraftStart(drag.currentPoint);
      return;
    }

    if (drag.type === 'place-p2') {
      if (draftStart && distance(toScreen(draftStart), toScreen(drag.currentPoint)) >= 4) {
        const id = `m-${nextMeasurementId++}`;
        const kind = measureTool === 'height' ? 'height' : 'planar';
        setMeasurements((prev) => [...prev, { id, a: draftStart, b: drag.currentPoint, kind }]);
        setSelectedId(id);
      }
      setDraftStart(null);
      setHoverPoint(null);
      return;
    }

    if (drag.type === 'auto-edge') {
      if (!drag.moved && drag.line) {
        const id = `m-${nextMeasurementId++}`;
        setMeasurements((prev) => [...prev, { id, a: drag.line!.a, b: drag.line!.b }]);
        setSelectedId(id);
      }
      setPreviewEdge(null);
    }
  };

  const handleSaveImage = () => {
    if (!quad) return;
    const out = document.createElement('canvas');
    out.width = photo.width;
    out.height = photo.height;
    const ctx = out.getContext('2d');
    if (!ctx) return;

    ctx.drawImage(photo.canvas, 0, 0);

    const scaleBase = Math.max(photo.width, photo.height) / 1000;
    const strokeUnit = Math.max(1.5, scaleBase * 2.5);

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(quad[0].x, quad[0].y);
    for (let i = 1; i < 4; i++) ctx.lineTo(quad[i].x, quad[i].y);
    ctx.closePath();
    ctx.setLineDash([strokeUnit * 3, strokeUnit * 3]);
    ctx.lineWidth = strokeUnit * 1.4;
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.5)';
    ctx.stroke();
    ctx.lineWidth = strokeUnit * 0.7;
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.85)';
    ctx.stroke();
    ctx.restore();

    const fontSize = Math.round(Math.max(14, scaleBase * 22));
    for (const m of measurements) {
      const distMm = distancesMm.get(m.id) ?? null;

      if (m.kind === 'height') {
        drawHeightMeasurement(
          ctx,
          m.a,
          m.b,
          distMm !== null ? formatDistance(distMm, unit) : null,
          fontSize,
          Math.max(1, strokeUnit * 0.5),
          false,
        );
        continue;
      }

      ctx.save();
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(m.a.x, m.a.y);
      ctx.lineTo(m.b.x, m.b.y);
      ctx.lineWidth = strokeUnit * 2.2;
      ctx.strokeStyle = 'rgba(0, 0, 0, 0.75)';
      ctx.stroke();
      ctx.lineWidth = strokeUnit * 1.05;
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();

      for (const ep of [m.a, m.b]) {
        ctx.beginPath();
        ctx.arc(ep.x, ep.y, strokeUnit * 2.6, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(17, 17, 17, 0.9)';
        ctx.fill();
        ctx.lineWidth = strokeUnit * 0.9;
        ctx.strokeStyle = '#ffffff';
        ctx.stroke();
      }
      ctx.restore();

      if (distMm !== null) {
        const mx = 0.5 * (m.a.x + m.b.x);
        const my = 0.5 * (m.a.y + m.b.y);
        const dx = m.b.x - m.a.x;
        const dy = m.b.y - m.a.y;
        const len = Math.hypot(dx, dy) || 1;
        let nx = -dy / len;
        let ny = dx / len;
        if (ny > 0) {
          nx = -nx;
          ny = -ny;
        }
        drawPillLabel(
          ctx,
          formatDistance(distMm, unit),
          mx + nx * fontSize * 1.4,
          my + ny * fontSize * 1.4,
          fontSize,
          false,
        );
      }
    }

    out.toBlob((blob) => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'card-scale-measurement.png';
      a.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    }, 'image/png');
  };

  const statusMessage =
    mode === 'card'
      ? getCardStatusCopy(detection.phase, resnapFeedback)
      : resnapFeedback
        ? resnapFeedback
        : measureTool === 'edges'
          ? 'Tap an edge'
          : measureTool === 'height'
            ? draftStart
              ? 'Drag up to top'
              : 'Place base'
            : draftStart
              ? 'Place second point'
              : 'Place first point';

  const heightNotices = useMemo(() => {
    if (mode !== 'measure' || measureTool !== 'height' || !heightCalibration) return [];
    const items: Array<{
      id: string;
      tone: 'severe' | 'warn' | 'info';
      text: string;
      showCaptureCta?: boolean;
    }> = [];

    if (heightCalibration.nearTopDown) {
      items.push({
        id: 'top-down',
        tone: 'severe',
        text: 'Too overhead · shoot from a lower angle',
      });
    }

    if (!heightCalibration.hasGravitySensor) {
      items.push({
        id: 'no-tilt',
        tone: 'warn',
        text: 'No tilt data · lower accuracy',
        showCaptureCta: hasWebCamera && Boolean(onReplacePhoto),
      });
    }

    const isUploadedPhoto =
      heightCalibration.gravitySource !== 'gravity-sensor' &&
      heightCalibration.gravitySource !== 'device-orientation';
    if (heightCalibration.missingExifFocal && isUploadedPhoto) {
      items.push({
        id: 'missing-lens',
        tone: 'warn',
        text: 'No lens info · lower accuracy',
      });
    }

    if (heightCalibration.slantedSurface) {
      items.push({
        id: 'slanted-surface',
        tone: 'info',
        text: 'Surface tilted · using card angle',
      });
    }

    return items;
  }, [mode, measureTool, heightCalibration, hasWebCamera, onReplacePhoto]);

  const heightNoticeSeverity: 'severe' | 'warn' | null = useMemo(() => {
    if (heightNotices.length === 0 || !heightCalibration) return null;
    if (
      heightCalibration.nearTopDown ||
      (!heightCalibration.hasGravitySensor && heightCalibration.missingExifFocal)
    ) {
      return 'severe';
    }
    return 'warn';
  }, [heightNotices, heightCalibration]);

  const detectingCopy =
    detection.phase === 'loading' || detection.phase === 'detecting'
      ? getDetectingCopy(detection.phase)
      : null;

  return (
    <div className="workspace" data-detection-phase={detection.phase}>
      <header className="topbar">
        <button type="button" className="btn-ghost" onClick={onResetPhoto}>
          New photo
        </button>

        <div className="segmented" role="tablist" aria-label="Workspace mode">
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'card'}
            className={`seg-btn ${mode === 'card' ? 'active' : ''}`}
            onClick={() => {
              setMode('card');
              setDraftStart(null);
              setAimState(null);
              setHoverPoint(null);
              setPreviewEdge(null);
              setResnapFeedback(null);
            }}
          >
            Card
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'measure'}
            className={`seg-btn ${mode === 'measure' ? 'active' : ''}`}
            disabled={detecting || !calibration}
            onClick={() => {
              setMode('measure');
              setResnapFeedback(null);
            }}
          >
            Measure
          </button>
        </div>

        <div className="segmented segmented-units" role="group" aria-label="Units">
          {(['cm', 'mm', 'in'] as const).map((u) => (
            <button
              key={u}
              type="button"
              className={`seg-btn ${unit === u ? 'active' : ''}`}
              onClick={() => setUnit(u)}
            >
              {u}
            </button>
          ))}
        </div>
      </header>

      <div className="stage" ref={stageRef}>
        <canvas
          ref={canvasRef}
          className={`stage-canvas ${mode === 'measure' ? 'cursor-crosshair' : ''}`}
          onContextMenu={(e) => e.preventDefault()}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={(e) => finishPointer(e, false)}
          onPointerCancel={(e) => finishPointer(e, true)}
          onPointerLeave={() => {
            setHoverPoint(null);
            if (!dragRef.current) setPreviewEdge(null);
          }}
        />

        {detectingCopy ? (
          <div className="detect-overlay" aria-live="polite" role="status">
            <div className="detect-scan-beam" aria-hidden="true" />
            <div className="detect-pill">
              <span className="detect-spinner" aria-hidden="true" />
              <div className="detect-copy">
                <span className="detect-title">{detectingCopy.title}</span>
                <span className="detect-subtitle">{detectingCopy.subtitle}</span>
              </div>
            </div>
          </div>
        ) : null}

        {!detecting ? (
          <div className="stage-hud-top">
            <div className="hud-row">
              <div
                className={`status-pill ${
                  mode === 'card' && detection.phase === 'not-found' && !resnapFeedback
                    ? 'is-fallback'
                    : ''
                }`}
                role="status"
                aria-live="polite"
              >
                {mode === 'card' && detection.phase === 'not-found' && !resnapFeedback ? (
                  <span className="status-dot-fallback" aria-hidden="true" />
                ) : null}
                <span>{statusMessage}</span>
              </div>
              {mode === 'measure' && draftStart ? (
                <button
                  type="button"
                  className="hud-chip"
                  onClick={() => {
                    setDraftStart(null);
                    setAimState(null);
                    setHoverPoint(null);
                  }}
                >
                  Cancel
                </button>
              ) : null}
            </div>

            {mode === 'measure' ? (
              <div className="measure-controls" role="toolbar" aria-label="Measurement tools">
                <div className="segmented segmented-hud" role="group" aria-label="Tool">
                  <button
                    type="button"
                    className={`seg-btn ${measureTool === 'points' ? 'active' : ''}`}
                    aria-pressed={measureTool === 'points'}
                    onClick={() => {
                      setMeasureTool('points');
                      setPreviewEdge(null);
                      setDraftStart(null);
                      setAimState(null);
                      setHoverPoint(null);
                    }}
                  >
                    Points
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${measureTool === 'edges' ? 'active' : ''}`}
                    aria-pressed={measureTool === 'edges'}
                    onClick={() => {
                      setMeasureTool('edges');
                      setDraftStart(null);
                      setAimState(null);
                      setHoverPoint(null);
                    }}
                  >
                    Edges
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${measureTool === 'height' ? 'active' : ''}`}
                    aria-pressed={measureTool === 'height'}
                    disabled={!heightCalibration}
                    onClick={() => {
                      setMeasureTool('height');
                      setPreviewEdge(null);
                      setDraftStart(null);
                      setAimState(null);
                      setHoverPoint(null);
                    }}
                  >
                    Height
                  </button>
                </div>

                {shouldShowSnapToggle(mode, measureTool) ? (
                  <button
                    type="button"
                    className={`snap-pill ${snapEnabled ? 'active' : 'is-off'}`}
                    aria-pressed={snapEnabled}
                    title={
                      snapEnabled
                        ? 'Edge and corner snap is on (hold Alt while dragging to bypass)'
                        : 'Edge and corner snap is off'
                    }
                    onClick={toggleSnap}
                  >
                    <span className="snap-dot" aria-hidden="true" />
                    <span>{snapEnabled ? 'Snap on' : 'Snap off'}</span>
                  </button>
                ) : null}
              </div>
            ) : null}
          </div>
        ) : null}

        {!detecting && heightNotices.length > 0 && heightNoticeSeverity ? (
          <div className="height-notice-dock">
            {heightNoticeCollapsed ? (
              <button
                type="button"
                className={`height-info-btn is-${heightNoticeSeverity}`}
                data-severity={heightNoticeSeverity}
                aria-label="Show height accuracy notices"
                aria-expanded={false}
                onClick={() => setHeightNoticeCollapsed(false)}
              >
                <span className="height-info-dot" aria-hidden="true" />
                <span className="height-info-label">Accuracy</span>
              </button>
            ) : (
              <div
                className={`height-notice-card is-${heightNoticeSeverity}`}
                data-severity={heightNoticeSeverity}
                role="note"
                aria-label="Height accuracy notices"
              >
                <div className="height-notice-list">
                  {heightNotices.map((notice) => (
                    <div
                      key={notice.id}
                      className={`height-notice-item is-${notice.tone}`}
                      data-height-warning={notice.id}
                    >
                      <span className="height-notice-dot" aria-hidden="true" />
                      <div className="height-notice-body">
                        <p className="height-notice-text">{notice.text}</p>
                        {notice.showCaptureCta ? (
                          <button
                            type="button"
                            className="height-notice-cta"
                            onClick={() => {
                              void requestTiltSensorPermission();
                              setTiltCameraOpen(true);
                            }}
                          >
                            Use Web Capture
                          </button>
                        ) : null}
                      </div>
                    </div>
                  ))}
                </div>
                <button
                  type="button"
                  className="height-notice-dismiss"
                  aria-label="Collapse height notices"
                  aria-expanded={true}
                  onClick={() => setHeightNoticeCollapsed(true)}
                >
                  ×
                </button>
              </div>
            )}
          </div>
        ) : null}

        <div className="zoom-controls" aria-label="Zoom controls">
          <button
            type="button"
            className="zoom-btn"
            aria-label="Zoom in"
            onClick={() =>
              zoomAt(1.35, { x: stageSize.width * 0.5, y: stageSize.height * 0.5 })
            }
          >
            +
          </button>
          <button
            type="button"
            className="zoom-btn"
            aria-label="Zoom out"
            onClick={() =>
              zoomAt(1 / 1.35, { x: stageSize.width * 0.5, y: stageSize.height * 0.5 })
            }
          >
            −
          </button>
          <button
            type="button"
            className="zoom-btn zoom-btn-reset"
            aria-label="Reset view"
            onClick={() => fitToStage(stageSize.width, stageSize.height)}
          >
            Fit
          </button>
        </div>

        {loupe ? (
          <Loupe
            sourceCanvas={photo.canvas}
            imagePoint={loupe.imagePoint}
            snappedPoint={loupe.snappedPoint}
            clientPoint={loupe.clientPoint}
            isTouch={loupe.isTouch}
            label={loupe.label}
            snapKind={loupe.snapKind}
            snapTangent={loupe.snapTangent}
            guideRayDir={loupe.guideRayDir}
          />
        ) : null}
      </div>

      {mode === 'card' ? (
        <div className="bottom-bar">
          {detecting ? (
            <p className="bottom-bar-hint">Finding card…</p>
          ) : (
            <>
              <button
                type="button"
                className="btn-secondary"
                onClick={handleResnap}
                disabled={!quad}
              >
                Re-snap
              </button>
              <button
                type="button"
                className="btn-primary"
                onClick={() => {
                  setMode('measure');
                  setResnapFeedback(null);
                }}
                disabled={!calibration}
              >
                Measure
              </button>
            </>
          )}
        </div>
      ) : (
        <MeasurementDrawer
          measurements={measurements}
          distancesMm={distancesMm}
          selectedId={selectedId}
          unit={unit}
          emptyHint={
            measureTool === 'height'
              ? 'Place base, drag to top'
              : 'Tap two points'
          }
          onSelect={(id) => setSelectedId(id)}
          onDelete={(id) => {
            setMeasurements((prev) => prev.filter((m) => m.id !== id));
            setSelectedId((prev) => (prev === id ? null : prev));
          }}
          onClearAll={() => {
            setMeasurements([]);
            setSelectedId(null);
            setDraftStart(null);
            setAimState(null);
          }}
          onSaveImage={handleSaveImage}
        />
      )}

      {tiltCameraOpen && onReplacePhoto ? (
        <CameraModal
          onCapture={(nextPhoto) => {
            setTiltCameraOpen(false);
            onReplacePhoto(nextPhoto);
          }}
          onClose={() => setTiltCameraOpen(false)}
        />
      ) : null}
    </div>
  );
}
