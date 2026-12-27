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
import { refineCardQuad } from '../geometry/refine';
import { formatDistance, type Measurement, type Point, type Quad, type Unit } from '../geometry/types';
import { detectCardInCanvas, isCardDetectorReady } from '../ml/cardDetector';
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
  getSnapPillState,
  isSnapActive,
  readSnapSettings,
  resolveLoupeSnap,
  shouldShowSnapToggle,
  toggleSnapMaster,
  toggleSnapTarget,
  writeSnapSettings,
  type MeasureTool,
  type SnapSettings,
  type SnapTargetKey,
  type WorkspaceMode,
} from './loupeSnap';
import { MeasurementDrawer } from './MeasurementDrawer';

interface WorkspaceProps {
  photo: LoadedPhoto;
  onResetPhoto: () => void;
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
}

interface AimState {
  point: Point;
  snapKind: SnapKind;
  tangent?: Point;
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

let nextMeasurementId = 1;

export function Workspace({ photo, onResetPhoto }: WorkspaceProps) {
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
  const [snapSettings, setSnapSettings] = useState<SnapSettings>(() => readSnapSettings());
  const [snapMenuOpen, setSnapMenuOpen] = useState(false);
  const [unit, setUnit] = useState<Unit>('cm');
  const [resnapFeedback, setResnapFeedback] = useState<string | null>(null);
  const [fontReadyTick, setFontReadyTick] = useState(0);
  const resnapTimeoutRef = useRef<number | null>(null);
  const snapControlRef = useRef<HTMLDivElement | null>(null);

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

  const edgeIndex = useMemo(() => buildEdgeSnapIndex(photo.canvas), [photo]);
  const objectEdges = useMemo(
    () => (quad ? getObjectEdgeLines(edgeIndex, quad) : []),
    [edgeIndex, quad],
  );

  const distancesMm = useMemo(() => {
    const map = new Map<string, number | null>();
    if (!calibration) return map;
    for (const m of measurements) {
      map.set(m.id, measureSegmentMm(calibration, m.a, m.b));
    }
    return map;
  }, [calibration, measurements]);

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
    setSnapMenuOpen(false);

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

  const handleToggleSnapMaster = useCallback(() => {
    setSnapSettings((prev) => {
      const next = toggleSnapMaster(prev);
      writeSnapSettings(next);
      return next;
    });
  }, []);

  const handleToggleSnapTarget = useCallback((target: SnapTargetKey) => {
    setSnapSettings((prev) => {
      const next = toggleSnapTarget(prev, target);
      writeSnapSettings(next);
      return next;
    });
  }, []);

  // Dismiss the Snap target popover on outside click/tap.
  useEffect(() => {
    if (!snapMenuOpen) return;
    const onPointerDown = (e: PointerEvent) => {
      const container = snapControlRef.current;
      if (container && e.target instanceof Node && !container.contains(e.target)) {
        setSnapMenuOpen(false);
      }
    };
    document.addEventListener('pointerdown', onPointerDown);
    return () => document.removeEventListener('pointerdown', onPointerDown);
  }, [snapMenuOpen]);

  // Close the Snap target popover whenever it is no longer visible.
  useEffect(() => {
    if (!shouldShowSnapToggle(mode, measureTool)) {
      setSnapMenuOpen(false);
    }
  }, [mode, measureTool]);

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
        snapEnabled: snapSettings.enabled,
        snapTargets: snapSettings.targets,
        altKey,
        viewScale: view.scale,
        imageWidth: photo.width,
        imageHeight: photo.height,
      }),
    [snapSettings, edgeIndex, view.scale, photo.width, photo.height],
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
    [applySnap, calibration, draftStart, unit],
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
        if (snapMenuOpen) {
          setSnapMenuOpen(false);
          return;
        }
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
  }, [mode, selectedId, applyDragSnap, snapMenuOpen]);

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
    toScreen,
    fontReadyTick,
  ]);

  const getLocalPoint = (e: React.PointerEvent<HTMLCanvasElement>): Point => {
    const rect = e.currentTarget.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (snapMenuOpen) {
      setSnapMenuOpen(false);
      return;
    }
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
          const snapped = applySnap(rawImg, e.altKey);
          setHoverPoint({ point: snapped.point, snapKind: snapped.kind, tangent: snapped.tangent });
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
      setDraftStart(drag.currentPoint);
      return;
    }

    if (drag.type === 'place-p2') {
      if (draftStart && distance(toScreen(draftStart), toScreen(drag.currentPoint)) >= 4) {
        const id = `m-${nextMeasurementId++}`;
        setMeasurements((prev) => [...prev, { id, a: draftStart, b: drag.currentPoint }]);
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
          : draftStart
            ? 'Place second point'
            : 'Place first point';

  const detectingCopy =
    detection.phase === 'loading' || detection.phase === 'detecting'
      ? getDetectingCopy(detection.phase)
      : null;

  const snapPill = getSnapPillState(snapSettings);
  const snapMasterActive = isSnapActive(snapSettings);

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
                </div>

                {shouldShowSnapToggle(mode, measureTool) ? (
                  <div className="snap-control" ref={snapControlRef}>
                    <button
                      type="button"
                      className={`snap-pill ${snapPill.active ? 'active' : 'is-off'} ${
                        snapMenuOpen ? 'is-open' : ''
                      }`}
                      aria-haspopup="true"
                      aria-expanded={snapMenuOpen}
                      aria-controls="snap-settings-popover"
                      title={snapPill.tooltip}
                      onClick={() => setSnapMenuOpen((open) => !open)}
                    >
                      <span className="snap-dot" aria-hidden="true" />
                      <span>{snapPill.label}</span>
                      <svg
                        className={`snap-chevron ${snapMenuOpen ? 'rotated' : ''}`}
                        width="12"
                        height="12"
                        viewBox="0 0 12 12"
                        fill="none"
                        aria-hidden="true"
                      >
                        <path
                          d="M3 4.5L6 7.5L9 4.5"
                          stroke="currentColor"
                          strokeWidth="1.5"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        />
                      </svg>
                    </button>

                    {snapMenuOpen ? (
                      <div
                        id="snap-settings-popover"
                        className="snap-popover"
                        role="group"
                        aria-label="Snap targets"
                      >
                        <button
                          type="button"
                          role="switch"
                          aria-checked={snapMasterActive}
                          className="snap-menu-row snap-menu-master"
                          onClick={handleToggleSnapMaster}
                        >
                          <span className="snap-menu-label">Snap</span>
                          <span
                            className={`snap-switch ${snapMasterActive ? 'is-on' : ''}`}
                            aria-hidden="true"
                          >
                            <span className="snap-switch-thumb" />
                          </span>
                        </button>

                        <div className="snap-menu-divider" role="separator" />

                        <button
                          type="button"
                          role="switch"
                          aria-checked={snapSettings.targets.corners}
                          className={`snap-menu-row ${!snapMasterActive ? 'is-muted' : ''}`}
                          onClick={() => handleToggleSnapTarget('corners')}
                        >
                          <span className="snap-menu-item-info">
                            <svg
                              className="snap-menu-icon"
                              width="14"
                              height="14"
                              viewBox="0 0 14 14"
                              fill="none"
                              aria-hidden="true"
                            >
                              <path
                                d="M7 2.25L11.75 7L7 11.75L2.25 7L7 2.25Z"
                                stroke="currentColor"
                                strokeWidth="1.4"
                                strokeLinejoin="round"
                              />
                            </svg>
                            <span className="snap-menu-label">Corners</span>
                          </span>
                          <span
                            className={`snap-switch ${
                              snapSettings.targets.corners ? 'is-on' : ''
                            }`}
                            aria-hidden="true"
                          >
                            <span className="snap-switch-thumb" />
                          </span>
                        </button>

                        <button
                          type="button"
                          role="switch"
                          aria-checked={snapSettings.targets.edges}
                          className={`snap-menu-row ${!snapMasterActive ? 'is-muted' : ''}`}
                          onClick={() => handleToggleSnapTarget('edges')}
                        >
                          <span className="snap-menu-item-info">
                            <svg
                              className="snap-menu-icon"
                              width="14"
                              height="14"
                              viewBox="0 0 14 14"
                              fill="none"
                              aria-hidden="true"
                            >
                              <path
                                d="M2.5 11.5L11.5 2.5"
                                stroke="currentColor"
                                strokeWidth="1.5"
                                strokeLinecap="round"
                              />
                              <circle cx="7" cy="7" r="2" fill="currentColor" />
                            </svg>
                            <span className="snap-menu-label">Edges</span>
                          </span>
                          <span
                            className={`snap-switch ${
                              snapSettings.targets.edges ? 'is-on' : ''
                            }`}
                            aria-hidden="true"
                          >
                            <span className="snap-switch-thumb" />
                          </span>
                        </button>
                      </div>
                    ) : null}
                  </div>
                ) : null}
              </div>
            ) : null}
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
    </div>
  );
}
