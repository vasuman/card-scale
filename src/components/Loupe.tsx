import { useEffect, useRef } from 'react';
import type { SnapKind } from '../geometry/edgeSnap';
import type { Point } from '../geometry/types';
import { getLoupeTargetCanvasPoint } from './loupeSnap';

interface LoupeProps {
  sourceCanvas: HTMLCanvasElement;
  imagePoint: Point;
  snappedPoint?: Point | null;
  clientPoint: Point;
  isTouch: boolean;
  label?: string | null;
  snapKind?: SnapKind;
  snapTangent?: Point | null;
  guideRayDir?: Point | null;
}

const LOUPE_SIZE = 136;
const ZOOM_FACTOR = 3.5;

export function Loupe({
  sourceCanvas,
  imagePoint,
  snappedPoint,
  clientPoint,
  isTouch,
  label,
  snapKind = 'none',
  snapTangent,
  guideRayDir,
}: LoupeProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const pxSize = Math.round(LOUPE_SIZE * dpr);
    if (canvas.width !== pxSize || canvas.height !== pxSize) {
      canvas.width = pxSize;
      canvas.height = pxSize;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = '#141414';
    ctx.fillRect(0, 0, LOUPE_SIZE, LOUPE_SIZE);

    const srcRadius = LOUPE_SIZE / (2 * ZOOM_FACTOR);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(
      sourceCanvas,
      imagePoint.x - srcRadius,
      imagePoint.y - srcRadius,
      srcRadius * 2,
      srcRadius * 2,
      0,
      0,
      LOUPE_SIZE,
      LOUPE_SIZE,
    );

    const c = LOUPE_SIZE * 0.5;
    const isSnapped = snapKind !== 'none';
    const target = isSnapped
      ? getLoupeTargetCanvasPoint(imagePoint, snappedPoint, LOUPE_SIZE, ZOOM_FACTOR)
      : { x: c, y: c };
    const txPos = target.x;
    const tyPos = target.y;
    const offsetDist = Math.hypot(txPos - c, tyPos - c);

    // Draw constrained vertical ray guide inside the loupe in Height mode
    if (guideRayDir) {
      const rLen = Math.hypot(guideRayDir.x, guideRayDir.y);
      if (rLen > 1e-6) {
        const rx = (guideRayDir.x / rLen) * (LOUPE_SIZE * 0.65);
        const ry = (guideRayDir.y / rLen) * (LOUPE_SIZE * 0.65);
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(txPos - rx, tyPos - ry);
        ctx.lineTo(txPos + rx, tyPos + ry);
        ctx.strokeStyle = 'rgba(0, 0, 0, 0.72)';
        ctx.lineWidth = 3.2;
        ctx.stroke();
        ctx.strokeStyle = 'rgba(125, 211, 252, 0.95)';
        ctx.lineWidth = 1.4;
        ctx.stroke();
        ctx.restore();
      }
    }

    // Highlight snapped edge axis passing through the snapped target point
    if (snapKind === 'edge' && snapTangent) {
      const len = Math.hypot(snapTangent.x, snapTangent.y);
      if (len > 1e-6) {
        const tx = (snapTangent.x / len) * (LOUPE_SIZE * 0.55);
        const ty = (snapTangent.y / len) * (LOUPE_SIZE * 0.55);
        ctx.save();
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(txPos - tx, tyPos - ty);
        ctx.lineTo(txPos + tx, tyPos + ty);
        ctx.strokeStyle = 'rgba(0, 0, 0, 0.72)';
        ctx.lineWidth = 4;
        ctx.stroke();
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.95)';
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.restore();
      }
    }

    // Show a subtle tether and raw pointer marker when snapped away from center
    if (isSnapped && offsetDist > 3) {
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(c, c);
      ctx.lineTo(txPos, tyPos);
      ctx.strokeStyle = 'rgba(0, 0, 0, 0.65)';
      ctx.lineWidth = 2.4;
      ctx.stroke();
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.75)';
      ctx.lineWidth = 1.1;
      ctx.stroke();
      ctx.restore();
    }

    if (isSnapped && offsetDist > 1.5) {
      ctx.save();
      ctx.beginPath();
      ctx.arc(c, c, 2.5, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(255, 255, 255, 0.78)';
      ctx.fill();
      ctx.lineWidth = 1.4;
      ctx.strokeStyle = 'rgba(0, 0, 0, 0.75)';
      ctx.stroke();
      ctx.restore();
    }

    const gap = snapKind === 'corner' ? 8 : 6;
    const arm = 18;

    const drawCrosshair = (color: string, width: number) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(txPos - arm, tyPos);
      ctx.lineTo(txPos - gap, tyPos);
      ctx.moveTo(txPos + gap, tyPos);
      ctx.lineTo(txPos + arm, tyPos);
      ctx.moveTo(txPos, tyPos - arm);
      ctx.lineTo(txPos, tyPos - gap);
      ctx.moveTo(txPos, tyPos + gap);
      ctx.lineTo(txPos, tyPos + arm);
      ctx.stroke();

      if (snapKind === 'corner') {
        const d = 6.5;
        ctx.beginPath();
        ctx.moveTo(txPos, tyPos - d);
        ctx.lineTo(txPos + d, tyPos);
        ctx.lineTo(txPos, tyPos + d);
        ctx.lineTo(txPos - d, tyPos);
        ctx.closePath();
        ctx.stroke();
      } else {
        ctx.beginPath();
        ctx.arc(txPos, tyPos, 2.2, 0, Math.PI * 2);
        ctx.stroke();
      }
    };

    if (isSnapped) {
      const ringRadius = snapKind === 'corner' ? 11.5 : 9.5;
      ctx.save();
      ctx.beginPath();
      ctx.arc(txPos, tyPos, ringRadius, 0, Math.PI * 2);
      ctx.strokeStyle = 'rgba(0, 0, 0, 0.72)';
      ctx.lineWidth = 3.2;
      ctx.stroke();
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.92)';
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.restore();
    }

    drawCrosshair('rgba(0, 0, 0, 0.8)', 3);
    drawCrosshair('#ffffff', 1.4);

    ctx.restore();
  }, [sourceCanvas, imagePoint, snappedPoint, snapKind, snapTangent, guideRayDir]);

  const vw = typeof window !== 'undefined' ? window.innerWidth : 800;
  const vh = typeof window !== 'undefined' ? window.innerHeight : 600;
  const margin = 16;

  // Offset comfortably above touch points so the user's thumb never blocks the crosshair.
  const yOffset = isTouch ? LOUPE_SIZE * 0.5 + 72 : LOUPE_SIZE * 0.5 + 38;
  let left = clientPoint.x - LOUPE_SIZE * 0.5;
  let top = clientPoint.y - LOUPE_SIZE * 0.5 - yOffset;

  if (top < margin + 48) {
    if (isTouch) {
      top = Math.max(margin + 48, clientPoint.y - LOUPE_SIZE * 0.5);
      left =
        clientPoint.x > vw * 0.5
          ? clientPoint.x - LOUPE_SIZE - 58
          : clientPoint.x + 58;
    } else {
      top = clientPoint.y + 38;
    }
  }

  left = Math.max(margin, Math.min(vw - LOUPE_SIZE - margin, left));
  top = Math.max(margin, Math.min(vh - LOUPE_SIZE - margin, top));

  const snapTag = snapKind === 'corner' ? 'Corner' : snapKind === 'edge' ? 'Edge' : null;
  const isSnapped = snapKind !== 'none' && Boolean(snappedPoint);

  return (
    <div
      className={`loupe ${snapKind !== 'none' ? `loupe-${snapKind}` : ''}`}
      data-snap={snapKind}
      data-guide-ray={guideRayDir ? 'vertical' : undefined}
      data-image-x={imagePoint.x.toFixed(2)}
      data-image-y={imagePoint.y.toFixed(2)}
      data-snap-x={isSnapped && snappedPoint ? snappedPoint.x.toFixed(2) : undefined}
      data-snap-y={isSnapped && snappedPoint ? snappedPoint.y.toFixed(2) : undefined}
      style={{
        width: LOUPE_SIZE,
        height: LOUPE_SIZE,
        transform: `translate3d(${Math.round(left)}px, ${Math.round(top)}px, 0)`,
      }}
      aria-hidden="true"
    >
      <canvas ref={canvasRef} className="loupe-canvas" />
      {snapTag ? <div className="loupe-snap-tag">{snapTag}</div> : null}
      {label ? <div className="loupe-label">{label}</div> : null}
    </div>
  );
}
