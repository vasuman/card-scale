import { useEffect, useRef } from 'react';
import type { SnapKind } from '../geometry/edgeSnap';
import type { Point } from '../geometry/types';

interface LoupeProps {
  sourceCanvas: HTMLCanvasElement;
  imagePoint: Point;
  clientPoint: Point;
  isTouch: boolean;
  label?: string | null;
  snapKind?: SnapKind;
  snapTangent?: Point | null;
}

const LOUPE_SIZE = 136;
const ZOOM_FACTOR = 3.5;

export function Loupe({
  sourceCanvas,
  imagePoint,
  clientPoint,
  isTouch,
  label,
  snapKind = 'none',
  snapTangent,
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

    // Highlight snapped edge axis right across the loupe
    if (snapKind === 'edge' && snapTangent) {
      const len = Math.hypot(snapTangent.x, snapTangent.y);
      if (len > 1e-6) {
        const tx = (snapTangent.x / len) * (LOUPE_SIZE * 0.42);
        const ty = (snapTangent.y / len) * (LOUPE_SIZE * 0.42);
        ctx.save();
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(c - tx, c - ty);
        ctx.lineTo(c + tx, c + ty);
        ctx.strokeStyle = 'rgba(0, 0, 0, 0.72)';
        ctx.lineWidth = 4;
        ctx.stroke();
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.95)';
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.restore();
      }
    }

    const gap = snapKind === 'corner' ? 8 : 6;
    const arm = 18;

    const drawCrosshair = (color: string, width: number) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(c - arm, c);
      ctx.lineTo(c - gap, c);
      ctx.moveTo(c + gap, c);
      ctx.lineTo(c + arm, c);
      ctx.moveTo(c, c - arm);
      ctx.lineTo(c, c - gap);
      ctx.moveTo(c, c + gap);
      ctx.lineTo(c, c + arm);
      ctx.stroke();

      if (snapKind === 'corner') {
        const d = 6.5;
        ctx.beginPath();
        ctx.moveTo(c, c - d);
        ctx.lineTo(c + d, c);
        ctx.lineTo(c, c + d);
        ctx.lineTo(c - d, c);
        ctx.closePath();
        ctx.stroke();
      } else {
        ctx.beginPath();
        ctx.arc(c, c, 2.2, 0, Math.PI * 2);
        ctx.stroke();
      }
    };

    drawCrosshair('rgba(0, 0, 0, 0.8)', 3);
    drawCrosshair('#ffffff', 1.4);

    ctx.restore();
  }, [sourceCanvas, imagePoint, snapKind, snapTangent]);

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

  return (
    <div
      className={`loupe ${snapKind !== 'none' ? `loupe-${snapKind}` : ''}`}
      data-snap={snapKind}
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
