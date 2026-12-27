import { useEffect, useRef } from 'react';
import type { Point } from '../geometry/types';

interface LoupeProps {
  sourceCanvas: HTMLCanvasElement;
  imagePoint: Point;
  clientPoint: Point;
  isTouch: boolean;
  label?: string | null;
}

const LOUPE_SIZE = 132;
const ZOOM_FACTOR = 3.5;

export function Loupe({
  sourceCanvas,
  imagePoint,
  clientPoint,
  isTouch,
  label,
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
    const gap = 6;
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

      ctx.beginPath();
      ctx.arc(c, c, 2.2, 0, Math.PI * 2);
      ctx.stroke();
    };

    drawCrosshair('rgba(0, 0, 0, 0.78)', 3);
    drawCrosshair('#ffffff', 1.35);

    ctx.restore();
  }, [sourceCanvas, imagePoint]);

  const vw = typeof window !== 'undefined' ? window.innerWidth : 800;
  const vh = typeof window !== 'undefined' ? window.innerHeight : 600;
  const margin = 16;

  // Offset well above touch points so the user's finger never occludes the target.
  const yOffset = isTouch ? LOUPE_SIZE * 0.5 + 64 : LOUPE_SIZE * 0.5 + 36;
  let left = clientPoint.x - LOUPE_SIZE * 0.5;
  let top = clientPoint.y - LOUPE_SIZE * 0.5 - yOffset;

  if (top < margin + 48) {
    if (isTouch) {
      // Shift horizontally away from finger when near the top bar.
      top = Math.max(margin + 48, clientPoint.y - LOUPE_SIZE * 0.5);
      left =
        clientPoint.x > vw * 0.5
          ? clientPoint.x - LOUPE_SIZE - 56
          : clientPoint.x + 56;
    } else {
      top = clientPoint.y + 36;
    }
  }

  left = Math.max(margin, Math.min(vw - LOUPE_SIZE - margin, left));
  top = Math.max(margin, Math.min(vh - LOUPE_SIZE - margin, top));

  return (
    <div
      className="loupe"
      style={{
        width: LOUPE_SIZE,
        height: LOUPE_SIZE,
        transform: `translate3d(${Math.round(left)}px, ${Math.round(top)}px, 0)`,
      }}
      aria-hidden="true"
    >
      <canvas ref={canvasRef} className="loupe-canvas" />
      {label ? <div className="loupe-label">{label}</div> : null}
    </div>
  );
}
