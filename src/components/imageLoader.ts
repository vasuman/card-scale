import { extractLuma } from '../geometry/refine';

export interface LoadedPhoto {
  canvas: HTMLCanvasElement;
  luma: Float32Array;
  width: number;
  height: number;
}

const MAX_DIMENSION = 2800;

function drawScaledToCanvas(
  source: CanvasImageSource,
  naturalW: number,
  naturalH: number,
): LoadedPhoto {
  const scale = Math.min(1, MAX_DIMENSION / Math.max(naturalW, naturalH));
  const width = Math.max(1, Math.round(naturalW * scale));
  const height = Math.max(1, Math.round(naturalH * scale));

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    throw new Error('Could not acquire 2D canvas context.');
  }

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(source, 0, 0, width, height);

  const rgba = ctx.getImageData(0, 0, width, height).data;
  const luma = extractLuma(rgba, width, height);

  return { canvas, luma, width, height };
}

export async function loadPhotoFromBlob(blob: Blob): Promise<LoadedPhoto> {
  if (typeof createImageBitmap === 'function') {
    try {
      const bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image' });
      try {
        return drawScaledToCanvas(bitmap, bitmap.width, bitmap.height);
      } finally {
        bitmap.close();
      }
    } catch {
      // Fall back to HTMLImageElement decoding if createImageBitmap fails.
    }
  }

  const url = URL.createObjectURL(blob);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error('Could not decode image file.'));
      el.src = url;
    });
    return drawScaledToCanvas(img, img.naturalWidth, img.naturalHeight);
  } finally {
    URL.revokeObjectURL(url);
  }
}

export function loadPhotoFromVideo(video: HTMLVideoElement): LoadedPhoto {
  const w = video.videoWidth;
  const h = video.videoHeight;
  if (!w || !h) {
    throw new Error('Camera frame is not ready yet.');
  }
  return drawScaledToCanvas(video, w, h);
}
