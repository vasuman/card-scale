import { extractLuma, registerRgbaForLuma } from '../geometry/refine';
import type { CapturedGravity } from '../types';
import { parseExifFromArrayBuffer, type PhotoExif } from '../utils/exif';

export interface LoadedPhoto {
  canvas: HTMLCanvasElement;
  luma: Float32Array;
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  exif: PhotoExif | null;
  capturedGravity?: CapturedGravity;
}

export interface PhotoCanvasMetadata {
  rgba: Uint8ClampedArray;
  exif: PhotoExif | null;
}

export const MAX_DIMENSION = 3600;
const canvasMetadataMap = new WeakMap<HTMLCanvasElement, PhotoCanvasMetadata>();

export function getPhotoMetadata(canvas: HTMLCanvasElement): PhotoCanvasMetadata | undefined {
  return canvasMetadataMap.get(canvas);
}

/**
 * Returns a Float32Array-compatible view that defers allocating a full-resolution
 * linear luma buffer until an element or TypedArray property is actually read.
 * Callers passing `photo.luma` into `refineCardQuad` or `detectCardInCanvas`
 * resolve the registered `rgba` buffer directly with zero extra allocation.
 */
export function createLazyLumaView(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  computeLuma: (rgba: Uint8ClampedArray, width: number, height: number) => Float32Array = extractLuma,
): Float32Array {
  let materialized: Float32Array | null = null;
  const ensure = (): Float32Array => {
    if (!materialized) {
      materialized = computeLuma(rgba, width, height);
    }
    return materialized;
  };

  const proxy = new Proxy(new Float32Array(0), {
    get(_target, prop) {
      const buf = ensure();
      const value = Reflect.get(buf, prop, buf);
      return typeof value === 'function' ? value.bind(buf) : value;
    },
    set(_target, prop, value) {
      const buf = ensure();
      return Reflect.set(buf, prop, value, buf);
    },
    has(_target, prop) {
      return Reflect.has(ensure(), prop);
    },
    ownKeys() {
      return Reflect.ownKeys(ensure());
    },
    getOwnPropertyDescriptor(_target, prop) {
      return Reflect.getOwnPropertyDescriptor(ensure(), prop);
    },
  });

  registerRgbaForLuma(proxy, rgba);
  return proxy;
}

function drawScaledToCanvas(
  source: CanvasImageSource,
  naturalW: number,
  naturalH: number,
  exif: PhotoExif | null,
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
  const luma = createLazyLumaView(rgba, width, height);
  canvasMetadataMap.set(canvas, { rgba, exif });

  return {
    canvas,
    luma,
    rgba,
    width,
    height,
    exif,
    capturedGravity: exif?.gravity,
  };
}

export async function loadPhotoFromBlob(blob: Blob): Promise<LoadedPhoto> {
  // Parse JPEG/HEIC EXIF directly from raw bytes before createImageBitmap strips metadata.
  let exif: PhotoExif | null = null;
  try {
    const rawBuffer = await blob.arrayBuffer();
    exif = parseExifFromArrayBuffer(rawBuffer);
  } catch {
    exif = null;
  }

  if (typeof createImageBitmap === 'function') {
    try {
      const bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image' });
      try {
        return drawScaledToCanvas(bitmap, bitmap.width, bitmap.height, exif);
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
    return drawScaledToCanvas(img, img.naturalWidth, img.naturalHeight, exif);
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
  return drawScaledToCanvas(video, w, h, null);
}
