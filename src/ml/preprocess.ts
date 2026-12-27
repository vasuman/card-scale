export const MODEL_INPUT_SIZE = 640;

export interface LetterboxMeta {
  scale: number;
  padLeft: number;
  padTop: number;
  resizedW: number;
  resizedH: number;
  srcW: number;
  srcH: number;
}

export function computeLetterbox(srcW: number, srcH: number): LetterboxMeta {
  const scale = Math.min(MODEL_INPUT_SIZE / srcW, MODEL_INPUT_SIZE / srcH);
  const resizedW = Math.round(srcW * scale);
  const resizedH = Math.round(srcH * scale);
  const dw = (MODEL_INPUT_SIZE - resizedW) * 0.5;
  const dh = (MODEL_INPUT_SIZE - resizedH) * 0.5;
  const padLeft = Math.round(dw - 0.1);
  const padTop = Math.round(dh - 0.1);

  return { scale, padLeft, padTop, resizedW, resizedH, srcW, srcH };
}

let letterboxCanvas: HTMLCanvasElement | null = null;

export function preprocessCanvas(source: HTMLCanvasElement): {
  tensorData: Float32Array;
  meta: LetterboxMeta;
} {
  const meta = computeLetterbox(source.width, source.height);

  if (!letterboxCanvas) {
    letterboxCanvas = document.createElement('canvas');
    letterboxCanvas.width = MODEL_INPUT_SIZE;
    letterboxCanvas.height = MODEL_INPUT_SIZE;
  }

  const ctx = letterboxCanvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    throw new Error('Could not acquire 2D canvas context for preprocessing.');
  }

  ctx.fillStyle = 'rgb(114, 114, 114)';
  ctx.fillRect(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(
    source,
    0,
    0,
    source.width,
    source.height,
    meta.padLeft,
    meta.padTop,
    meta.resizedW,
    meta.resizedH,
  );

  const rgba = ctx.getImageData(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE).data;
  const planeSize = MODEL_INPUT_SIZE * MODEL_INPUT_SIZE;
  const tensorData = new Float32Array(3 * planeSize);
  const inv255 = 1 / 255;

  for (let i = 0, p = 0; i < planeSize; i++, p += 4) {
    tensorData[i] = rgba[p] * inv255;
    tensorData[planeSize + i] = rgba[p + 1] * inv255;
    tensorData[2 * planeSize + i] = rgba[p + 2] * inv255;
  }

  return { tensorData, meta };
}
