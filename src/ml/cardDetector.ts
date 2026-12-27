import * as ort from 'onnxruntime-web/webgpu';
import { refineCardQuad } from '../geometry/refine';
import type { Quad } from '../geometry/types';
import { decodeCandidateMaskQuad, decodeDetections } from './postprocess';
import { MODEL_INPUT_SIZE, preprocessCanvas } from './preprocess';

export type InferenceBackend = 'webgpu' | 'wasm';

export interface CardDetectionResult {
  found: boolean;
  quad?: Quad;
  roughQuad?: Quad;
  score?: number;
  meanResidualPx?: number;
  snappedEdges?: number;
  backend: InferenceBackend;
}

const MODEL_REL_PATH = 'models/yoloe_26n_seg_card.onnx';

let ortConfigured = false;
let modelBytesPromise: Promise<Uint8Array> | null = null;
let sessionPromise: Promise<{ session: ort.InferenceSession; backend: InferenceBackend }> | null =
  null;

function resolveRelativeAsset(relPath: string): string {
  const base =
    typeof document !== 'undefined' && document.baseURI
      ? document.baseURI
      : window.location.href;
  return new URL(relPath, base).href;
}

function configureOrt(): void {
  if (ortConfigured) return;
  ort.env.wasm.wasmPaths = resolveRelativeAsset('ort/');
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.logLevel = 'error';
  ortConfigured = true;
}

async function loadModelBytes(): Promise<Uint8Array> {
  if (!modelBytesPromise) {
    modelBytesPromise = fetch(resolveRelativeAsset(MODEL_REL_PATH)).then(async (res) => {
      if (!res.ok) {
        throw new Error(`Failed to fetch model (${res.status})`);
      }
      return new Uint8Array(await res.arrayBuffer());
    });
  }
  return modelBytesPromise;
}

async function hasUsableWebGpu(): Promise<boolean> {
  if (typeof navigator === 'undefined') return false;
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown> } }).gpu;
  if (!gpu) return false;
  try {
    const adapter = await gpu.requestAdapter();
    return adapter != null;
  } catch {
    return false;
  }
}

async function createSession(
  bytes: Uint8Array,
  preferred: InferenceBackend,
): Promise<{ session: ort.InferenceSession; backend: InferenceBackend }> {
  const options: ort.InferenceSession.SessionOptions = {
    executionProviders: preferred === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'],
    graphOptimizationLevel: 'all',
  };
  const session = await ort.InferenceSession.create(bytes, options);
  return { session, backend: preferred };
}

async function getSession(): Promise<{ session: ort.InferenceSession; backend: InferenceBackend }> {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      configureOrt();
      const bytes = await loadModelBytes();
      const canWebGpu = await hasUsableWebGpu();

      if (canWebGpu) {
        try {
          return await createSession(bytes, 'webgpu');
        } catch {
          return await createSession(bytes, 'wasm');
        }
      }
      return await createSession(bytes, 'wasm');
    })();
  }
  return sessionPromise;
}

async function runInference(
  tensorData: Float32Array,
): Promise<{
  output0: Float32Array;
  output1: Float32Array;
  backend: InferenceBackend;
}> {
  const current = await getSession();
  const inputTensor = new ort.Tensor('float32', tensorData, [
    1,
    3,
    MODEL_INPUT_SIZE,
    MODEL_INPUT_SIZE,
  ]);

  try {
    const outputs = await current.session.run({ images: inputTensor });
    const out0 = outputs.output0 ?? Object.values(outputs)[0];
    const out1 = outputs.output1 ?? Object.values(outputs)[1];
    return {
      output0: out0.data as Float32Array,
      output1: out1.data as Float32Array,
      backend: current.backend,
    };
  } catch (err) {
    if (current.backend === 'webgpu') {
      // Transparently fall back to WASM if a WebGPU shader/device error occurs at runtime.
      const bytes = await loadModelBytes();
      const wasmEntry = await createSession(bytes, 'wasm');
      sessionPromise = Promise.resolve(wasmEntry);
      const outputs = await wasmEntry.session.run({ images: inputTensor });
      const out0 = outputs.output0 ?? Object.values(outputs)[0];
      const out1 = outputs.output1 ?? Object.values(outputs)[1];
      return {
        output0: out0.data as Float32Array,
        output1: out1.data as Float32Array,
        backend: 'wasm',
      };
    }
    throw err;
  }
}

export async function detectCardInCanvas(
  canvas: HTMLCanvasElement,
  luma: Float32Array,
): Promise<CardDetectionResult> {
  const { tensorData, meta } = preprocessCanvas(canvas);
  const { output0, output1, backend } = await runInference(tensorData);
  const candidates = decodeDetections(output0, meta, 0.2, 0.45, 3);

  for (const cand of candidates) {
    const extracted = decodeCandidateMaskQuad(cand, output1, meta);
    if (!extracted || extracted.fillRatio < 0.5) continue;

    const refined = refineCardQuad(luma, canvas.width, canvas.height, extracted.quad);
    return {
      found: true,
      quad: refined.quad,
      roughQuad: extracted.quad,
      score: cand.score,
      meanResidualPx: refined.meanResidualPx,
      snappedEdges: refined.snappedEdges,
      backend,
    };
  }

  return { found: false, backend };
}
