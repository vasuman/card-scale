import { getPhotoMetadata } from '../components/imageLoader';
import {
  selectBestCardCandidate,
  type CandidateEvaluationInput,
  type ProjectiveAnalysis,
} from '../geometry/projective';
import { refineCardQuad, type EdgeImageBuffer } from '../geometry/refine';
import type { Quad } from '../geometry/types';
import type { PhotoExif } from '../utils/exif';
import type {
  InferenceWorkerRequest,
  InferenceWorkerResponse,
} from './inference.worker';
import type {
  DetectionStage,
  InferenceBackend,
  LiteRtInferenceOutput,
} from './litertRunner';
import { decodeCandidateMaskQuad, decodeDetections, type DetectionCandidate } from './postprocess';
import { preprocessCanvas } from './preprocess';

export type { DetectionStage, InferenceBackend };

export interface CardDetectionResult {
  found: boolean;
  quad?: Quad;
  roughQuad?: Quad;
  score?: number;
  meanResidualPx?: number;
  snappedEdges?: number;
  backend: InferenceBackend;
  projective?: ProjectiveAnalysis;
}

export interface DetectCardOptions {
  preferredBackend?: InferenceBackend;
  onStage?: (stage: DetectionStage) => void;
}

const MODEL_REL_PATH = 'models/yoloe_26n_seg_card_640_fp16.tflite';
const LITERT_REL_DIR = 'litert/';
const TOP_K_CANDIDATES = 5;

function resolveRelativeAsset(relPath: string): string {
  const base =
    typeof document !== 'undefined' && document.baseURI
      ? document.baseURI
      : window.location.href;
  return new URL(relPath, base).href;
}

type PendingJob =
  | {
      kind: 'warmup';
      resolve: (backend: InferenceBackend) => void;
      reject: (reason: Error) => void;
    }
  | {
      kind: 'infer';
      resolve: (value: LiteRtInferenceOutput) => void;
      reject: (reason: Error) => void;
      onStage?: (stage: DetectionStage) => void;
    };

let workerInstance: Worker | null = null;
let workerVerified = false;
let workerDisabled = false;
let detectorReady = false;
let warmupPromise: Promise<void> | null = null;
let nextRequestId = 1;
const pendingJobs = new Map<number, PendingJob>();

export function isCardDetectorReady(): boolean {
  return detectorReady;
}

function getInferenceWorker(): Worker | null {
  if (workerDisabled || typeof Worker === 'undefined') return null;

  if (!workerInstance) {
    try {
      // Classic worker gives LiteRT's WASM loader native importScripts() support.
      const worker = new Worker(new URL('./inference.worker.ts', import.meta.url));

      worker.onmessage = (ev: MessageEvent<InferenceWorkerResponse>) => {
        const msg = ev.data;
        const pending = pendingJobs.get(msg.id);
        if (!pending) return;

        if (msg.type === 'stage') {
          if (msg.stage === 'detecting') {
            detectorReady = true;
          }
          if (pending.kind === 'infer') {
            pending.onStage?.(msg.stage);
          }
          return;
        }

        pendingJobs.delete(msg.id);

        if (msg.type === 'warmup') {
          workerVerified = true;
          detectorReady = true;
          if (pending.kind === 'warmup') {
            pending.resolve(msg.backend);
          }
          return;
        }

        if (msg.type === 'infer') {
          workerVerified = true;
          detectorReady = true;
          if (pending.kind === 'infer') {
            pending.resolve({
              output0: msg.output0,
              output1: msg.output1,
              backend: msg.backend,
            });
          }
          return;
        }

        pending.reject(new Error(msg.error));
      };

      worker.onerror = (ev) => {
        const err = new Error(ev.message || 'Inference worker failed to initialize.');
        for (const job of pendingJobs.values()) {
          job.reject(err);
        }
        pendingJobs.clear();
        worker.terminate();
        if (workerInstance === worker) {
          workerInstance = null;
        }
        if (!workerVerified) {
          workerDisabled = true;
        }
      };

      workerInstance = worker;
    } catch {
      workerDisabled = true;
      return null;
    }
  }

  return workerInstance;
}

export function warmupCardDetector(preferredBackend?: InferenceBackend): Promise<void> {
  if (detectorReady) return Promise.resolve();
  if (warmupPromise) return warmupPromise;

  const worker = getInferenceWorker();
  if (!worker) return Promise.resolve();

  const modelUrl = resolveRelativeAsset(MODEL_REL_PATH);
  const litertBaseUrl = resolveRelativeAsset(LITERT_REL_DIR);
  const id = nextRequestId++;
  const req: InferenceWorkerRequest = {
    type: 'warmup',
    id,
    modelUrl,
    litertBaseUrl,
    preferredBackend,
  };

  warmupPromise = new Promise<InferenceBackend>((resolve, reject) => {
    pendingJobs.set(id, { kind: 'warmup', resolve, reject });
    worker.postMessage(req);
  })
    .then(() => undefined)
    .catch(() => {
      warmupPromise = null;
    });

  return warmupPromise;
}

async function runInference(
  tensorData: Float32Array,
  preferredBackend?: InferenceBackend,
  onStage?: (stage: DetectionStage) => void,
): Promise<LiteRtInferenceOutput> {
  const modelUrl = resolveRelativeAsset(MODEL_REL_PATH);
  const litertBaseUrl = resolveRelativeAsset(LITERT_REL_DIR);

  const worker = getInferenceWorker();
  if (worker) {
    // Keep tensorData intact on the first worker call in case worker startup falls back.
    const payloadData = workerVerified ? tensorData : new Float32Array(tensorData);
    const id = nextRequestId++;
    const req: InferenceWorkerRequest = {
      type: 'infer',
      id,
      tensorData: payloadData,
      modelUrl,
      litertBaseUrl,
      preferredBackend,
    };

    try {
      return await new Promise<LiteRtInferenceOutput>((resolve, reject) => {
        pendingJobs.set(id, { kind: 'infer', resolve, reject, onStage });
        worker.postMessage(req, [payloadData.buffer]);
      });
    } catch {
      if (!workerVerified) {
        workerDisabled = true;
        worker.terminate();
        if (workerInstance === worker) {
          workerInstance = null;
        }
      } else {
        throw new Error('Inference worker failed.');
      }
    }
  }

  const { runLiteRtInference } = await import('./litertRunner');
  const result = await runLiteRtInference(
    tensorData,
    modelUrl,
    litertBaseUrl,
    preferredBackend,
    onStage,
  );
  detectorReady = true;
  return result;
}

export async function detectCardInCanvas(
  canvas: HTMLCanvasElement,
  imageBuffer: EdgeImageBuffer,
  exif?: PhotoExif | null,
  options?: DetectCardOptions,
): Promise<CardDetectionResult> {
  const photoMeta = getPhotoMetadata(canvas);
  const effectiveBuffer: EdgeImageBuffer =
    imageBuffer instanceof Uint8ClampedArray
      ? imageBuffer
      : (photoMeta?.rgba ?? imageBuffer);
  const effectiveExif = exif !== undefined ? exif : (photoMeta?.exif ?? null);

  options?.onStage?.(detectorReady ? 'detecting' : 'loading');

  const { tensorData, meta } = preprocessCanvas(canvas);
  const { output0, output1, backend } = await runInference(
    tensorData,
    options?.preferredBackend,
    options?.onStage,
  );
  const candidates = decodeDetections(output0, meta, 0.2, 0.45, TOP_K_CANDIDATES);

  const evaluated: CandidateEvaluationInput<DetectionCandidate>[] = [];

  for (const cand of candidates) {
    const extracted = decodeCandidateMaskQuad(cand, output1, meta);
    if (!extracted || extracted.fillRatio < 0.5) continue;

    const refined = refineCardQuad(effectiveBuffer, canvas.width, canvas.height, extracted.quad);
    evaluated.push({
      payload: cand,
      mlScore: cand.score,
      roughQuad: extracted.quad,
      fillRatio: extracted.fillRatio,
      refined,
    });
  }

  const best = selectBestCardCandidate(evaluated, canvas.width, canvas.height, effectiveExif);
  if (best) {
    return {
      found: true,
      quad: best.quad,
      roughQuad: best.roughQuad,
      score: best.mlScore,
      meanResidualPx: best.refined.meanResidualPx,
      snappedEdges: best.refined.snappedEdges,
      backend,
      projective: best.projective,
    };
  }

  return { found: false, backend };
}
