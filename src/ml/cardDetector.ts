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
import type { InferenceBackend, LiteRtInferenceOutput } from './litertRunner';
import { decodeCandidateMaskQuad, decodeDetections, type DetectionCandidate } from './postprocess';
import { preprocessCanvas } from './preprocess';

export type { InferenceBackend };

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

interface PendingJob {
  resolve: (value: LiteRtInferenceOutput) => void;
  reject: (reason: Error) => void;
}

let workerInstance: Worker | null = null;
let workerVerified = false;
let workerDisabled = false;
let nextRequestId = 1;
const pendingJobs = new Map<number, PendingJob>();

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
        pendingJobs.delete(msg.id);

        if (msg.ok) {
          workerVerified = true;
          pending.resolve({
            output0: msg.output0,
            output1: msg.output1,
            backend: msg.backend,
          });
        } else {
          pending.reject(new Error(msg.error));
        }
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

async function runInference(
  tensorData: Float32Array,
  preferredBackend?: InferenceBackend,
): Promise<LiteRtInferenceOutput> {
  const modelUrl = resolveRelativeAsset(MODEL_REL_PATH);
  const litertBaseUrl = resolveRelativeAsset(LITERT_REL_DIR);

  const worker = getInferenceWorker();
  if (worker) {
    // Keep tensorData intact on the first worker call in case worker startup falls back.
    const payloadData = workerVerified ? tensorData : new Float32Array(tensorData);
    const id = nextRequestId++;
    const req: InferenceWorkerRequest = {
      id,
      tensorData: payloadData,
      modelUrl,
      litertBaseUrl,
      preferredBackend,
    };

    try {
      return await new Promise<LiteRtInferenceOutput>((resolve, reject) => {
        pendingJobs.set(id, { resolve, reject });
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
  return runLiteRtInference(tensorData, modelUrl, litertBaseUrl, preferredBackend);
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

  const { tensorData, meta } = preprocessCanvas(canvas);
  const { output0, output1, backend } = await runInference(tensorData, options?.preferredBackend);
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
