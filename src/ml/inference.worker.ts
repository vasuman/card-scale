import {
  runLiteRtInference,
  warmupLiteRt,
  type DetectionStage,
  type InferenceBackend,
} from './litertRunner';

export type { DetectionStage, InferenceBackend };

export type InferenceWorkerRequest =
  | {
      type: 'warmup';
      id: number;
      modelUrl: string;
      litertBaseUrl: string;
      preferredBackend?: InferenceBackend;
    }
  | {
      type: 'infer';
      id: number;
      tensorData: Float32Array;
      modelUrl: string;
      litertBaseUrl: string;
      preferredBackend?: InferenceBackend;
    };

export type InferenceWorkerResponse =
  | {
      type: 'warmup';
      id: number;
      ok: true;
      backend: InferenceBackend;
    }
  | {
      type: 'infer';
      id: number;
      ok: true;
      output0: Float32Array;
      output1: Float32Array;
      backend: InferenceBackend;
    }
  | {
      type: 'stage';
      id: number;
      stage: DetectionStage;
    }
  | {
      type: 'error';
      id: number;
      ok: false;
      error: string;
    };

interface WorkerScope {
  onmessage: ((ev: MessageEvent<InferenceWorkerRequest>) => void) | null;
  postMessage(message: InferenceWorkerResponse, transfer?: Transferable[]): void;
}

const workerSelf = self as unknown as WorkerScope;

workerSelf.onmessage = async (ev: MessageEvent<InferenceWorkerRequest>) => {
  const req = ev.data;
  try {
    if (req.type === 'warmup') {
      const backend = await warmupLiteRt(req.modelUrl, req.litertBaseUrl, req.preferredBackend);
      workerSelf.postMessage({
        type: 'warmup',
        id: req.id,
        ok: true,
        backend,
      });
      return;
    }

    const result = await runLiteRtInference(
      req.tensorData,
      req.modelUrl,
      req.litertBaseUrl,
      req.preferredBackend,
      (stage) => {
        workerSelf.postMessage({
          type: 'stage',
          id: req.id,
          stage,
        });
      },
    );
    workerSelf.postMessage(
      {
        type: 'infer',
        id: req.id,
        ok: true,
        output0: result.output0,
        output1: result.output1,
        backend: result.backend,
      },
      [result.output0.buffer, result.output1.buffer],
    );
  } catch (err) {
    workerSelf.postMessage({
      type: 'error',
      id: req.id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
