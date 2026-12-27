import { runLiteRtInference, type InferenceBackend } from './litertRunner';

export type { InferenceBackend };

export interface InferenceWorkerRequest {
  id: number;
  tensorData: Float32Array;
  modelUrl: string;
  litertBaseUrl: string;
  preferredBackend?: InferenceBackend;
}

export type InferenceWorkerResponse =
  | {
      id: number;
      ok: true;
      output0: Float32Array;
      output1: Float32Array;
      backend: InferenceBackend;
    }
  | {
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
    const result = await runLiteRtInference(
      req.tensorData,
      req.modelUrl,
      req.litertBaseUrl,
      req.preferredBackend,
    );
    workerSelf.postMessage(
      {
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
      id: req.id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
