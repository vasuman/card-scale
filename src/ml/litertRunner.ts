import * as litert from '@litertjs/core';
import { NUM_ANCHORS, NUM_OUTPUT0_CHANNELS } from './postprocess';
import { MODEL_INPUT_SIZE } from './preprocess';

export type InferenceBackend = 'webgpu' | 'wasm';
export type DetectionStage = 'loading' | 'detecting';

export interface LiteRtInferenceOutput {
  output0: Float32Array;
  output1: Float32Array;
  backend: InferenceBackend;
}

const MODEL_CACHE_NAME = 'card-scale-models-v2';
const EXPECTED_OUTPUT0_LEN = NUM_OUTPUT0_CHANNELS * NUM_ANCHORS;

let runtimePromise: Promise<void> | null = null;
let modelBytesPromise: Promise<Uint8Array> | null = null;
const compiledPromises: Partial<
  Record<'auto' | InferenceBackend, Promise<{ model: litert.CompiledModel; backend: InferenceBackend }>>
> = {};
const compiledReadyKeys = new Set<'auto' | InferenceBackend>();
let executionTail: Promise<unknown> = Promise.resolve();

function ensureLiteRtLoaded(litertBaseUrl: string): Promise<void> {
  if (!runtimePromise) {
    const dirUrl = litertBaseUrl.endsWith('/') ? litertBaseUrl : `${litertBaseUrl}/`;
    // Emscripten resolves .wasm relative to self.location.href inside bundled workers
    // (/assets/inference.worker-*.js) unless Module.locateFile points at the litert/ dir.
    const globalObj = globalThis as unknown as {
      Module?: {
        locateFile?: (path: string) => string;
        printErr?: (text: string) => void;
      };
    };
    globalObj.Module = {
      locateFile: (file: string) => `${dirUrl}${file}`,
      printErr: (text: string) => {
        if (/^(INFO|WARNING):/i.test(text)) return;
        console.error(text);
      },
    };
    runtimePromise = litert
      .loadLiteRt(dirUrl, { threads: false })
      .then(() => undefined)
      .catch((err) => {
        runtimePromise = null;
        throw err;
      });
  }
  return runtimePromise;
}

async function fetchModelWithCache(modelUrl: string): Promise<Uint8Array> {
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const cached = await cache.match(modelUrl);
      if (cached && cached.ok) {
        return new Uint8Array(await cached.arrayBuffer());
      }
      const res = await fetch(modelUrl);
      if (!res.ok) {
        throw new Error(`Failed to fetch model (${res.status})`);
      }
      try {
        await cache.put(modelUrl, res.clone());
      } catch {
        // Ignore quota or opaque-origin cache write failures.
      }
      return new Uint8Array(await res.arrayBuffer());
    } catch {
      // Fall back to plain fetch if Cache Storage is unavailable.
    }
  }

  const res = await fetch(modelUrl);
  if (!res.ok) {
    throw new Error(`Failed to fetch model (${res.status})`);
  }
  return new Uint8Array(await res.arrayBuffer());
}

function loadModelBytes(modelUrl: string): Promise<Uint8Array> {
  if (!modelBytesPromise) {
    modelBytesPromise = fetchModelWithCache(modelUrl).catch((err) => {
      modelBytesPromise = null;
      throw err;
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

async function compileModel(
  bytes: Uint8Array,
  accelerator: InferenceBackend,
): Promise<{ model: litert.CompiledModel; backend: InferenceBackend }> {
  const model = await litert.loadAndCompile(bytes, { accelerator });
  if (accelerator === 'webgpu' && !model.isFullyAccelerated) {
    model.delete();
    throw new Error('Model was not fully accelerated on WebGPU.');
  }
  return { model, backend: accelerator };
}

function isCompiledModelReady(preferredBackend?: InferenceBackend): boolean {
  const key = preferredBackend ?? 'auto';
  return compiledReadyKeys.has(key);
}

function getCompiledModel(
  modelUrl: string,
  litertBaseUrl: string,
  preferredBackend?: InferenceBackend,
): Promise<{ model: litert.CompiledModel; backend: InferenceBackend }> {
  const key = preferredBackend ?? 'auto';
  if (!compiledPromises[key]) {
    compiledPromises[key] = (async () => {
      const [, bytes] = await Promise.all([
        ensureLiteRtLoaded(litertBaseUrl),
        loadModelBytes(modelUrl),
      ]);

      let compiled: { model: litert.CompiledModel; backend: InferenceBackend };
      if (preferredBackend === 'wasm') {
        compiled = await compileModel(bytes, 'wasm');
      } else {
        const canWebGpu = await hasUsableWebGpu();
        if (canWebGpu) {
          try {
            compiled = await compileModel(bytes, 'webgpu');
          } catch {
            compiled = await compileModel(bytes, 'wasm');
          }
        } else {
          compiled = await compileModel(bytes, 'wasm');
        }
      }

      compiledReadyKeys.add(key);
      return compiled;
    })().catch((err) => {
      delete compiledPromises[key];
      compiledReadyKeys.delete(key);
      throw err;
    });
  }
  return compiledPromises[key]!;
}

async function executeCompiled(
  compiled: litert.CompiledModel,
  backend: InferenceBackend,
  tensorData: Float32Array,
): Promise<{ output0: Float32Array; output1: Float32Array }> {
  const cpuIn = new litert.Tensor(tensorData, [1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE]);
  let inTensor: litert.Tensor = cpuIn;
  let outputs: litert.Tensor[] = [];

  try {
    if (backend === 'webgpu') {
      inTensor = await cpuIn.moveTo('webgpu');
    }

    const rawOutputs = await compiled.run([inTensor]);
    outputs = Array.isArray(rawOutputs) ? rawOutputs : Object.values(rawOutputs);

    const arrays: Float32Array[] = [];
    for (const t of outputs) {
      const data = await t.data();
      // Copy into standalone buffers so callers can safely transfer ownership across threads.
      arrays.push(new Float32Array(data as Float32Array));
    }

    let output0 = arrays[0];
    let output1 = arrays[1];
    if (output0.length !== EXPECTED_OUTPUT0_LEN && output1.length === EXPECTED_OUTPUT0_LEN) {
      const tmp = output0;
      output0 = output1;
      output1 = tmp;
    }

    return { output0, output1 };
  } finally {
    for (const t of outputs) {
      try {
        t.delete();
      } catch {
        // Ignore double-delete on error cleanup.
      }
    }
    try {
      inTensor.delete();
    } catch {
      // Ignore cleanup errors.
    }
  }
}

export async function warmupLiteRt(
  modelUrl: string,
  litertBaseUrl: string,
  preferredBackend?: InferenceBackend,
): Promise<InferenceBackend> {
  const current = await getCompiledModel(modelUrl, litertBaseUrl, preferredBackend);
  return current.backend;
}

function enqueueExecution<T>(task: () => Promise<T>): Promise<T> {
  const run = executionTail.then(task, task);
  executionTail = run.then(
    () => undefined,
    () => undefined,
  );
  return run;
}

export async function runLiteRtInference(
  tensorData: Float32Array,
  modelUrl: string,
  litertBaseUrl: string,
  preferredBackend?: InferenceBackend,
  onStage?: (stage: DetectionStage) => void,
): Promise<LiteRtInferenceOutput> {
  if (!isCompiledModelReady(preferredBackend)) {
    onStage?.('loading');
  }
  const current = await getCompiledModel(modelUrl, litertBaseUrl, preferredBackend);
  onStage?.('detecting');

  return enqueueExecution(async () => {
    try {
      const { output0, output1 } = await executeCompiled(
        current.model,
        current.backend,
        tensorData,
      );
      return { output0, output1, backend: current.backend };
    } catch (err) {
      if (current.backend === 'webgpu') {
        const bytes = await loadModelBytes(modelUrl);
        const wasmEntry = await compileModel(bytes, 'wasm');
        const key = preferredBackend ?? 'auto';
        compiledPromises[key] = Promise.resolve(wasmEntry);
        compiledPromises.wasm = Promise.resolve(wasmEntry);
        compiledReadyKeys.add(key);
        compiledReadyKeys.add('wasm');
        const { output0, output1 } = await executeCompiled(wasmEntry.model, 'wasm', tensorData);
        return { output0, output1, backend: 'wasm' };
      }
      throw err;
    }
  });
}
