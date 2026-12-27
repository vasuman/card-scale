import { copyFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import react from '@vitejs/plugin-react';
import { defineConfig, type Plugin } from 'vite';

const rootDir = dirname(fileURLToPath(import.meta.url));
const ortDistDir = resolve(rootDir, 'node_modules/onnxruntime-web/dist');
const ORT_RUNTIME_FILES = [
  'ort-wasm-simd-threaded.asyncify.mjs',
  'ort-wasm-simd-threaded.asyncify.wasm',
];

function ortAssetsPlugin(): Plugin {
  let outDir = resolve(rootDir, 'dist');

  return {
    name: 'ort-runtime-assets',
    configResolved(config) {
      outDir = resolve(config.root, config.build.outDir);
    },
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const pathname = (req.url ?? '').split('?')[0];
        const match = pathname.match(/\/ort\/([^/]+)$/);
        if (!match || !ORT_RUNTIME_FILES.includes(match[1])) {
          next();
          return;
        }
        const filePath = join(ortDistDir, match[1]);
        if (!existsSync(filePath)) {
          next();
          return;
        }
        res.setHeader(
          'Content-Type',
          match[1].endsWith('.wasm') ? 'application/wasm' : 'application/javascript',
        );
        res.end(readFileSync(filePath));
      });
    },
    closeBundle() {
      const targetDir = join(outDir, 'ort');
      mkdirSync(targetDir, { recursive: true });
      for (const file of ORT_RUNTIME_FILES) {
        copyFileSync(join(ortDistDir, file), join(targetDir, file));
      }
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [react(), ortAssetsPlugin()],
  resolve: {
    conditions: ['onnxruntime-web-use-extern-wasm'],
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
});
