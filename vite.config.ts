import { copyFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import react from '@vitejs/plugin-react';
import { defineConfig, type Plugin } from 'vite';
import { cloudflareWebAnalyticsPlugin } from './src/utils/cloudflareAnalytics';

const rootDir = dirname(fileURLToPath(import.meta.url));
const litertWasmDir = resolve(rootDir, 'node_modules/@litertjs/core/wasm');
const LITERT_RUNTIME_FILES = [
  'litert_wasm_internal.js',
  'litert_wasm_internal.wasm',
  'litert_wasm_compat_internal.js',
  'litert_wasm_compat_internal.wasm',
];

function litertAssetsPlugin(): Plugin {
  let outDir = resolve(rootDir, 'dist');

  return {
    name: 'litert-runtime-assets',
    configResolved(config) {
      outDir = resolve(config.root, config.build.outDir);
    },
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const pathname = (req.url ?? '').split('?')[0];
        const match = pathname.match(/\/litert\/([^/]+)$/);
        if (!match || !LITERT_RUNTIME_FILES.includes(match[1])) {
          next();
          return;
        }
        const filePath = join(litertWasmDir, match[1]);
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
      const targetDir = join(outDir, 'litert');
      mkdirSync(targetDir, { recursive: true });
      for (const file of LITERT_RUNTIME_FILES) {
        copyFileSync(join(litertWasmDir, file), join(targetDir, file));
      }
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [react(), litertAssetsPlugin(), cloudflareWebAnalyticsPlugin()],
  worker: {
    format: 'iife',
  },
});
