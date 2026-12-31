import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

export default defineConfig({
  plugins: [react(), tailwindcss()],
  worker: { format: 'es' },
  optimizeDeps: { include: ['onnxruntime-web/wasm'] }, // only the worker uses it, so the dev server would find it late and reload
  build: {
    target: 'esnext',
    chunkSizeWarningLimit: 750, // the 3D stage loads on demand
  },
});
