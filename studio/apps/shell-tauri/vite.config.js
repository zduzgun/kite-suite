import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  server: {
    port: 5180,
    strictPort: true,
    // Intentionally NO COOP/COEP headers to verify OIDN WebGPU works with crossOriginIsolated === false.
  },
  optimizeDeps: {
    exclude: ['oidn-webgpu'],
  },
  build: {
    license: { fileName: 'third-party-licenses.md' },
    target: 'esnext',
    outDir: 'dist',
    emptyOutDir: true,
  },
});
