import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

const apiProxy = {
  "/chat": "http://127.0.0.1:8000",
  "/system": "http://127.0.0.1:8000",
  "/health": "http://127.0.0.1:8000",
  "/model-info": "http://127.0.0.1:8000",
  "/models": "http://127.0.0.1:8000",
  "/review-queue": "http://127.0.0.1:8000",
  "/analysis": "http://127.0.0.1:8000",
  "/dashboard": "http://127.0.0.1:8000",
  "/docs": "http://127.0.0.1:8000",
  "/openapi.json": "http://127.0.0.1:8000",
};

export default defineConfig(({ mode }) => ({
  base: mode === "production" ? "/app/" : "/",
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: true,
    proxy: apiProxy,
  },
  preview: {
    port: 4173,
    proxy: apiProxy,
  },
  build: {
    outDir: "dist",
    sourcemap: false,
    target: "es2020",
  },
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    restoreMocks: true,
    css: false,
  },
}));
