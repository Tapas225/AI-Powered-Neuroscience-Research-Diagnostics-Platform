import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Served by FastAPI under /app. In dev (`npm run dev`) API calls are proxied to :8000.
const api = ["/analyze", "/sessions", "/patients", "/monitoring", "/health", "/ready", "/uploads", "/jobs"];
export default defineConfig({
  base: "/app/",
  plugins: [react(), tailwindcss()],
  build: { outDir: "dist", emptyOutDir: true },
  server: { proxy: Object.fromEntries(api.map((p) => [p, "http://127.0.0.1:8000"])) },
});
