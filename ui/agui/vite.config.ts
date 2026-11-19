import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8765",
      "/agui": "http://127.0.0.1:8765",
      "/health": "http://127.0.0.1:8765",
    },
  },
});
