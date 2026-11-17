import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, "..", "");
  const apiTarget = (env.VITE_API_URL || "http://127.0.0.1:8787").replace(/\/+$/, "");
  return {
    envDir: "..",
    plugins: [react(), tailwindcss()],
    build: {
      rollupOptions: {
        output: {
          manualChunks(id) {
            if (!id.includes("/node_modules/")) return;
            if (id.includes("/react/") || id.includes("/react-dom/") || id.includes("/scheduler/")) return "react-vendor";
            if (id.includes("/recharts/") || id.includes("/d3-")) return "charts-vendor";
            if (id.includes("/lucide-react/")) return "icons-vendor";
          },
        },
      },
    },
    server: {
      host: true,
      port: 5173,
      strictPort: true,
      proxy: {
        "/api": {
          target: apiTarget,
          changeOrigin: false,
          timeout: 300000,
          proxyTimeout: 300000,
        },
      },
    },
  };
});
