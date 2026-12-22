// Local copy of the game for playing against the trained network:
//   npm run ui   (= vite -c web/vite.config.ts)   ->  http://localhost:3001
// Everything runs in the browser; the same code is the published page, docs/ (npm run build-ui). Locally, if
// python -m becaccino.serve is running too, the bots also get the "Ricerca" level (web/searchBot.ts).
import path from "path";
import { fileURLToPath } from "url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const here = path.dirname(fileURLToPath(import.meta.url));
const rl = path.resolve(here, "..");
const SEARCH_SERVER = "http://127.0.0.1:8917"; // python -m becaccino.serve

export default defineConfig(({ command }) => ({
  root: here,
  appType: "mpa", // a missing file is a 404, not index.html: without local weights the published ones are used
  base: command === "build" ? "./" : "/", // relative: the page works under any address
  publicDir: path.join(rl, "app/public"), // card images, table background, icon
  cacheDir: path.join(rl, "node_modules/.vite"),
  build: { outDir: path.join(rl, "docs"), emptyOutDir: true }, // served by GitHub Pages
  plugins: [react(), tailwindcss()],
  server: {
    port: 3001,
    host: "127.0.0.1",
    fs: { allow: [rl] },
    proxy: {
      "/rl-api": {
        target: SEARCH_SERVER,
        rewrite: (p) => p.replace(/^\/rl-api/, ""),
        // "is the search server running?" is answered here: the proxy would log an error when it is not
        bypass: async (req, res) => {
          if (req.url !== "/rl-api/health" || !res) return;
          const ok = await fetch(`${SEARCH_SERVER}/health`).then((r) => r.ok, () => false);
          res.setHeader("Content-Type", "application/json");
          res.end(JSON.stringify({ ok }));
          return req.url;
        },
      },
    },
  },
}));
