// Local copy of the game for playing against the trained network:
//   npm run ui   (= vite -c web/vite.config.ts)   ->  http://localhost:3001
// Everything runs in the browser: the network's weights are web/becaccino-rl.bin
// (scripts/export_web.py), the app's MCTS bot is the "Facile" level.
import path from "path";
import { fileURLToPath } from "url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const here = path.dirname(fileURLToPath(import.meta.url));
const rl = path.resolve(here, "..");

export default defineConfig({
  root: here,
  publicDir: path.join(rl, "app/public"), // card images, table background, icon
  cacheDir: path.join(rl, "node_modules/.vite"),
  plugins: [react(), tailwindcss()],
  server: {
    port: 3001,
    host: "127.0.0.1",
    fs: { allow: [rl] },
  },
});
