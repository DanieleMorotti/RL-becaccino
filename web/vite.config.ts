// Local-only copy of the game for playing against the trained network. Nothing here is part of
// the real app's build:   npx vite -c rl/web/vite.config.ts   ->  http://localhost:3001
import path from "path";
import { fileURLToPath } from "url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, "../..");

export default defineConfig({
  root: here,
  publicDir: path.join(repo, "public"), // card images, table background, icons
  cacheDir: path.join(repo, "node_modules/.vite-rl"),
  plugins: [react(), tailwindcss()],
  server: { port: 3001, host: "127.0.0.1", fs: { allow: [repo] } },
});
