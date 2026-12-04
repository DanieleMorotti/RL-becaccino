// Local-only copy of the game for playing against the trained network. Nothing here is part of
// the real app's build:   npx vite -c rl/web/vite.config.ts   ->  http://localhost:3001
// The dev server also starts the Python server that plays network + search for the bots
// (python -m becaccino.serve), and stops it on exit. RL_CKPT picks another checkpoint.
import { ChildProcess, spawn } from "child_process";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { Plugin, defineConfig } from "vite";

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, "../..");
const rl = path.resolve(here, "..");

function searchServer(): Plugin {
  let child: ChildProcess | null = null;
  return {
    name: "becaccino-search-server",
    apply: "serve",
    configureServer(server) {
      const python = path.join(rl, ".venv/bin/python");
      const ckpt = path.resolve(rl, process.env.RL_CKPT ?? "runs/v2/latest.pt");
      if (!fs.existsSync(python) || !fs.existsSync(ckpt)) {
        server.config.logger.warn(`search server not started (missing ${fs.existsSync(python) ? ckpt : python}): bots use the network alone`);
        return;
      }
      child = spawn(python, ["-m", "becaccino.serve", "--ckpt", ckpt], { cwd: rl, stdio: "inherit" });
      const stop = () => {
        child?.kill();
        child = null;
      };
      server.httpServer?.on("close", stop);
      process.on("exit", stop);
      for (const signal of ["SIGINT", "SIGTERM", "SIGHUP"] as const) {
        process.once(signal, () => {
          stop();
          process.exit(0);
        });
      }
    },
  };
}

export default defineConfig({
  root: here,
  publicDir: path.join(repo, "public"), // card images, table background, icons
  cacheDir: path.join(repo, "node_modules/.vite-rl"),
  plugins: [react(), tailwindcss(), searchServer()],
  server: {
    port: 3001,
    host: "127.0.0.1",
    fs: { allow: [repo] },
    // network + search from the local Python server (python -m becaccino.serve)
    proxy: { "/rl-api": { target: "http://127.0.0.1:8765", rewrite: (p) => p.replace(/^\/rl-api/, "") } },
  },
});
