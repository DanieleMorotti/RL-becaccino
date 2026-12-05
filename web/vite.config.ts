// Local copy of the game for playing against the trained network:
//   npm run ui   (= vite -c web/vite.config.ts)   ->  http://localhost:3001
// The dev server also starts the Python server that plays network + search for the bots
// (python -m becaccino.serve), and stops it on exit. It uses the project's .venv (Windows or
// macOS/Linux layout); RL_PYTHON picks another interpreter, RL_CKPT another checkpoint.
import { ChildProcess, spawn } from "child_process";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { Plugin, defineConfig } from "vite";

const here = path.dirname(fileURLToPath(import.meta.url));
const rl = path.resolve(here, "..");

function searchServer(): Plugin {
  let child: ChildProcess | null = null;
  return {
    name: "becaccino-search-server",
    apply: "serve",
    configureServer(server) {
      // RL_PYTHON overrides; otherwise the project's .venv (Windows or Unix layout)
      const candidates = process.env.RL_PYTHON
        ? [process.env.RL_PYTHON]
        : [path.join(rl, ".venv", "Scripts", "python.exe"), path.join(rl, ".venv", "bin", "python")];
      const python = candidates.find((p) => fs.existsSync(p) || !path.isAbsolute(p));
      const ckpt = path.resolve(rl, process.env.RL_CKPT ?? path.join("runs", "v2", "latest.pt"));
      if (!python || !fs.existsSync(ckpt)) {
        const missing = python ? ckpt : candidates.join(" or ") + (process.env.RL_PYTHON ? "" : " (or set RL_PYTHON)");
        server.config.logger.warn(`search server not started (missing ${missing}): bots use the network alone`);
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
  publicDir: path.join(rl, "app/public"), // card images, table background, icon
  cacheDir: path.join(rl, "node_modules/.vite"),
  plugins: [react(), tailwindcss(), searchServer()],
  server: {
    port: 3001,
    host: "127.0.0.1",
    fs: { allow: [rl] },
    // network + search from the local Python server (python -m becaccino.serve)
    proxy: { "/rl-api": { target: "http://127.0.0.1:8765", rewrite: (p) => p.replace(/^\/rl-api/, "") } },
  },
});
