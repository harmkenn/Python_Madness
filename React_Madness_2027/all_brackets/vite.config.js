import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DATA_DIR = path.resolve(__dirname, "..", "data");

function sendJson(res, statusCode, payload) {
  res.statusCode = statusCode;
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.end(JSON.stringify(payload));
}

function bracketDataPlugin() {
  const middleware = async (req, res, next) => {
    const url = new URL(req.url || "/", "http://localhost");

    if (req.method === "GET" && url.pathname === "/api/history") {
      try {
        const csv = await fs.readFile(path.join(DATA_DIR, "FUHistory.csv"), "utf-8");
        return sendJson(res, 200, { ok: true, csv });
      } catch (err) {
        return sendJson(res, 500, { ok: false, error: `Could not read FUHistory.csv: ${err.message}` });
      }
    }

    if (req.method === "GET" && url.pathname === "/api/school-stats") {
      try {
        const csv = await fs.readFile(path.join(DATA_DIR, "AllSchoolStats.csv"), "utf-8");
        return sendJson(res, 200, { ok: true, csv });
      } catch {
        return sendJson(res, 200, { ok: false, csv: "" });
      }
    }

    next();
  };

  return {
    name: "react-madness-bracket-data",
    configureServer(server) {
      server.middlewares.use(middleware);
    },
    configurePreviewServer(server) {
      server.middlewares.use(middleware);
    },
  };
}

export default defineConfig({
  plugins: [react(), bracketDataPlugin()],
  server: {
    port: 5174,
  },
  preview: {
    port: 4174,
  },
});
