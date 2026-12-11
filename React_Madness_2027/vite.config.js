import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import {
  combineSeasonDatasets,
  combineStatsWithHistory,
  toCsv,
} from "./src/utils/schoolStatsParser.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DATA_DIR = path.resolve(__dirname, "data");

function sanitizeCsvFilename(name) {
  const base = path.basename(String(name || "").trim());
  if (!base || !/^[A-Za-z0-9._-]+\.csv$/i.test(base)) {
    throw new Error("Filename must be a simple .csv filename (e.g. 2025Basic.csv).");
  }
  return base;
}

async function readJsonBody(req) {
  const chunks = [];
  for await (const chunk of req) {
    chunks.push(chunk);
  }
  return JSON.parse(Buffer.concat(chunks).toString("utf-8") || "{}");
}

function sendJson(res, statusCode, payload) {
  res.statusCode = statusCode;
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.end(JSON.stringify(payload));
}

function reactMadnessApiPlugin() {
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

    if (req.method === "GET" && url.pathname === "/api/files") {
      try {
        await fs.mkdir(DATA_DIR, { recursive: true });
        const entries = await fs.readdir(DATA_DIR, { withFileTypes: true });
        const files = [];
        for (const entry of entries) {
          if (!entry.isFile() || !entry.name.toLowerCase().endsWith(".csv")) continue;
          const stat = await fs.stat(path.join(DATA_DIR, entry.name));
          files.push({
            name: entry.name,
            size: stat.size,
            updatedAt: stat.mtime.toISOString(),
          });
        }
        files.sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
        return sendJson(res, 200, { dataDir: DATA_DIR, files });
      } catch (err) {
        return sendJson(res, 500, { error: err.message });
      }
    }

    if (req.method === "GET" && url.pathname === "/api/file") {
      try {
        const filename = sanitizeCsvFilename(url.searchParams.get("name"));
        const content = await fs.readFile(path.join(DATA_DIR, filename), "utf-8");
        return sendJson(res, 200, { filename, content });
      } catch (err) {
        return sendJson(res, 400, { error: err.message });
      }
    }

    if (req.method === "POST" && url.pathname === "/api/save") {
      try {
        const body = await readJsonBody(req);
        const filename = sanitizeCsvFilename(body.filename);
        if (typeof body.csv !== "string" || !body.csv.trim()) {
          return sendJson(res, 400, { error: "CSV content is empty." });
        }
        await fs.mkdir(DATA_DIR, { recursive: true });
        const target = path.join(DATA_DIR, filename);
        await fs.writeFile(target, body.csv, "utf-8");
        return sendJson(res, 200, {
          ok: true,
          filename,
          path: target,
          bytes: Buffer.byteLength(body.csv, "utf-8"),
        });
      } catch (err) {
        return sendJson(res, 400, { error: err.message });
      }
    }

    if (req.method === "POST" && url.pathname === "/api/fetch-sr") {
      try {
        const body = await readJsonBody(req);
        const year = Number(body.year);
        const kind = body.kind === "OppAdvanced" ? "OppAdvanced" : "Advanced";
        if (!Number.isInteger(year) || year < 1990 || year > 2035) {
          return sendJson(res, 400, { error: "Invalid season year." });
        }
        const slug =
          kind === "OppAdvanced" ? "advanced-opponent-stats" : "advanced-school-stats";
        const targetUrl = `https://www.sports-reference.com/cbb/seasons/men/${year}-${slug}.html`;

        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), 20000);
        let resp;
        try {
          resp = await fetch(targetUrl, {
            signal: controller.signal,
            headers: { Accept: "text/html,application/xhtml+xml" },
          });
        } finally {
          clearTimeout(timer);
        }

        const html = await resp.text();
        const isCloudflare =
          resp.status === 403 &&
          (html.includes("challenges.cloudflare.com") || html.includes("<title>Just a moment...</title>"));

        if (!resp.ok) {
          return sendJson(res, 200, {
            ok: false,
            status: resp.status,
            blocked: isCloudflare,
            url: targetUrl,
            error: isCloudflare
              ? `HTTP 403 Forbidden: Sports-Reference presented a Cloudflare anti-bot challenge for ${year} ${kind}. Open the page in your browser, save the HTML or CSV export, and drop it below.`
              : `HTTP ${resp.status} ${resp.statusText} fetching ${targetUrl}`,
          });
        }

        return sendJson(res, 200, { ok: true, status: resp.status, url: targetUrl, html });
      } catch (err) {
        return sendJson(res, 500, { ok: false, error: err.message });
      }
    }

    if (req.method === "POST" && url.pathname === "/api/combine") {
      try {
        const body = await readJsonBody(req);
        const includeHistory = Boolean(body.includeHistory);
        const extractNcaa = body.extractNcaa !== false;

        await fs.mkdir(DATA_DIR, { recursive: true });
        const entries = await fs.readdir(DATA_DIR, { withFileTypes: true });
        const byYear = new Map();

        for (const entry of entries) {
          if (!entry.isFile()) continue;
          const match = entry.name.match(/^(\d{4})(Advanced|OppAdvanced)\.csv$/i);
          if (!match) continue;
          const yr = Number(match[1]);
          const key = match[2].toLowerCase() === "oppadvanced" ? "oppAdvancedCsv" : "advancedCsv";
          if (!byYear.has(yr)) byYear.set(yr, { year: yr });
          byYear.get(yr)[key] = await fs.readFile(path.join(DATA_DIR, entry.name), "utf-8");
        }

        if (byYear.size === 0) {
          return sendJson(res, 400, {
            ok: false,
            error: "No YYYYAdvanced.csv or YYYYOppAdvanced.csv files were found in the data folder.",
          });
        }

        const combined = combineSeasonDatasets(Array.from(byYear.values()), { extractNcaa, perGame: true });

        if (!includeHistory) {
          const filename = sanitizeCsvFilename(body.filename || "AllSchoolStats.csv");
          const csv = toCsv(combined.columns, combined.rows);
          const target = path.join(DATA_DIR, filename);
          await fs.writeFile(target, csv, "utf-8");
          return sendJson(res, 200, {
            ok: true,
            filename,
            path: target,
            bytes: Buffer.byteLength(csv, "utf-8"),
            years: combined.years,
            columns: combined.columns,
            rows: combined.rows,
            ncaaCount: combined.ncaaCount,
            warnings: combined.warnings,
          });
        }

        const historyPath = path.join(DATA_DIR, "FUHistory.csv");
        let historyCsv;
        try {
          historyCsv = await fs.readFile(historyPath, "utf-8");
        } catch {
          return sendJson(res, 400, {
            ok: false,
            error: "FUHistory.csv was not found in the data folder.",
          });
        }

        const joined = combineStatsWithHistory(historyCsv, combined);
        const filename = sanitizeCsvFilename(body.filename || "FUStats.csv");
        const csv = toCsv(joined.columns, joined.rows);
        const target = path.join(DATA_DIR, filename);
        await fs.writeFile(target, csv, "utf-8");
        return sendJson(res, 200, {
          ok: true,
          filename,
          path: target,
          bytes: Buffer.byteLength(csv, "utf-8"),
          years: joined.years,
          columns: joined.columns,
          rows: joined.rows,
          ncaaCount: joined.ncaaCount,
          warnings: [
            ...combined.warnings,
            ...(joined.missingTeams.length
              ? [`Unmatched tournament teams: ${joined.missingTeams.join(", ")}`]
              : []),
          ],
        });
      } catch (err) {
        return sendJson(res, 500, { ok: false, error: err.message });
      }
    }

    next();
  };

  return {
    name: "react-madness-2027-api",
    configureServer(server) {
      server.middlewares.use(middleware);
    },
    configurePreviewServer(server) {
      server.middlewares.use(middleware);
    },
  };
}

export default defineConfig({
  plugins: [react(), reactMadnessApiPlugin()],
  server: {
    port: 5175,
  },
  preview: {
    port: 4175,
  },
});
