/**
 * Zero-dependency HTTP server serving the Diabetes ML Studio UI and REST API.
 */

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { DatasetStore } from "./storage.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_DATA_DIR = path.resolve(__dirname, "../data");
const DEFAULT_PUBLIC_DIR = path.resolve(__dirname, "../public");

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".csv": "text/csv; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
};

function sendJson(res, statusCode, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(statusCode, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": Buffer.byteLength(body),
    "Cache-Control": "no-store",
  });
  res.end(body);
}

function readJsonBody(req, maxBytes = 10 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
    req.on("data", (chunk) => {
      total += chunk.length;
      if (total > maxBytes) {
        const err = new Error("Payload exceeds 10 MB limit.");
        err.statusCode = 413;
        reject(err);
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => {
      const text = Buffer.concat(chunks).toString("utf8");
      if (!text.trim()) {
        resolve({});
        return;
      }
      try {
        resolve(JSON.parse(text));
      } catch {
        const err = new Error("Invalid JSON request body.");
        err.statusCode = 400;
        reject(err);
      }
    });
    req.on("error", reject);
  });
}

export function createRequestHandler({
  dataDir = DEFAULT_DATA_DIR,
  publicDir = DEFAULT_PUBLIC_DIR,
} = {}) {
  const store = new DatasetStore(dataDir);
  store.init();

  const handleRequest = async (req, res) => {
    try {
      const url = new URL(req.url, `http://${req.headers.host || "localhost"}`);
      const pathname = url.pathname;
      const method = req.method || "GET";

      // --- API Routes ---
      if (pathname === "/api/health" && method === "GET") {
        return sendJson(res, 200, {
          status: "ok",
          activeDatasetId: store.activeId,
          activeDatasetName: store.activeSummary?.datasetName,
          bestModelName: store.activeSummary?.bestModelName,
        });
      }

      if (pathname === "/api/summary" && method === "GET") {
        return sendJson(res, 200, store.activeSummary);
      }

      if (pathname === "/api/datasets" && method === "GET") {
        const offset = Math.max(0, Number(url.searchParams.get("offset")) || 0);
        const limit = Math.min(200, Math.max(1, Number(url.searchParams.get("limit")) || 25));
        const search = url.searchParams.get("search") || "";
        return sendJson(res, 200, {
          datasets: store.listDatasets(),
          activeRows: store.getActiveRows(offset, limit, search),
        });
      }

      if (pathname === "/api/datasets/active/export" && method === "GET") {
        const filename = `${store.activeId || "dataset"}.csv`;
        res.writeHead(200, {
          "Content-Type": "text/csv; charset=utf-8",
          "Content-Disposition": `attachment; filename="${filename}"`,
        });
        return res.end(store.activeCsvText);
      }

      if (pathname === "/api/datasets/upload" && method === "POST") {
        const body = await readJsonBody(req);
        const result = store.uploadDataset({
          name: body.name,
          csvText: body.csvText,
          targetColumn: body.targetColumn,
          zeroAsMissingCols: body.zeroAsMissingCols,
          testSize: body.testSize,
          tune: body.tune !== false,
        });
        return sendJson(res, 201, {
          message: `Dataset "${result.dataset.name}" inserted and all 4 ML models retrained.`,
          dataset: result.dataset,
          summary: result.summary,
          datasets: store.listDatasets(),
        });
      }

      if (pathname === "/api/datasets/append" && method === "POST") {
        const body = await readJsonBody(req);
        const result = store.appendRows({
          rows: body.rows,
          customName: body.customName,
          tune: body.tune !== false,
        });
        return sendJson(res, 201, {
          message: `Inserted ${body.rows?.length || 0} row(s) and retrained all 4 ML models.`,
          dataset: result.dataset,
          summary: result.summary,
          datasets: store.listDatasets(),
        });
      }

      if (pathname === "/api/datasets/activate" && method === "POST") {
        const body = await readJsonBody(req);
        if (!body.id) {
          return sendJson(res, 400, { error: 'Field "id" is required.' });
        }
        const summary = store.activateDataset(body.id);
        return sendJson(res, 200, {
          message: `Activated dataset "${summary.datasetName}".`,
          summary,
          datasets: store.listDatasets(),
        });
      }

      if (pathname.startsWith("/api/datasets/") && method === "DELETE") {
        const id = decodeURIComponent(pathname.slice("/api/datasets/".length));
        const summary = store.deleteDataset(id);
        return sendJson(res, 200, {
          message: `Deleted dataset "${id}".`,
          summary,
          datasets: store.listDatasets(),
        });
      }

      if (pathname === "/api/predict" && method === "POST") {
        const body = await readJsonBody(req);
        const prediction = store.predict(body.patient || body, body.modelName);
        return sendJson(res, 200, prediction);
      }

      if (pathname.startsWith("/api/")) {
        return sendJson(res, 404, { error: `API route not found: ${method} ${pathname}` });
      }

      // --- Static Frontend Assets ---
      let reqPath = pathname === "/" ? "/index.html" : pathname;
      const safePath = path.resolve(publicDir, "." + reqPath);
      if (!safePath.startsWith(path.resolve(publicDir))) {
        res.writeHead(403);
        return res.end("Forbidden");
      }

      let targetFile = safePath;
      if (!fs.existsSync(targetFile) || fs.statSync(targetFile).isDirectory()) {
        // SPA fallback to index.html for client-side routes like /insert-dataset
        targetFile = path.join(publicDir, "index.html");
      }

      const ext = path.extname(targetFile).toLowerCase();
      const contentType = MIME_TYPES[ext] || "application/octet-stream";
      const content = fs.readFileSync(targetFile);
      res.writeHead(200, {
        "Content-Type": contentType,
        "Content-Length": content.length,
      });
      res.end(content);
    } catch (err) {
      const status = err.statusCode || 400;
      sendJson(res, status, { error: err.message || "Internal server error" });
    }
  };

  return { handleRequest, store };
}

export function createAppServer(options = {}) {
  const { handleRequest, store } = createRequestHandler(options);
  const server = http.createServer(handleRequest);
  return { server, store };
}

const isMain =
  process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;

if (isMain) {
  const port = Number(process.env.PORT) || 3000;
  const host = process.env.HOST || "0.0.0.0";
  const { server, store } = createAppServer();
  server.listen(port, host, () => {
    console.log(
      `Diabetes ML Studio running at http://${host}:${port} (active dataset: ${store.activeSummary?.datasetName}, best model: ${store.activeSummary?.bestModelName})`
    );
  });
}
