import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { EventEmitter } from "node:events";
import { fileURLToPath } from "node:url";

import { createRequestHandler } from "../src/server.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_CSV = fs.readFileSync(
  path.resolve(__dirname, "../data/diabetes.csv"),
  "utf8"
);

function buildCustomCsv() {
  const rows = ["FeatureA,FeatureB,FeatureC,Diagnosis"];
  for (let i = 0; i < 20; i += 1) {
    rows.push(`${10 + i},${20 + i * 0.5},${1 + (i % 3)},0`);
  }
  for (let i = 0; i < 20; i += 1) {
    rows.push(`${160 + i},${40 + i * 0.5},${4 + (i % 3)},1`);
  }
  return rows.join("\n") + "\n";
}

async function invoke(handleRequest, method, url, body) {
  const req = new EventEmitter();
  req.method = method;
  req.url = url;
  req.headers = { host: "127.0.0.1:3000" };
  req.destroy = () => {};

  const chunks = [];
  let statusCode = 200;
  let headers = {};

  const done = new Promise((resolve) => {
    const res = {
      writeHead(code, hdrs = {}) {
        statusCode = code;
        headers = hdrs;
      },
      end(data) {
        if (data !== undefined && data !== null) {
          chunks.push(Buffer.isBuffer(data) ? data : Buffer.from(String(data)));
        }
        const text = Buffer.concat(chunks).toString("utf8");
        resolve({
          status: statusCode,
          headers,
          text,
          json: () => JSON.parse(text),
        });
      },
    };

    handleRequest(req, res);
    process.nextTick(() => {
      if (body !== undefined) {
        req.emit("data", Buffer.from(JSON.stringify(body), "utf8"));
      }
      req.emit("end");
    });
  });

  return done;
}

test("HTTP handler supports summary, dataset upload, row append, predict, and reset", async (t) => {
  const tmpDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "diabetes-ml-test-"));
  fs.writeFileSync(path.join(tmpDataDir, "diabetes.csv"), DEFAULT_CSV, "utf8");

  const { handleRequest } = createRequestHandler({ dataDir: tmpDataDir });

  t.after(() => {
    fs.rmSync(tmpDataDir, { recursive: true, force: true });
  });

  // 1. Static HTML page
  const htmlRes = await invoke(handleRequest, "GET", "/");
  assert.equal(htmlRes.status, 200);
  assert.match(htmlRes.text, /Diabetes ML Studio/);

  // 2. Health & Summary
  const health = (await invoke(handleRequest, "GET", "/api/health")).json();
  assert.equal(health.status, "ok");
  assert.equal(health.activeDatasetId, "default");

  const summary = (await invoke(handleRequest, "GET", "/api/summary")).json();
  assert.equal(summary.eda.totalCleanRows, 768);
  assert.equal(summary.models.length, 4);

  // 3. Upload a brand-new custom dataset with different columns
  const uploadRes = await invoke(handleRequest, "POST", "/api/datasets/upload", {
    name: "Custom Lab Cohort",
    csvText: buildCustomCsv(),
    targetColumn: "Diagnosis",
    zeroAsMissingCols: [],
    testSize: 0.2,
    tune: false,
  });
  assert.equal(uploadRes.status, 201);
  const uploaded = uploadRes.json();
  assert.equal(uploaded.summary.datasetName, "Custom Lab Cohort");
  assert.equal(uploaded.summary.eda.totalCleanRows, 40);
  assert.deepEqual(uploaded.summary.featureNames, ["FeatureA", "FeatureB", "FeatureC"]);
  const customId = uploaded.dataset.id;

  // 4. Reject invalid CSV upload cleanly
  const badUpload = await invoke(handleRequest, "POST", "/api/datasets/upload", {
    name: "Bad",
    csvText: "a,b\n1,2\n",
  });
  assert.equal(badUpload.status, 400);

  // 5. Append a new row to the custom dataset and verify row count increments
  const appendRes = await invoke(handleRequest, "POST", "/api/datasets/append", {
    rows: [{ FeatureA: 175, FeatureB: 45, FeatureC: 5, Diagnosis: 1 }],
    tune: false,
  });
  assert.equal(appendRes.status, 201);
  const appended = appendRes.json();
  assert.equal(appended.summary.eda.totalCleanRows, 41);

  // 6. Predict on the custom dataset
  const predRes = await invoke(handleRequest, "POST", "/api/predict", {
    patient: { FeatureA: 180, FeatureB: 48, FeatureC: 5 },
  });
  assert.equal(predRes.status, 200);
  const predJson = predRes.json();
  assert.equal(predJson.label, 1);

  // 7. Activate default dataset and delete custom dataset
  const resetRes = await invoke(handleRequest, "POST", "/api/datasets/activate", {
    id: "default",
  });
  assert.equal(resetRes.status, 200);
  assert.equal(resetRes.json().summary.datasetId, "default");

  const delRes = await invoke(
    handleRequest,
    "DELETE",
    `/api/datasets/${encodeURIComponent(customId)}`
  );
  assert.equal(delRes.status, 200);
});
