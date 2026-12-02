/**
 * Persistent dataset manager for default diabetes.csv and user-inserted datasets.
 * Keeps the built-in default dataset immutable and caches the active ML pipeline.
 */

import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { parseCsv, serializeCsv } from "./ml/csv.js";
import { runFullPipeline, predictSingle } from "./ml/pipeline.js";

export class DatasetStore {
  constructor(dataDir) {
    this.dataDir = dataDir;
    this.defaultCsvPath = path.join(dataDir, "diabetes.csv");
    this.customDir = path.join(dataDir, "custom");
    this.statePath = path.join(dataDir, "state.json");
    this.activeId = "default";
    this.activeCsvText = "";
    this.activeParsed = null;
    this.activeSummary = null;
    this.activeArtifacts = null;
  }

  ensureDirs() {
    fs.mkdirSync(this.customDir, { recursive: true });
  }

  readState() {
    if (fs.existsSync(this.statePath)) {
      try {
        const parsed = JSON.parse(fs.readFileSync(this.statePath, "utf8"));
        if (parsed && typeof parsed.activeId === "string") {
          return parsed.activeId;
        }
      } catch {
        // ignore corrupted state and reset to default
      }
    }
    return "default";
  }

  writeState(activeId) {
    fs.writeFileSync(this.statePath, JSON.stringify({ activeId }, null, 2), "utf8");
  }

  getCustomMetaPath(id) {
    return path.join(this.customDir, `${id}.meta.json`);
  }

  getCustomCsvPath(id) {
    return path.join(this.customDir, `${id}.csv`);
  }

  loadDatasetConfig(id) {
    if (id === "default") {
      if (!fs.existsSync(this.defaultCsvPath)) {
        throw new Error(`Default dataset missing at ${this.defaultCsvPath}`);
      }
      return {
        id: "default",
        name: "Pima Indians Diabetes (Default)",
        csvText: fs.readFileSync(this.defaultCsvPath, "utf8"),
        targetColumn: "Outcome",
        zeroAsMissingCols: ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"],
        testSize: 0.2,
        isDefault: true,
        createdAt: null,
      };
    }

    const metaPath = this.getCustomMetaPath(id);
    const csvPath = this.getCustomCsvPath(id);
    if (!fs.existsSync(metaPath) || !fs.existsSync(csvPath)) {
      throw new Error(`Dataset "${id}" not found.`);
    }
    const meta = JSON.parse(fs.readFileSync(metaPath, "utf8"));
    return {
      ...meta,
      csvText: fs.readFileSync(csvPath, "utf8"),
      isDefault: false,
    };
  }

  trainAndActivate(config, tune = true) {
    const { summary, artifacts } = runFullPipeline({
      id: config.id,
      name: config.name,
      csvText: config.csvText,
      targetColumn: config.targetColumn,
      zeroAsMissingCols: config.zeroAsMissingCols,
      testSize: config.testSize ?? 0.2,
      seed: 42,
      tune,
    });

    this.activeId = config.id;
    this.activeCsvText = config.csvText;
    this.activeParsed = parseCsv(config.csvText);
    this.activeSummary = summary;
    this.activeArtifacts = artifacts;
    this.writeState(config.id);
    return summary;
  }

  init() {
    this.ensureDirs();
    const desiredId = this.readState();
    try {
      const cfg = this.loadDatasetConfig(desiredId);
      return this.trainAndActivate(cfg, true);
    } catch {
      const cfg = this.loadDatasetConfig("default");
      return this.trainAndActivate(cfg, true);
    }
  }

  listDatasets() {
    this.ensureDirs();
    const defaultCfg = this.loadDatasetConfig("default");
    const defaultRows = parseCsv(defaultCfg.csvText).rows.length;
    const list = [
      {
        id: "default",
        name: defaultCfg.name,
        rowCount: defaultRows,
        targetColumn: defaultCfg.targetColumn,
        zeroAsMissingCols: defaultCfg.zeroAsMissingCols,
        isDefault: true,
        isActive: this.activeId === "default",
        createdAt: null,
      },
    ];

    const files = fs.readdirSync(this.customDir).filter((f) => f.endsWith(".meta.json"));
    for (const file of files) {
      try {
        const meta = JSON.parse(fs.readFileSync(path.join(this.customDir, file), "utf8"));
        list.push({
          id: meta.id,
          name: meta.name,
          rowCount: meta.rowCount,
          targetColumn: meta.targetColumn,
          zeroAsMissingCols: meta.zeroAsMissingCols,
          isDefault: false,
          isActive: this.activeId === meta.id,
          createdAt: meta.createdAt,
        });
      } catch {
        // skip invalid meta
      }
    }
    return list;
  }

  getActiveRows(offset = 0, limit = 25, search = "") {
    if (!this.activeParsed) {
      this.init();
    }
    const { headers, rows } = this.activeParsed;
    const term = String(search || "").trim().toLowerCase();
    let indexed = rows.map((row, i) => ({ _rowNumber: i + 1, ...row }));
    if (term) {
      indexed = indexed.filter((r) =>
        headers.some((h) => String(r[h] ?? "").toLowerCase().includes(term))
      );
    }
    const total = indexed.length;
    const slice = indexed.slice(offset, offset + limit);
    return {
      headers,
      total,
      offset,
      limit,
      rows: slice,
    };
  }

  uploadDataset({ name, csvText, targetColumn, zeroAsMissingCols, testSize = 0.2, tune = true }) {
    this.ensureDirs();
    const cleanName = String(name || "").trim() || `Custom Dataset ${new Date().toISOString().slice(0, 16)}`;
    const id = `ds-${Date.now()}-${crypto.randomBytes(3).toString("hex")}`;

    const parsed = parseCsv(csvText);
    const config = {
      id,
      name: cleanName,
      csvText,
      targetColumn: targetColumn || (parsed.headers.includes("Outcome") ? "Outcome" : parsed.headers[parsed.headers.length - 1]),
      zeroAsMissingCols: Array.isArray(zeroAsMissingCols)
        ? zeroAsMissingCols
        : ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"].filter((c) =>
            parsed.headers.includes(c)
          ),
      testSize: Math.min(0.4, Math.max(0.1, Number(testSize) || 0.2)),
      rowCount: parsed.rows.length,
      createdAt: new Date().toISOString(),
    };

    // Validate & train before persisting so invalid datasets never get saved
    const summary = this.trainAndActivate(config, tune);

    const { csvText: _ignored, ...meta } = config;
    fs.writeFileSync(this.getCustomCsvPath(id), csvText, "utf8");
    fs.writeFileSync(this.getCustomMetaPath(id), JSON.stringify(meta, null, 2), "utf8");

    return { dataset: meta, summary };
  }

  appendRows({ rows: newRows, customName, tune = true }) {
    if (!Array.isArray(newRows) || newRows.length === 0) {
      throw new Error("Provide at least one row to insert.");
    }
    if (!this.activeParsed) this.init();

    const currentCfg = this.loadDatasetConfig(this.activeId);
    const { headers, rows: existingRows } = parseCsv(currentCfg.csvText);

    const normalizedNewRows = newRows.map((rawRow, idx) => {
      const obj = {};
      for (const h of headers) {
        const val = rawRow[h];
        if (val === "" || val === null || val === undefined) {
          if (h === currentCfg.targetColumn) {
            throw new Error(`Target column "${h}" cannot be empty in inserted row ${idx + 1}.`);
          }
          obj[h] = null;
        } else {
          const num = Number(val);
          if (!Number.isFinite(num)) {
            throw new Error(`Invalid numeric value "${val}" for "${h}" in row ${idx + 1}.`);
          }
          obj[h] = num;
        }
      }
      return obj;
    });

    const combinedRows = [...existingRows, ...normalizedNewRows];
    const combinedCsv = serializeCsv(headers, combinedRows);

    // Never mutate default dataset directly; fork into a custom dataset if default is active
    if (this.activeId === "default") {
      return this.uploadDataset({
        name: customName || `Extended Diabetes Dataset (+${normalizedNewRows.length} rows)`,
        csvText: combinedCsv,
        targetColumn: currentCfg.targetColumn,
        zeroAsMissingCols: currentCfg.zeroAsMissingCols,
        testSize: currentCfg.testSize ?? 0.2,
        tune,
      });
    }

    const updatedCfg = {
      ...currentCfg,
      csvText: combinedCsv,
      rowCount: combinedRows.length,
    };
    const summary = this.trainAndActivate(updatedCfg, tune);

    const { csvText: _ignored, isDefault: _d, ...meta } = updatedCfg;
    fs.writeFileSync(this.getCustomCsvPath(currentCfg.id), combinedCsv, "utf8");
    fs.writeFileSync(this.getCustomMetaPath(currentCfg.id), JSON.stringify(meta, null, 2), "utf8");

    return { dataset: meta, summary };
  }

  activateDataset(id) {
    const cfg = this.loadDatasetConfig(id);
    return this.trainAndActivate(cfg, true);
  }

  deleteDataset(id) {
    if (id === "default") {
      throw new Error("The built-in default dataset cannot be deleted.");
    }
    const metaPath = this.getCustomMetaPath(id);
    const csvPath = this.getCustomCsvPath(id);
    if (!fs.existsSync(metaPath) && !fs.existsSync(csvPath)) {
      throw new Error(`Dataset "${id}" not found.`);
    }
    if (fs.existsSync(metaPath)) fs.unlinkSync(metaPath);
    if (fs.existsSync(csvPath)) fs.unlinkSync(csvPath);

    if (this.activeId === id) {
      const cfg = this.loadDatasetConfig("default");
      return this.trainAndActivate(cfg, true);
    }
    return this.activeSummary;
  }

  predict(patientInput, modelName) {
    if (!this.activeArtifacts) this.init();
    return predictSingle(this.activeArtifacts, patientInput, modelName);
  }
}
