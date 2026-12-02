import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { parseCsv, validateDataset, serializeCsv } from "../src/ml/csv.js";
import {
  deduplicateRows,
  replaceZerosWithNull,
  stratifiedTrainTestSplit,
  fitPreprocessor,
  transformPreprocessor,
} from "../src/ml/preprocessing.js";
import { runFullPipeline, predictSingle } from "../src/ml/pipeline.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DIABETES_CSV = fs.readFileSync(
  path.resolve(__dirname, "../data/diabetes.csv"),
  "utf8"
);

test("CSV parser and diabetes.csv schema match notebook", () => {
  const { headers, rows } = parseCsv(DIABETES_CSV);
  assert.equal(headers.length, 9);
  assert.equal(rows.length, 768);
  assert.equal(headers[8], "Outcome");

  const roundTrip = parseCsv(serializeCsv(headers, rows.slice(0, 5)));
  assert.equal(roundTrip.rows.length, 5);
  assert.deepEqual(roundTrip.rows[0], rows[0]);
});

test("validateDataset rejects malformed, small, or non-binary CSVs", () => {
  assert.throws(() => validateDataset("a,b\n1,0\n"), /at least 10 rows/);
  const nonBinary = [
    "f1,Outcome",
    ...Array.from({ length: 10 }, (_, i) => `${i},${i % 3}`),
  ].join("\n");
  assert.throws(() => validateDataset(nonBinary), /must be binary/);
});

test("preprocessing deduplicates, replaces hidden zeros, and avoids leakage", () => {
  const validated = validateDataset(DIABETES_CSV);
  const { rows: deduped, duplicateCount } = deduplicateRows(
    validated.rows,
    validated.headers
  );
  assert.equal(duplicateCount, 0);
  assert.equal(deduped.length, 768);

  const { cleaned, zeroCounts } = replaceZerosWithNull(
    deduped,
    validated.zeroAsMissingCols
  );
  assert.deepEqual(zeroCounts, {
    Glucose: 5,
    BloodPressure: 35,
    SkinThickness: 227,
    Insulin: 374,
    BMI: 11,
  });

  // Fit preprocessor only on train rows with known values; test outlier does not affect train median
  const XTrain = [
    [10, 100],
    [20, 200],
    [30, null],
  ];
  const prep = fitPreprocessor(XTrain);
  assert.deepEqual(prep.medians, [20, 150]);
  const transformed = transformPreprocessor(prep, [[20, null]]);
  assert.ok(Math.abs(transformed[0][0]) < 1e-9);
});

test("stratifiedTrainTestSplit preserves class proportions", () => {
  const X = Array.from({ length: 100 }, (_, i) => [i]);
  const y = Array.from({ length: 100 }, (_, i) => (i < 35 ? 1 : 0));
  const split = stratifiedTrainTestSplit(X, y, 0.2, 42);
  assert.equal(split.XTrain.length, 80);
  assert.equal(split.XTest.length, 20);
  assert.equal(split.yTest.filter((v) => v === 1).length, 7);
});

test("full ML pipeline trains all 4 classifiers and predicts notebook sample", () => {
  const { summary, artifacts } = runFullPipeline({
    csvText: DIABETES_CSV,
    tune: true,
  });

  assert.equal(summary.models.length, 4);
  assert.equal(summary.split.trainCount, 614);
  assert.equal(summary.split.testCount, 154);

  for (const m of summary.models) {
    assert.ok(m.testAccuracy >= 0.70, `${m.model} accuracy too low: ${m.testAccuracy}`);
    assert.ok(m.rocAuc >= 0.78, `${m.model} ROC-AUC too low: ${m.rocAuc}`);
    assert.ok(m.f1Score >= 0.60, `${m.model} F1 too low: ${m.f1Score}`);
  }

  const sample = {
    Pregnancies: 2,
    Glucose: 150,
    BloodPressure: 80,
    SkinThickness: 30,
    Insulin: 0,
    BMI: 33.5,
    DiabetesPedigreeFunction: 0.55,
    Age: 45,
  };
  const pred = predictSingle(artifacts, sample);
  assert.equal(pred.label, 1);
  assert.equal(pred.predictionText, "DIABETIC");
  assert.equal(pred.imputedValues.Insulin.imputed, true);
  assert.ok(pred.imputedValues.Insulin.value > 0);
  assert.equal(Object.keys(pred.consensus).length, 4);
});
