/**
 * Evaluation metrics (accuracy, precision, recall, F1, ROC-AUC, confusion matrix)
 * and Exploratory Data Analysis (EDA) aggregations.
 */

import { computeMedian } from "./preprocessing.js";

export function round4(v) {
  return Math.round(v * 10000) / 10000;
}

export function computeConfusionMatrix(yTrue, yPred) {
  let tn = 0;
  let fp = 0;
  let fn = 0;
  let tp = 0;
  for (let i = 0; i < yTrue.length; i += 1) {
    const t = yTrue[i];
    const p = yPred[i];
    if (t === 0 && p === 0) tn += 1;
    else if (t === 0 && p === 1) fp += 1;
    else if (t === 1 && p === 0) fn += 1;
    else tp += 1;
  }
  return { tn, fp, fn, tp };
}

export function computeRocCurve(yTrue, yProb) {
  const pairs = yTrue.map((y, i) => ({ y, p: yProb[i] }));
  pairs.sort((a, b) => b.p - a.p);

  const totalPos = pairs.filter((x) => x.y === 1).length;
  const totalNeg = pairs.length - totalPos;
  if (totalPos === 0 || totalNeg === 0) {
    return { auc: 0.5, points: [{ fpr: 0, tpr: 0 }, { fpr: 1, tpr: 1 }] };
  }

  const points = [{ fpr: 0, tpr: 0 }];
  let tp = 0;
  let fp = 0;
  let i = 0;
  while (i < pairs.length) {
    const thresh = pairs[i].p;
    while (i < pairs.length && pairs[i].p === thresh) {
      if (pairs[i].y === 1) tp += 1;
      else fp += 1;
      i += 1;
    }
    points.push({ fpr: round4(fp / totalNeg), tpr: round4(tp / totalPos) });
  }

  let auc = 0;
  for (let k = 1; k < points.length; k += 1) {
    const dx = points[k].fpr - points[k - 1].fpr;
    const avgY = (points[k].tpr + points[k - 1].tpr) / 2;
    auc += dx * avgY;
  }

  return { auc: round4(auc), points };
}

export function computeMetrics(yTrue, yPred, yProb) {
  const cm = computeConfusionMatrix(yTrue, yPred);
  const total = yTrue.length || 1;
  const accuracy = (cm.tp + cm.tn) / total;
  const precision = cm.tp + cm.fp > 0 ? cm.tp / (cm.tp + cm.fp) : 0;
  const recall = cm.tp + cm.fn > 0 ? cm.tp / (cm.tp + cm.fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  const negPrecision = cm.tn + cm.fn > 0 ? cm.tn / (cm.tn + cm.fn) : 0;
  const negRecall = cm.tn + cm.fp > 0 ? cm.tn / (cm.tn + cm.fp) : 0;
  const negF1 = negPrecision + negRecall > 0 ? (2 * negPrecision * negRecall) / (negPrecision + negRecall) : 0;

  const roc = computeRocCurve(yTrue, yProb);

  return {
    accuracy: round4(accuracy),
    precision: round4(precision),
    recall: round4(recall),
    f1: round4(f1),
    rocAuc: roc.auc,
    rocCurve: roc.points,
    confusionMatrix: cm,
    perClass: {
      negative: {
        support: cm.tn + cm.fp,
        precision: round4(negPrecision),
        recall: round4(negRecall),
        f1: round4(negF1),
      },
      positive: {
        support: cm.tp + cm.fn,
        precision: round4(precision),
        recall: round4(recall),
        f1: round4(f1),
      },
    },
  };
}

function quantile(sorted, q) {
  if (sorted.length === 0) return 0;
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (sorted[base + 1] !== undefined) {
    return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
  }
  return sorted[base];
}

function featureStats(values) {
  const valid = values.filter((v) => v !== null && v !== undefined && Number.isFinite(v));
  const sorted = [...valid].sort((a, b) => a - b);
  const n = sorted.length;
  if (n === 0) {
    return { count: 0, mean: 0, std: 0, min: 0, q25: 0, median: 0, q75: 0, max: 0 };
  }
  const mean = valid.reduce((a, b) => a + b, 0) / n;
  const variance = n > 1 ? valid.reduce((acc, v) => acc + (v - mean) ** 2, 0) / (n - 1) : 0;
  return {
    count: n,
    mean: Math.round(mean * 100) / 100,
    std: Math.round(Math.sqrt(variance) * 100) / 100,
    min: Math.round(sorted[0] * 100) / 100,
    q25: Math.round(quantile(sorted, 0.25) * 100) / 100,
    median: Math.round(computeMedian(sorted) * 100) / 100,
    q75: Math.round(quantile(sorted, 0.75) * 100) / 100,
    max: Math.round(sorted[n - 1] * 100) / 100,
  };
}

function buildHistogram(values, numBins = 14) {
  const valid = values.filter((v) => v !== null && v !== undefined && Number.isFinite(v));
  if (valid.length === 0) return [];
  const min = Math.min(...valid);
  const max = Math.max(...valid);
  if (min === max) {
    return [{ start: min, end: max, count: valid.length }];
  }
  const width = (max - min) / numBins;
  const bins = Array.from({ length: numBins }, (_, i) => ({
    start: Math.round((min + i * width) * 100) / 100,
    end: Math.round((min + (i + 1) * width) * 100) / 100,
    count: 0,
  }));
  for (const v of valid) {
    const idx = Math.min(numBins - 1, Math.floor((v - min) / width));
    bins[idx].count += 1;
  }
  return bins;
}

function pearsonCorr(rows, colA, colB) {
  const pairs = [];
  for (const r of rows) {
    const a = r[colA];
    const b = r[colB];
    if (a !== null && b !== null && Number.isFinite(a) && Number.isFinite(b)) {
      pairs.push([a, b]);
    }
  }
  const n = pairs.length;
  if (n < 2) return 0;
  let sumA = 0;
  let sumB = 0;
  for (const [a, b] of pairs) {
    sumA += a;
    sumB += b;
  }
  const meanA = sumA / n;
  const meanB = sumB / n;
  let num = 0;
  let denA = 0;
  let denB = 0;
  for (const [a, b] of pairs) {
    const da = a - meanA;
    const db = b - meanB;
    num += da * db;
    denA += da * da;
    denB += db * db;
  }
  const den = Math.sqrt(denA * denB);
  return den > 1e-12 ? Math.round((num / den) * 1000) / 1000 : 0;
}

export function computeEda(rawRows, cleanRows, headers, featureNames, targetColumn, zeroAsMissingCols, zeroCounts, duplicateCount) {
  const diabeticCount = cleanRows.filter((r) => r[targetColumn] === 1).length;
  const nonDiabeticCount = cleanRows.length - diabeticCount;

  const summaryStats = {};
  for (const col of headers) {
    summaryStats[col] = featureStats(rawRows.map((r) => r[col]));
  }

  const missingValues = {};
  for (const col of featureNames) {
    const missing = cleanRows.filter((r) => r[col] === null || r[col] === undefined).length;
    missingValues[col] = {
      count: missing,
      zerosConverted: zeroCounts[col] || 0,
      percent: Math.round((missing / (cleanRows.length || 1)) * 1000) / 10,
    };
  }

  const histograms = {};
  const boxplots = {};
  for (const col of featureNames) {
    histograms[col] = buildHistogram(cleanRows.map((r) => r[col]));
    boxplots[col] = {
      negative: featureStats(cleanRows.filter((r) => r[targetColumn] === 0).map((r) => r[col])),
      positive: featureStats(cleanRows.filter((r) => r[targetColumn] === 1).map((r) => r[col])),
    };
  }

  const corrMatrix = {};
  for (const colA of headers) {
    corrMatrix[colA] = {};
    for (const colB of headers) {
      corrMatrix[colA][colB] = colA === colB ? 1 : pearsonCorr(cleanRows, colA, colB);
    }
  }

  const targetCorrelation = featureNames
    .map((f) => ({ feature: f, correlation: corrMatrix[f][targetColumn] }))
    .sort((a, b) => Math.abs(b.correlation) - Math.abs(a.correlation));

  return {
    totalRawRows: rawRows.length,
    totalCleanRows: cleanRows.length,
    duplicateCount,
    featureCount: featureNames.length,
    zeroAsMissingCols,
    classBalance: {
      negative: nonDiabeticCount,
      positive: diabeticCount,
      negativePct: Math.round((nonDiabeticCount / (cleanRows.length || 1)) * 1000) / 10,
      positivePct: Math.round((diabeticCount / (cleanRows.length || 1)) * 1000) / 10,
    },
    summaryStats,
    missingValues,
    histograms,
    boxplots,
    corrMatrix,
    targetCorrelation,
  };
}
