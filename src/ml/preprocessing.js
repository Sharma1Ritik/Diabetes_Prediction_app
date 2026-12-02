/**
 * Data preprocessing, deterministic PRNG, stratified splitting, and
 * leak-free MedianImputer + StandardScaler pipeline utilities.
 */

export function createRng(seed = 42) {
  let state = seed >>> 0;
  return function nextRandom() {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function shuffleWithRng(arr, rng) {
  const copy = [...arr];
  for (let i = copy.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

export function deduplicateRows(rows, headers) {
  const seen = new Set();
  const deduped = [];
  for (const row of rows) {
    const key = headers.map((h) => (row[h] === null ? "__NULL__" : String(row[h]))).join("|");
    if (!seen.has(key)) {
      seen.add(key);
      deduped.push({ ...row });
    }
  }
  return {
    rows: deduped,
    duplicateCount: rows.length - deduped.length,
  };
}

export function replaceZerosWithNull(rows, zeroAsMissingCols) {
  const zeroCounts = {};
  for (const col of zeroAsMissingCols) {
    zeroCounts[col] = 0;
  }

  const cleaned = rows.map((row) => {
    const next = { ...row };
    for (const col of zeroAsMissingCols) {
      if (next[col] === 0) {
        zeroCounts[col] += 1;
        next[col] = null;
      }
    }
    return next;
  });

  return { cleaned, zeroCounts };
}

export function extractXY(rows, featureNames, targetColumn) {
  const X = rows.map((r) => featureNames.map((f) => r[f]));
  const y = rows.map((r) => r[targetColumn]);
  return { X, y };
}

export function stratifiedTrainTestSplit(X, y, testSize = 0.2, seed = 42) {
  const rng = createRng(seed);
  const idx0 = [];
  const idx1 = [];
  for (let i = 0; i < y.length; i += 1) {
    if (y[i] === 1) idx1.push(i);
    else idx0.push(i);
  }

  const s0 = shuffleWithRng(idx0, rng);
  const s1 = shuffleWithRng(idx1, rng);

  const nTest0 = Math.max(1, Math.min(s0.length - 1, Math.round(s0.length * testSize)));
  const nTest1 = Math.max(1, Math.min(s1.length - 1, Math.round(s1.length * testSize)));

  const testIndices = shuffleWithRng([...s0.slice(0, nTest0), ...s1.slice(0, nTest1)], rng);
  const trainIndices = shuffleWithRng([...s0.slice(nTest0), ...s1.slice(nTest1)], rng);

  return {
    XTrain: trainIndices.map((i) => X[i]),
    yTrain: trainIndices.map((i) => y[i]),
    XTest: testIndices.map((i) => X[i]),
    yTest: testIndices.map((i) => y[i]),
  };
}

export function stratifiedKFold(y, nSplits = 5, seed = 42) {
  const rng = createRng(seed);
  const idx0 = [];
  const idx1 = [];
  for (let i = 0; i < y.length; i += 1) {
    if (y[i] === 1) idx1.push(i);
    else idx0.push(i);
  }
  const effectiveSplits = Math.max(2, Math.min(nSplits, idx0.length, idx1.length));
  const s0 = shuffleWithRng(idx0, rng);
  const s1 = shuffleWithRng(idx1, rng);

  const folds = Array.from({ length: effectiveSplits }, () => []);
  s0.forEach((idx, i) => folds[i % effectiveSplits].push(idx));
  s1.forEach((idx, i) => folds[i % effectiveSplits].push(idx));

  return folds.map((valIdx, foldIndex) => {
    const valSet = new Set(valIdx);
    const trainIdx = [];
    for (let i = 0; i < y.length; i += 1) {
      if (!valSet.has(i)) trainIdx.push(i);
    }
    return { foldIndex, trainIdx, valIdx };
  });
}

export function computeMedian(sortedValues) {
  if (sortedValues.length === 0) return 0;
  const mid = Math.floor(sortedValues.length / 2);
  return sortedValues.length % 2 === 1
    ? sortedValues[mid]
    : (sortedValues[mid - 1] + sortedValues[mid]) / 2;
}

export function fitPreprocessor(XTrain) {
  const nFeatures = XTrain[0].length;
  const medians = new Array(nFeatures).fill(0);

  for (let j = 0; j < nFeatures; j += 1) {
    const valid = [];
    for (let i = 0; i < XTrain.length; i += 1) {
      const val = XTrain[i][j];
      if (val !== null && val !== undefined && Number.isFinite(val)) {
        valid.push(val);
      }
    }
    valid.sort((a, b) => a - b);
    medians[j] = computeMedian(valid);
  }

  const imputed = XTrain.map((row) =>
    row.map((val, j) => (val !== null && val !== undefined && Number.isFinite(val) ? val : medians[j]))
  );

  const means = new Array(nFeatures).fill(0);
  const stds = new Array(nFeatures).fill(1);
  const n = imputed.length;

  for (let j = 0; j < nFeatures; j += 1) {
    let sum = 0;
    for (let i = 0; i < n; i += 1) sum += imputed[i][j];
    const mean = sum / n;
    means[j] = mean;

    let sq = 0;
    for (let i = 0; i < n; i += 1) {
      const d = imputed[i][j] - mean;
      sq += d * d;
    }
    const std = Math.sqrt(sq / n);
    stds[j] = std > 1e-12 ? std : 1;
  }

  return { medians, means, stds };
}

export function transformPreprocessor(state, X) {
  const { medians, means, stds } = state;
  return X.map((row) =>
    row.map((val, j) => {
      const imputed = val !== null && val !== undefined && Number.isFinite(val) ? val : medians[j];
      return (imputed - means[j]) / stds[j];
    })
  );
}
