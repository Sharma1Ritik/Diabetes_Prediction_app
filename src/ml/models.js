/**
 * Machine Learning classifiers matching diabetes_classification.ipynb:
 *   1. Logistic Regression (L2-regularized, class_weight='balanced')
 *   2. K-Nearest Neighbors (Euclidean / Manhattan, uniform / distance weights)
 *   3. Decision Tree (CART with Gini / Entropy, class_weight='balanced')
 *   4. Support Vector Machine (RBF / Linear kernel SMO + Platt probability scaling)
 */

function computeClassWeights(y) {
  let n0 = 0;
  let n1 = 0;
  for (const label of y) {
    if (label === 1) n1 += 1;
    else n0 += 1;
  }
  const n = y.length;
  const w0 = n0 > 0 ? n / (2 * n0) : 1;
  const w1 = n1 > 0 ? n / (2 * n1) : 1;
  return y.map((label) => (label === 1 ? w1 : w0));
}

function sigmoid(z) {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

// ============================================================================
// 1. Logistic Regression
// ============================================================================
export function trainLogisticRegression(X, y, params = {}) {
  const C = params.C ?? 0.1;
  const maxIter = params.maxIter ?? 500;
  const n = X.length;
  const d = X[0].length;
  const sampleWeights = computeClassWeights(y);
  const weightSum = sampleWeights.reduce((a, b) => a + b, 0) || n;

  const w = new Float64Array(d);
  let b = 0;

  // Adam optimizer state
  const mW = new Float64Array(d);
  const vW = new Float64Array(d);
  let mB = 0;
  let vB = 0;
  const lr = 0.08;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const regLambda = 1 / (C * weightSum);

  for (let iter = 1; iter <= maxIter; iter += 1) {
    const gradW = new Float64Array(d);
    let gradB = 0;

    for (let i = 0; i < n; i += 1) {
      let z = b;
      const row = X[i];
      for (let j = 0; j < d; j += 1) z += w[j] * row[j];
      const p = sigmoid(z);
      const err = (p - y[i]) * sampleWeights[i];
      gradB += err;
      for (let j = 0; j < d; j += 1) {
        gradW[j] += err * row[j];
      }
    }

    gradB /= weightSum;
    for (let j = 0; j < d; j += 1) {
      gradW[j] = gradW[j] / weightSum + regLambda * w[j];
    }

    const b1t = 1 - beta1 ** iter;
    const b2t = 1 - beta2 ** iter;

    mB = beta1 * mB + (1 - beta1) * gradB;
    vB = beta2 * vB + (1 - beta2) * gradB * gradB;
    b -= lr * (mB / b1t) / (Math.sqrt(vB / b2t) + eps);

    for (let j = 0; j < d; j += 1) {
      mW[j] = beta1 * mW[j] + (1 - beta1) * gradW[j];
      vW[j] = beta2 * vW[j] + (1 - beta2) * gradW[j] * gradW[j];
      w[j] -= lr * (mW[j] / b1t) / (Math.sqrt(vW[j] / b2t) + eps);
    }
  }

  const coefficients = Array.from(w, (v) => Math.round(v * 10000) / 10000);
  const intercept = Math.round(b * 10000) / 10000;

  return {
    type: "Logistic Regression",
    params: { C },
    coefficients,
    intercept,
    predictProba(XQuery) {
      return XQuery.map((row) => {
        let z = b;
        for (let j = 0; j < d; j += 1) z += w[j] * row[j];
        return sigmoid(z);
      });
    },
    predict(XQuery) {
      return this.predictProba(XQuery).map((p) => (p >= 0.5 ? 1 : 0));
    },
  };
}

// ============================================================================
// 2. K-Nearest Neighbors
// ============================================================================
export function trainKNN(X, y, params = {}) {
  const nNeighbors = Math.min(params.n_neighbors ?? 9, X.length);
  const weights = params.weights ?? "distance";
  const metric = params.metric ?? "euclidean";
  const trainX = X;
  const trainY = y;

  function distance(a, b) {
    let sum = 0;
    if (metric === "manhattan") {
      for (let j = 0; j < a.length; j += 1) sum += Math.abs(a[j] - b[j]);
      return sum;
    }
    for (let j = 0; j < a.length; j += 1) {
      const diff = a[j] - b[j];
      sum += diff * diff;
    }
    return Math.sqrt(sum);
  }

  return {
    type: "KNN",
    params: { n_neighbors: nNeighbors, weights, metric },
    predictProba(XQuery) {
      return XQuery.map((row) => {
        const dists = new Array(trainX.length);
        for (let i = 0; i < trainX.length; i += 1) {
          dists[i] = { dist: distance(row, trainX[i]), label: trainY[i] };
        }
        dists.sort((a, b) => a.dist - b.dist);
        const top = dists.slice(0, nNeighbors);

        if (weights === "distance") {
          const exact = top.filter((t) => t.dist < 1e-12);
          if (exact.length > 0) {
            return exact.filter((t) => t.label === 1).length / exact.length;
          }
          let wPos = 0;
          let wTotal = 0;
          for (const t of top) {
            const wt = 1 / t.dist;
            wTotal += wt;
            if (t.label === 1) wPos += wt;
          }
          return wTotal > 0 ? wPos / wTotal : 0.5;
        }
        let pos = 0;
        for (const t of top) if (t.label === 1) pos += 1;
        return pos / top.length;
      });
    },
    predict(XQuery) {
      return this.predictProba(XQuery).map((p) => (p >= 0.5 ? 1 : 0));
    },
  };
}

// ============================================================================
// 3. Decision Tree (CART)
// ============================================================================
function impurity(w0, w1, criterion) {
  const total = w0 + w1;
  if (total <= 0) return 0;
  const p0 = w0 / total;
  const p1 = w1 / total;
  if (criterion === "entropy") {
    let e = 0;
    if (p0 > 1e-12) e -= p0 * Math.log2(p0);
    if (p1 > 1e-12) e -= p1 * Math.log2(p1);
    return e;
  }
  return 1 - p0 * p0 - p1 * p1;
}

export function trainDecisionTree(X, y, params = {}, featureNames = []) {
  const maxDepth = params.max_depth ?? 6;
  const minSamplesLeaf = Math.max(1, Math.min(params.min_samples_leaf ?? 20, Math.floor(X.length / 4)));
  const criterion = params.criterion ?? "gini";
  const d = X[0].length;
  const sampleWeights = computeClassWeights(y);
  const rawImportances = new Float64Array(d);

  function buildNode(indices, depth) {
    let w0 = 0;
    let w1 = 0;
    let c0 = 0;
    let c1 = 0;
    for (const idx of indices) {
      if (y[idx] === 1) {
        w1 += sampleWeights[idx];
        c1 += 1;
      } else {
        w0 += sampleWeights[idx];
        c0 += 1;
      }
    }
    const wTotal = w0 + w1;
    const nodeImp = impurity(w0, w1, criterion);
    const prob1 = wTotal > 0 ? w1 / wTotal : 0.5;
    const predClass = prob1 >= 0.5 ? 1 : 0;

    if (
      depth >= maxDepth ||
      indices.length < 2 * minSamplesLeaf ||
      w0 < 1e-12 ||
      w1 < 1e-12
    ) {
      return {
        leaf: true,
        depth,
        samples: indices.length,
        counts: [c0, c1],
        weights: [Math.round(w0 * 100) / 100, Math.round(w1 * 100) / 100],
        impurity: Math.round(nodeImp * 1000) / 1000,
        prob1,
        predictedClass: predClass,
      };
    }

    let bestGain = 1e-9;
    let bestFeat = -1;
    let bestThresh = 0;
    let bestLeft = null;
    let bestRight = null;

    for (let feat = 0; feat < d; feat += 1) {
      const sorted = [...indices].sort((a, b) => X[a][feat] - X[b][feat]);
      let leftW0 = 0;
      let leftW1 = 0;
      let leftCount = 0;

      for (let pos = 0; pos < sorted.length - 1; pos += 1) {
        const idx = sorted[pos];
        const nextIdx = sorted[pos + 1];
        if (y[idx] === 1) leftW1 += sampleWeights[idx];
        else leftW0 += sampleWeights[idx];
        leftCount += 1;

        const rightCount = sorted.length - leftCount;
        if (X[idx][feat] === X[nextIdx][feat]) continue;
        if (leftCount < minSamplesLeaf || rightCount < minSamplesLeaf) continue;

        const rightW0 = w0 - leftW0;
        const rightW1 = w1 - leftW1;
        const leftW = leftW0 + leftW1;
        const rightW = rightW0 + rightW1;

        const gain =
          wTotal * nodeImp -
          leftW * impurity(leftW0, leftW1, criterion) -
          rightW * impurity(rightW0, rightW1, criterion);

        if (gain > bestGain) {
          bestGain = gain;
          bestFeat = feat;
          bestThresh = (X[idx][feat] + X[nextIdx][feat]) / 2;
          bestLeft = sorted.slice(0, pos + 1);
          bestRight = sorted.slice(pos + 1);
        }
      }
    }

    if (bestFeat === -1) {
      return {
        leaf: true,
        depth,
        samples: indices.length,
        counts: [c0, c1],
        weights: [Math.round(w0 * 100) / 100, Math.round(w1 * 100) / 100],
        impurity: Math.round(nodeImp * 1000) / 1000,
        prob1,
        predictedClass: predClass,
      };
    }

    rawImportances[bestFeat] += bestGain;

    return {
      leaf: false,
      depth,
      featureIndex: bestFeat,
      featureName: featureNames[bestFeat] || `f${bestFeat}`,
      threshold: Math.round(bestThresh * 1000) / 1000,
      samples: indices.length,
      counts: [c0, c1],
      weights: [Math.round(w0 * 100) / 100, Math.round(w1 * 100) / 100],
      impurity: Math.round(nodeImp * 1000) / 1000,
      prob1,
      predictedClass: predClass,
      left: buildNode(bestLeft, depth + 1),
      right: buildNode(bestRight, depth + 1),
    };
  }

  const allIndices = Array.from({ length: X.length }, (_, i) => i);
  const root = buildNode(allIndices, 0);

  const impSum = rawImportances.reduce((a, b) => a + b, 0);
  const featureImportances = Array.from(rawImportances, (v) =>
    impSum > 0 ? Math.round((v / impSum) * 10000) / 10000 : 0
  );

  function predictRow(node, row) {
    if (node.leaf) return node.prob1;
    if (row[node.featureIndex] <= node.threshold) return predictRow(node.left, row);
    return predictRow(node.right, row);
  }

  function snapshotTree(node, maxDisplayDepth = 3) {
    const base = {
      leaf: node.leaf || node.depth >= maxDisplayDepth,
      depth: node.depth,
      samples: node.samples,
      counts: node.counts,
      impurity: node.impurity,
      prob1: Math.round(node.prob1 * 1000) / 1000,
      predictedClass: node.predictedClass,
      featureName: node.featureName ?? null,
      threshold: node.threshold ?? null,
    };
    if (!base.leaf && !node.leaf) {
      base.left = snapshotTree(node.left, maxDisplayDepth);
      base.right = snapshotTree(node.right, maxDisplayDepth);
    }
    return base;
  }

  return {
    type: "Decision Tree",
    params: { criterion, max_depth: maxDepth, min_samples_leaf: minSamplesLeaf },
    featureImportances,
    treeSnapshot: snapshotTree(root, 3),
    predictProba(XQuery) {
      return XQuery.map((row) => predictRow(root, row));
    },
    predict(XQuery) {
      return this.predictProba(XQuery).map((p) => (p >= 0.5 ? 1 : 0));
    },
  };
}

// ============================================================================
// 4. Support Vector Machine (SMO + Platt Scaling)
// ============================================================================
function fitPlattScaling(scores, y) {
  let A = 1.0;
  let B = 0.0;
  const n = scores.length;
  const sampleWeights = computeClassWeights(y);
  const weightSum = sampleWeights.reduce((a, b) => a + b, 0) || n;
  let mA = 0, vA = 0, mB = 0, vB = 0;
  const lr = 0.1;

  for (let iter = 1; iter <= 300; iter += 1) {
    let gA = 0;
    let gB = 0;
    for (let i = 0; i < n; i += 1) {
      const p = sigmoid(A * scores[i] + B);
      const err = (p - y[i]) * sampleWeights[i];
      gA += err * scores[i];
      gB += err;
    }
    gA = gA / weightSum + 1e-4 * A;
    gB /= weightSum;

    mA = 0.9 * mA + 0.1 * gA;
    vA = 0.999 * vA + 0.001 * gA * gA;
    mB = 0.9 * mB + 0.1 * gB;
    vB = 0.999 * vB + 0.001 * gB * gB;

    const b1 = 1 - 0.9 ** iter;
    const b2 = 1 - 0.999 ** iter;
    A -= lr * (mA / b1) / (Math.sqrt(vA / b2) + 1e-8);
    B -= lr * (mB / b1) / (Math.sqrt(vB / b2) + 1e-8);
  }
  return { A, B };
}

export function trainSVM(X, y, params = {}) {
  const C = params.C ?? 1;
  const kernel = params.kernel ?? "rbf";
  const d = X[0].length;
  const gamma =
    params.gamma === "scale" || params.gamma === undefined
      ? 1 / Math.max(1, d)
      : params.gamma;

  const n = X.length;
  const ySigned = y.map((v) => (v === 1 ? 1 : -1));
  const weights = computeClassWeights(y);
  const Cvec = weights.map((w) => C * w);

  function kernelVal(a, b) {
    if (kernel === "linear") {
      let dot = 0;
      for (let j = 0; j < d; j += 1) dot += a[j] * b[j];
      return dot;
    }
    let sq = 0;
    for (let j = 0; j < d; j += 1) {
      const diff = a[j] - b[j];
      sq += diff * diff;
    }
    return Math.exp(-gamma * sq);
  }

  // Precompute symmetric kernel matrix for fast SMO updates
  const K = Array.from({ length: n }, () => new Float64Array(n));
  for (let i = 0; i < n; i += 1) {
    K[i][i] = kernelVal(X[i], X[i]);
    for (let j = i + 1; j < n; j += 1) {
      const v = kernelVal(X[i], X[j]);
      K[i][j] = v;
      K[j][i] = v;
    }
  }

  const alphas = new Float64Array(n);
  const fCache = new Float64Array(n); // w^T phi(x_i) without b
  let b = 0;
  const tol = 1e-3;
  const maxPasses = n > 900 ? 40 : 120;

  function examineExample(i) {
    const Ei = fCache[i] + b - ySigned[i];
    if (
      !(
        (ySigned[i] * Ei < -tol && alphas[i] < Cvec[i]) ||
        (ySigned[i] * Ei > tol && alphas[i] > 0)
      )
    ) {
      return 0;
    }

    // Prefer non-bound support vectors maximizing |Ei - Ej|
    let j = -1;
    let maxStep = -1;
    for (let k = 0; k < n; k += 1) {
      if (k === i) continue;
      if (alphas[k] > 1e-7 && alphas[k] < Cvec[k] - 1e-7) {
        const Ek = fCache[k] + b - ySigned[k];
        const step = Math.abs(Ei - Ek);
        if (step > maxStep) {
          maxStep = step;
          j = k;
        }
      }
    }
    if (j === -1) {
      for (let k = 0; k < n; k += 1) {
        if (k === i) continue;
        const Ek = fCache[k] + b - ySigned[k];
        const step = Math.abs(Ei - Ek);
        if (step > maxStep) {
          maxStep = step;
          j = k;
        }
      }
    }
    if (j === -1) return 0;

    const Ej = fCache[j] + b - ySigned[j];
    const aiOld = alphas[i];
    const ajOld = alphas[j];

    let L, H;
    if (ySigned[i] !== ySigned[j]) {
      L = Math.max(0, ajOld - aiOld);
      H = Math.min(Cvec[j], Cvec[i] + ajOld - aiOld);
    } else {
      L = Math.max(0, aiOld + ajOld - Cvec[i]);
      H = Math.min(Cvec[j], aiOld + ajOld);
    }
    if (L >= H - 1e-12) return 0;

    const eta = 2 * K[i][j] - K[i][i] - K[j][j];
    if (eta >= -1e-12) return 0;

    let ajNew = ajOld - (ySigned[j] * (Ei - Ej)) / eta;
    if (ajNew > H) ajNew = H;
    else if (ajNew < L) ajNew = L;

    if (Math.abs(ajNew - ajOld) < 1e-5) return 0;

    const aiNew = aiOld + ySigned[i] * ySigned[j] * (ajOld - ajNew);

    const b1 =
      b -
      Ei -
      ySigned[i] * (aiNew - aiOld) * K[i][i] -
      ySigned[j] * (ajNew - ajOld) * K[i][j];
    const b2 =
      b -
      Ej -
      ySigned[i] * (aiNew - aiOld) * K[i][j] -
      ySigned[j] * (ajNew - ajOld) * K[j][j];

    if (aiNew > 0 && aiNew < Cvec[i]) b = b1;
    else if (ajNew > 0 && ajNew < Cvec[j]) b = b2;
    else b = (b1 + b2) / 2;

    const dai = ySigned[i] * (aiNew - aiOld);
    const daj = ySigned[j] * (ajNew - ajOld);
    for (let k = 0; k < n; k += 1) {
      fCache[k] += dai * K[i][k] + daj * K[j][k];
    }

    alphas[i] = aiNew;
    alphas[j] = ajNew;
    return 1;
  }

  let examineAll = true;
  let pass = 0;
  while (pass < maxPasses) {
    let numChanged = 0;
    if (examineAll) {
      for (let i = 0; i < n; i += 1) numChanged += examineExample(i);
    } else {
      for (let i = 0; i < n; i += 1) {
        if (alphas[i] > 1e-7 && alphas[i] < Cvec[i] - 1e-7) {
          numChanged += examineExample(i);
        }
      }
    }
    if (examineAll) examineAll = false;
    else if (numChanged === 0) examineAll = true;
    if (!examineAll && numChanged === 0 && pass > 10) break;
    pass += 1;
  }

  // Recompute exact bias b from free support vectors (0 < alpha_i < C_i)
  let freeSum = 0;
  let freeCount = 0;
  for (let i = 0; i < n; i += 1) {
    if (alphas[i] > 1e-5 && alphas[i] < Cvec[i] - 1e-5) {
      freeSum += ySigned[i] - fCache[i];
      freeCount += 1;
    }
  }
  if (freeCount > 0) {
    b = freeSum / freeCount;
  }

  // Keep only non-zero support vectors for fast inference
  const svIndices = [];
  for (let i = 0; i < n; i += 1) {
    if (alphas[i] > 1e-7) svIndices.push(i);
  }
  const supportVectors = svIndices.map((i) => ({
    x: X[i],
    coef: alphas[i] * ySigned[i],
  }));

  function decisionFunction(XQuery) {
    return XQuery.map((row) => {
      let sum = b;
      for (const sv of supportVectors) {
        sum += sv.coef * kernelVal(row, sv.x);
      }
      return sum;
    });
  }

  const trainScores = new Array(n);
  for (let i = 0; i < n; i += 1) trainScores[i] = fCache[i] + b;
  const platt = fitPlattScaling(trainScores, y);

  return {
    type: "SVM",
    params: { C, kernel, gamma: kernel === "linear" ? "n/a" : Math.round(gamma * 10000) / 10000 },
    supportVectorCount: supportVectors.length,
    predictProba(XQuery) {
      return decisionFunction(XQuery).map((s) => sigmoid(platt.A * s + platt.B));
    },
    predict(XQuery) {
      return this.predictProba(XQuery).map((p) => (p >= 0.5 ? 1 : 0));
    },
  };
}
