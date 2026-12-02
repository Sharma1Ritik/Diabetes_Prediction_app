/**
 * End-to-end ML pipeline orchestrator matching diabetes_classification.ipynb:
 *   - CSV validation & deduplication
 *   - Hidden zero -> null replacement
 *   - Exploratory Data Analysis (EDA)
 *   - Stratified 80/20 train/test split (seed=42)
 *   - Leak-free MedianImputer + StandardScaler inside each fold/pipeline
 *   - 5-fold Stratified GridSearchCV scored on F1 for LR, KNN, Decision Tree, SVM
 *   - Held-out test evaluation, model comparison, report summary & single-patient prediction
 */

import { validateDataset } from "./csv.js";
import {
  deduplicateRows,
  replaceZerosWithNull,
  extractXY,
  stratifiedTrainTestSplit,
  stratifiedKFold,
  fitPreprocessor,
  transformPreprocessor,
} from "./preprocessing.js";
import { computeMetrics, computeEda, round4 } from "./metrics.js";
import {
  trainLogisticRegression,
  trainKNN,
  trainDecisionTree,
  trainSVM,
} from "./models.js";

function f1FromPreds(yTrue, yPred) {
  let tp = 0, fp = 0, fn = 0;
  for (let i = 0; i < yTrue.length; i += 1) {
    if (yTrue[i] === 1 && yPred[i] === 1) tp += 1;
    else if (yTrue[i] === 0 && yPred[i] === 1) fp += 1;
    else if (yTrue[i] === 1 && yPred[i] === 0) fn += 1;
  }
  const p = tp + fp > 0 ? tp / (tp + fp) : 0;
  const r = tp + fn > 0 ? tp / (tp + fn) : 0;
  return p + r > 0 ? (2 * p * r) / (p + r) : 0;
}

function accFromPreds(yTrue, yPred) {
  let ok = 0;
  for (let i = 0; i < yTrue.length; i += 1) if (yTrue[i] === yPred[i]) ok += 1;
  return ok / (yTrue.length || 1);
}

function buildModelSpecs(tune = true) {
  if (!tune) {
    return [
      {
        name: "Logistic Regression",
        trainer: trainLogisticRegression,
        grid: [{ C: 0.1 }],
      },
      {
        name: "KNN",
        trainer: trainKNN,
        grid: [{ n_neighbors: 9, weights: "distance", metric: "euclidean" }],
      },
      {
        name: "Decision Tree",
        trainer: trainDecisionTree,
        grid: [{ criterion: "gini", max_depth: 6, min_samples_leaf: 20 }],
      },
      {
        name: "SVM",
        trainer: trainSVM,
        grid: [{ C: 1, gamma: "scale", kernel: "rbf" }],
      },
    ];
  }

  return [
    {
      name: "Logistic Regression",
      trainer: trainLogisticRegression,
      grid: [0.01, 0.1, 1, 10, 100].map((C) => ({ C })),
    },
    {
      name: "KNN",
      trainer: trainKNN,
      grid: [3, 5, 7, 9, 11, 15].flatMap((n_neighbors) =>
        ["uniform", "distance"].flatMap((weights) =>
          ["euclidean", "manhattan"].map((metric) => ({ n_neighbors, weights, metric }))
        )
      ),
    },
    {
      name: "Decision Tree",
      trainer: trainDecisionTree,
      grid: [3, 4, 5, 6].flatMap((max_depth) =>
        [5, 10, 20].flatMap((min_samples_leaf) =>
          ["gini", "entropy"].map((criterion) => ({ criterion, max_depth, min_samples_leaf }))
        )
      ),
    },
    {
      name: "SVM",
      trainer: trainSVM,
      grid: [
        ...[0.1, 1, 10].flatMap((C) =>
          ["scale", 0.01, 0.1].map((gamma) => ({ C, gamma, kernel: "rbf" }))
        ),
        ...[0.1, 1, 10].map((C) => ({ C, gamma: "scale", kernel: "linear" })),
      ],
    },
  ];
}

function crossValidateConfig(XTrain, yTrain, folds, trainer, params, featureNames) {
  const f1Scores = [];
  const accScores = [];
  for (const fold of folds) {
    const XTr = fold.trainIdx.map((i) => XTrain[i]);
    const yTr = fold.trainIdx.map((i) => yTrain[i]);
    const XVa = fold.valIdx.map((i) => XTrain[i]);
    const yVa = fold.valIdx.map((i) => yTrain[i]);

    const prep = fitPreprocessor(XTr);
    const XTrScaled = transformPreprocessor(prep, XTr);
    const XVaScaled = transformPreprocessor(prep, XVa);

    const clf = trainer(XTrScaled, yTr, params, featureNames);
    const preds = clf.predict(XVaScaled);
    f1Scores.push(f1FromPreds(yVa, preds));
    accScores.push(accFromPreds(yVa, preds));
  }

  const meanF1 = f1Scores.reduce((a, b) => a + b, 0) / f1Scores.length;
  const meanAcc = accScores.reduce((a, b) => a + b, 0) / accScores.length;
  const stdAcc = Math.sqrt(
    accScores.reduce((acc, v) => acc + (v - meanAcc) ** 2, 0) / accScores.length
  );

  return { meanF1, meanAcc, stdAcc };
}

export function runFullPipeline({
  id = "default",
  name = "Pima Indians Diabetes (Default)",
  csvText,
  targetColumn,
  zeroAsMissingCols,
  testSize = 0.2,
  seed = 42,
  tune = true,
}) {
  const startedAt = Date.now();
  const validated = validateDataset(csvText, { targetColumn, zeroAsMissingCols });
  const { headers, featureNames } = validated;

  const { rows: dedupedRows, duplicateCount } = deduplicateRows(validated.rows, headers);
  const { cleaned: cleanRows, zeroCounts } = replaceZerosWithNull(
    dedupedRows,
    validated.zeroAsMissingCols
  );

  const eda = computeEda(
    validated.rows,
    cleanRows,
    headers,
    featureNames,
    validated.targetColumn,
    validated.zeroAsMissingCols,
    zeroCounts,
    duplicateCount
  );

  const { X, y } = extractXY(cleanRows, featureNames, validated.targetColumn);
  const { XTrain, yTrain, XTest, yTest } = stratifiedTrainTestSplit(X, y, testSize, seed);

  const folds = stratifiedKFold(yTrain, 5, seed);
  const fullPrep = fitPreprocessor(XTrain);
  const XTrainScaled = transformPreprocessor(fullPrep, XTrain);
  const XTestScaled = transformPreprocessor(fullPrep, XTest);

  const specs = buildModelSpecs(tune);
  const trainedPipelines = {};
  const modelResults = [];

  for (const spec of specs) {
    let bestParams = spec.grid[0];
    let bestCvF1 = -1;
    let bestCvAcc = 0;
    let bestCvAccStd = 0;

    for (const candidate of spec.grid) {
      const cv = crossValidateConfig(
        XTrain,
        yTrain,
        folds,
        spec.trainer,
        candidate,
        featureNames
      );
      if (cv.meanF1 > bestCvF1) {
        bestCvF1 = cv.meanF1;
        bestCvAcc = cv.meanAcc;
        bestCvAccStd = cv.stdAcc;
        bestParams = candidate;
      }
    }

    const estimator = spec.trainer(XTrainScaled, yTrain, bestParams, featureNames);
    const yPred = estimator.predict(XTestScaled);
    const yProb = estimator.predictProba(XTestScaled);
    const metrics = computeMetrics(yTest, yPred, yProb);

    trainedPipelines[spec.name] = {
      preprocessor: fullPrep,
      estimator,
    };

    const resultRow = {
      model: spec.name,
      bestParams: estimator.params,
      cvF1: round4(bestCvF1),
      cvAccuracyMean: round4(bestCvAcc),
      cvAccuracyStd: round4(bestCvAccStd),
      testAccuracy: metrics.accuracy,
      precision: metrics.precision,
      recall: metrics.recall,
      f1Score: metrics.f1,
      rocAuc: metrics.rocAuc,
      confusionMatrix: metrics.confusionMatrix,
      rocCurve: metrics.rocCurve,
      perClass: metrics.perClass,
    };

    if (estimator.coefficients) {
      resultRow.coefficients = featureNames.map((f, idx) => ({
        feature: f,
        coefficient: estimator.coefficients[idx],
      }));
      resultRow.intercept = estimator.intercept;
    }
    if (estimator.featureImportances) {
      resultRow.featureImportances = featureNames.map((f, idx) => ({
        feature: f,
        importance: estimator.featureImportances[idx],
      }));
      resultRow.treeSnapshot = estimator.treeSnapshot;
    }
    if (estimator.supportVectorCount !== undefined) {
      resultRow.supportVectorCount = estimator.supportVectorCount;
    }

    modelResults.push(resultRow);
  }

  // Sort by F1-Score descending (same as notebook)
  modelResults.sort((a, b) => b.f1Score - a.f1Score || b.rocAuc - a.rocAuc);
  const bestModel = modelResults[0];

  const dtResult = modelResults.find((m) => m.model === "Decision Tree");
  const topFeatures = dtResult?.featureImportances
    ? [...dtResult.featureImportances]
        .sort((a, b) => b.importance - a.importance)
        .slice(0, 3)
        .map((f) => f.feature)
    : featureNames.slice(0, 3);

  const lrResult = modelResults.find((m) => m.model === "Logistic Regression");

  const trainPosShare = yTrain.reduce((a, b) => a + b, 0) / (yTrain.length || 1);
  const testPosShare = yTest.reduce((a, b) => a + b, 0) / (yTest.length || 1);

  const summary = {
    datasetId: id,
    datasetName: name,
    targetColumn: validated.targetColumn,
    featureNames,
    headers,
    zeroAsMissingCols: validated.zeroAsMissingCols,
    testSize,
    seed,
    trainedInMs: Date.now() - startedAt,
    split: {
      trainCount: XTrain.length,
      testCount: XTest.length,
      trainPositivePct: Math.round(trainPosShare * 1000) / 10,
      testPositivePct: Math.round(testPosShare * 1000) / 10,
      cvFolds: folds.length,
    },
    eda,
    models: modelResults,
    bestModelName: bestModel.model,
    topFeatures,
    decisionTree: dtResult
      ? {
          featureImportances: dtResult.featureImportances,
          treeSnapshot: dtResult.treeSnapshot,
        }
      : null,
    logisticCoefficients: lrResult ? lrResult.coefficients : null,
    preprocessingMedians: Object.fromEntries(
      featureNames.map((f, i) => [f, Math.round(fullPrep.medians[i] * 1000) / 1000])
    ),
    reportText: [
      `SUMMARY FOR PROJECT REPORT (${name})`,
      `Records used (after de-duplication) : ${cleanRows.length}`,
      `Train / Test split                  : ${XTrain.length} / ${XTest.length} (stratified)`,
      `Best model (by test F1-score)       : ${bestModel.model}`,
      `   Accuracy=${bestModel.testAccuracy.toFixed(3)}  Precision=${bestModel.precision.toFixed(3)}  Recall=${bestModel.recall.toFixed(3)}  F1=${bestModel.f1Score.toFixed(3)}  AUC=${bestModel.rocAuc.toFixed(3)}`,
      `Most influential features (tree)    : ${topFeatures.join(", ")}`,
    ].join("\n"),
    previewRows: validated.rows.slice(0, 50),
  };

  return {
    summary,
    artifacts: {
      featureNames,
      targetColumn: validated.targetColumn,
      zeroAsMissingCols: validated.zeroAsMissingCols,
      bestModelName: bestModel.model,
      pipelines: trainedPipelines,
    },
  };
}

export function predictSingle(artifacts, patientInput, requestedModelName) {
  const { featureNames, zeroAsMissingCols, bestModelName, pipelines } = artifacts;
  const chosenModel = requestedModelName && pipelines[requestedModelName]
    ? requestedModelName
    : bestModelName;

  const vector = featureNames.map((feat) => {
    const raw = patientInput[feat];
    if (raw === null || raw === undefined || raw === "") {
      return null;
    }
    const num = Number(raw);
    if (!Number.isFinite(num)) {
      throw new Error(`Invalid numeric value for "${feat}": ${raw}`);
    }
    if (num === 0 && zeroAsMissingCols.includes(feat)) {
      return null;
    }
    return num;
  });

  const consensus = {};
  for (const [modelName, pipe] of Object.entries(pipelines)) {
    const scaled = transformPreprocessor(pipe.preprocessor, [vector]);
    const prob = pipe.estimator.predictProba(scaled)[0];
    const label = prob >= 0.5 ? 1 : 0;
    consensus[modelName] = {
      label,
      predictionText: label === 1 ? "DIABETIC" : "NOT DIABETIC",
      probability: round4(prob),
    };
  }

  const primary = consensus[chosenModel];
  const imputedValues = {};
  const primaryMedians = pipelines[chosenModel].preprocessor.medians;
  featureNames.forEach((f, i) => {
    imputedValues[f] =
      vector[i] === null
        ? { value: Math.round(primaryMedians[i] * 1000) / 1000, imputed: true }
        : { value: vector[i], imputed: false };
  });

  return {
    modelUsed: chosenModel,
    label: primary.label,
    predictionText: primary.predictionText,
    probability: primary.probability,
    imputedValues,
    consensus,
  };
}
