const state = {
  summary: null,
  datasets: [],
  activeRowsPage: { headers: [], rows: [], total: 0, offset: 0, limit: 20 },
  edaSelectedFeature: null,
  insertTab: "csv", // 'csv' | 'rows'
  pendingRows: [],
  rowOffset: 0,
  rowSearch: "",
  lastPrediction: null,
};

const MODEL_COLORS = {
  "Logistic Regression": "#00798c",
  KNN: "#edae49",
  "Decision Tree": "#4c9f70",
  SVM: "#d1495b",
};

const FEATURE_HINTS = {
  Pregnancies: "Times pregnant (0–17)",
  Glucose: "Plasma glucose mg/dL (0 = unknown)",
  BloodPressure: "Diastolic mm Hg (0 = unknown)",
  SkinThickness: "Triceps fold mm (0 = unknown)",
  Insulin: "2h serum insulin mu U/ml (0 = unknown)",
  BMI: "Body Mass Index kg/m² (0 = unknown)",
  DiabetesPedigreeFunction: "Family history pedigree score",
  Age: "Age in years (>= 21 in Pima)",
};

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showToast(msg, type = "success") {
  const el = document.getElementById("global-toast");
  el.textContent = msg;
  el.className = `toast ${type}`;
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add("hidden"), 4000);
}

async function api(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data;
}

function getRoute() {
  const hash = window.location.hash.replace(/^#/, "") || "/overview";
  const page = hash.replace(/^\//, "");
  return ["overview", "insert-dataset", "eda", "models", "predict"].includes(page)
    ? page
    : "overview";
}

function updateTopbar() {
  const pill = document.getElementById("active-dataset-pill");
  if (state.summary) {
    pill.textContent = `${state.summary.datasetName} (${state.summary.eda.totalCleanRows} rows)`;
    pill.title = pill.textContent;
  }
  const page = getRoute();
  document.querySelectorAll(".nav-link").forEach((a) => {
    a.classList.toggle("active", a.dataset.page === page);
  });
}

async function loadInitialData() {
  const [summary, dsRes] = await Promise.all([
    api("/api/summary"),
    api(`/api/datasets?offset=${state.rowOffset}&limit=20&search=${encodeURIComponent(state.rowSearch)}`),
  ]);
  state.summary = summary;
  state.datasets = dsRes.datasets;
  state.activeRowsPage = dsRes.activeRows;
  if (!state.edaSelectedFeature || !summary.featureNames.includes(state.edaSelectedFeature)) {
    state.edaSelectedFeature = summary.featureNames[0];
  }
  updateTopbar();
}

async function refreshRowsOnly() {
  const dsRes = await api(
    `/api/datasets?offset=${state.rowOffset}&limit=20&search=${encodeURIComponent(state.rowSearch)}`
  );
  state.datasets = dsRes.datasets;
  state.activeRowsPage = dsRes.activeRows;
}

// ============================================================================
// SVG Chart Helpers
// ============================================================================
function renderClassBalanceSvg(eda) {
  const neg = eda.classBalance.negative;
  const pos = eda.classBalance.positive;
  const maxVal = Math.max(neg, pos, 1);
  const hNeg = Math.round((neg / maxVal) * 120);
  const hPos = Math.round((pos / maxVal) * 120);
  return `
    <svg viewBox="0 0 360 190" class="svg-chart" role="img" aria-label="Class distribution chart">
      <line x1="40" y1="150" x2="330" y2="150" stroke="#cbd5e1" stroke-width="1"/>
      <rect x="80" y="${150 - hNeg}" width="75" height="${hNeg}" rx="6" fill="#4c9f70"/>
      <text x="117" y="${144 - hNeg}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">${neg} (${eda.classBalance.negativePct}%)</text>
      <text x="117" y="170" text-anchor="middle" font-size="12" fill="#475569">Non-diabetic (0)</text>

      <rect x="205" y="${150 - hPos}" width="75" height="${hPos}" rx="6" fill="#d1495b"/>
      <text x="242" y="${144 - hPos}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">${pos} (${eda.classBalance.positivePct}%)</text>
      <text x="242" y="170" text-anchor="middle" font-size="12" fill="#475569">Diabetic (1)</text>
    </svg>`;
}

function renderMissingSvg(eda) {
  const entries = Object.entries(eda.missingValues)
    .filter(([, v]) => v.count > 0)
    .sort((a, b) => b[1].count - a[1].count);

  if (entries.length === 0) {
    return `<p class="kpi-sub">No explicit missing values or hidden zeros detected in this dataset.</p>`;
  }

  const maxCount = Math.max(...entries.map(([, v]) => v.count), 1);
  const height = entries.length * 34 + 24;
  const bars = entries
    .map(([col, info], i) => {
      const y = 16 + i * 34;
      const w = Math.max(4, Math.round((info.count / maxCount) * 200));
      return `
        <text x="115" y="${y + 15}" text-anchor="end" font-size="12" fill="#334155">${esc(col)}</text>
        <rect x="125" y="${y}" width="${w}" height="20" rx="4" fill="#edae49"/>
        <text x="${132 + w}" y="${y + 15}" font-size="11" font-weight="700" fill="#0f172a">${info.count} (${info.percent}%)</text>
      `;
    })
    .join("");

  return `<svg viewBox="0 0 430 ${height}" class="svg-chart">${bars}</svg>`;
}

function renderHistogramSvg(bins, featureName) {
  if (!bins || bins.length === 0) return "<p>No histogram data.</p>";
  const maxC = Math.max(...bins.map((b) => b.count), 1);
  const w = 420;
  const h = 190;
  const padL = 36;
  const padB = 30;
  const plotW = w - padL - 14;
  const plotH = h - padB - 16;
  const barW = plotW / bins.length;

  const rects = bins
    .map((b, i) => {
      const bh = Math.round((b.count / maxC) * plotH);
      const x = padL + i * barW;
      const y = 16 + (plotH - bh);
      return `<rect x="${x.toFixed(1)}" y="${y}" width="${Math.max(1, barW - 2).toFixed(1)}" height="${bh}" rx="2" fill="#00798c"><title>${b.start}–${b.end}: ${b.count}</title></rect>`;
    })
    .join("");

  return `
    <svg viewBox="0 0 ${w} ${h}" class="svg-chart" role="img" aria-label="${esc(featureName)} histogram">
      <line x1="${padL}" y1="${16 + plotH}" x2="${w - 14}" y2="${16 + plotH}" stroke="#cbd5e1"/>
      ${rects}
      <text x="${padL}" y="${h - 8}" font-size="11" fill="#64748b">${bins[0].start}</text>
      <text x="${w - 14}" y="${h - 8}" text-anchor="end" font-size="11" fill="#64748b">${bins[bins.length - 1].end}</text>
    </svg>`;
}

function renderBoxplotSvg(box, featureName) {
  const neg = box.negative;
  const pos = box.positive;
  const minVal = Math.min(neg.min, pos.min);
  const maxVal = Math.max(neg.max, pos.max);
  const span = maxVal - minVal || 1;
  const mapX = (v) => 110 + ((v - minVal) / span) * 270;

  function drawRow(stats, y, color, label) {
    if (!stats.count) return "";
    const xMin = mapX(stats.min);
    const xQ1 = mapX(stats.q25);
    const xMed = mapX(stats.median);
    const xQ3 = mapX(stats.q75);
    const xMax = mapX(stats.max);
    return `
      <text x="100" y="${y + 4}" text-anchor="end" font-size="12" font-weight="600" fill="#334155">${label}</text>
      <line x1="${xMin}" y1="${y}" x2="${xMax}" y2="${y}" stroke="#64748b" stroke-width="2"/>
      <line x1="${xMin}" y1="${y - 7}" x2="${xMin}" y2="${y + 7}" stroke="#64748b" stroke-width="2"/>
      <line x1="${xMax}" y1="${y - 7}" x2="${xMax}" y2="${y + 7}" stroke="#64748b" stroke-width="2"/>
      <rect x="${xQ1}" y="${y - 14}" width="${Math.max(2, xQ3 - xQ1)}" height="28" rx="4" fill="${color}" fill-opacity="0.75" stroke="${color}" stroke-width="2"/>
      <line x1="${xMed}" y1="${y - 14}" x2="${xMed}" y2="${y + 14}" stroke="#0f172a" stroke-width="2.5"/>
    `;
  }

  return `
    <svg viewBox="0 0 420 155" class="svg-chart" role="img" aria-label="${esc(featureName)} boxplot by outcome">
      ${drawRow(neg, 45, "#4c9f70", "Outcome = 0")}
      ${drawRow(pos, 100, "#d1495b", "Outcome = 1")}
      <text x="110" y="142" font-size="11" fill="#64748b">Min: ${minVal}</text>
      <text x="380" y="142" text-anchor="end" font-size="11" fill="#64748b">Max: ${maxVal}</text>
    </svg>`;
}

function renderCorrelationMatrix(summary) {
  const cols = summary.headers;
  const matrix = summary.eda.corrMatrix;
  const headerCells = cols.map((c) => `<th>${esc(c.slice(0, 9))}</th>`).join("");
  const rowsHtml = cols
    .map((rowCol) => {
      const tds = cols
        .map((colCol) => {
          const v = matrix[rowCol][colCol];
          const alpha = Math.min(0.85, Math.abs(v) * 0.85);
          const bg =
            v >= 0
              ? `rgba(209, 73, 91, ${alpha.toFixed(2)})`
              : `rgba(0, 121, 140, ${alpha.toFixed(2)})`;
          const textColor = Math.abs(v) > 0.45 ? "#fff" : "#0f172a";
          return `<td style="background:${bg};color:${textColor};text-align:center;font-weight:600">${v.toFixed(2)}</td>`;
        })
        .join("");
      return `<tr><th>${esc(rowCol)}</th>${tds}</tr>`;
    })
    .join("");

  return `
    <div class="table-wrap">
      <table>
        <thead><tr><th>Feature</th>${headerCells}</tr></thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    </div>`;
}

function renderRocCurvesSvg(models) {
  const w = 440;
  const h = 320;
  const padL = 46;
  const padB = 38;
  const padT = 18;
  const padR = 18;
  const pw = w - padL - padR;
  const ph = h - padT - padB;
  const px = (fpr) => padL + fpr * pw;
  const py = (tpr) => padT + (1 - tpr) * ph;

  const paths = models
    .map((m) => {
      const d = m.rocCurve
        .map((pt, i) => `${i === 0 ? "M" : "L"}${px(pt.fpr).toFixed(1)},${py(pt.tpr).toFixed(1)}`)
        .join(" ");
      const color = MODEL_COLORS[m.model] || "#00798c";
      return `<path d="${d}" fill="none" stroke="${color}" stroke-width="2.5"/>`;
    })
    .join("");

  const legend = models
    .map((m, idx) => {
      const y = padT + ph - 14 - (models.length - 1 - idx) * 18;
      const color = MODEL_COLORS[m.model] || "#00798c";
      return `
        <line x1="${padL + 145}" y1="${y}" x2="${padL + 165}" y2="${y}" stroke="${color}" stroke-width="3"/>
        <text x="${padL + 172}" y="${y + 4}" font-size="11" font-weight="600" fill="#0f172a">${esc(m.model)} (AUC = ${m.rocAuc.toFixed(3)})</text>
      `;
    })
    .join("");

  return `
    <svg viewBox="0 0 ${w} ${h}" class="svg-chart" role="img" aria-label="ROC curves">
      <rect x="${padL}" y="${padT}" width="${pw}" height="${ph}" fill="#f9fbfc" stroke="#cbd5e1"/>
      <line x1="${px(0)}" y1="${py(0)}" x2="${px(1)}" y2="${py(1)}" stroke="#94a3b8" stroke-dasharray="5,4"/>
      ${paths}
      <rect x="${padL + 135}" y="${padT + ph - models.length * 18 - 14}" width="${pw - 145}" height="${models.length * 18 + 10}" rx="6" fill="rgba(255,255,255,0.9)" stroke="#dce4eb"/>
      ${legend}
      <text x="${padL + pw / 2}" y="${h - 8}" text-anchor="middle" font-size="12" fill="#475569">False Positive Rate</text>
      <text x="14" y="${padT + ph / 2}" text-anchor="middle" font-size="12" fill="#475569" transform="rotate(-90 14 ${padT + ph / 2})">True Positive Rate (Recall)</text>
    </svg>`;
}

function renderHorizontalBarSvg(items, valueKey, colorPositive = "#00798c", colorNegative = "#4c9f70") {
  if (!items || items.length === 0) return "";
  const sorted = [...items].sort((a, b) => b[valueKey] - a[valueKey]);
  const maxAbs = Math.max(...sorted.map((x) => Math.abs(x[valueKey])), 0.001);
  const hasNeg = sorted.some((x) => x[valueKey] < 0);
  const height = sorted.length * 30 + 20;
  const zeroX = hasNeg ? 235 : 155;
  const scale = hasNeg ? 140 : 210;

  const rows = sorted
    .map((item, idx) => {
      const val = item[valueKey];
      const y = 12 + idx * 30;
      const barW = Math.max(2, Math.round((Math.abs(val) / maxAbs) * scale));
      const x = val >= 0 ? zeroX : zeroX - barW;
      const fill = hasNeg ? (val >= 0 ? "#d1495b" : colorNegative) : colorPositive;
      const labelX = val >= 0 ? x + barW + 6 : x - 6;
      const anchor = val >= 0 ? "start" : "end";
      return `
        <text x="${hasNeg ? 125 : 145}" y="${y + 15}" text-anchor="end" font-size="12" fill="#334155">${esc(item.feature)}</text>
        <rect x="${x}" y="${y + 2}" width="${barW}" height="18" rx="4" fill="${fill}"/>
        <text x="${labelX}" y="${y + 15}" text-anchor="${anchor}" font-size="11" font-weight="700" fill="#0f172a">${val.toFixed(3)}</text>
      `;
    })
    .join("");

  return `
    <svg viewBox="0 0 430 ${height}" class="svg-chart">
      <line x1="${zeroX}" y1="6" x2="${zeroX}" y2="${height - 8}" stroke="#cbd5e1"/>
      ${rows}
    </svg>`;
}

function renderDecisionTreeHtml(node) {
  if (!node) return "<p>No tree snapshot available.</p>";
  const badgeClass = node.predictedClass === 1 ? "badge-red" : "badge-green";
  const predText = node.predictedClass === 1 ? "Diabetic (1)" : "Non-diab (0)";
  const title = node.leaf
    ? `Leaf • ${predText}`
    : `${esc(node.featureName)} ≤ ${node.threshold} (scaled)`;

  return `
    <div style="margin-left:${node.depth > 0 ? 18 : 0}px;border-left:${node.depth > 0 ? "2px solid #cbd5e1" : "none"};padding-left:${node.depth > 0 ? 12 : 0}px;margin-top:8px;">
      <div style="display:inline-flex;flex-wrap:wrap;align-items:center;gap:8px;padding:7px 11px;border:1px solid #dce4eb;border-radius:8px;background:${node.leaf ? "#f8fafc" : "#ffffff"};">
        <strong>${title}</strong>
        <span class="badge ${badgeClass}">P(1)=${(node.prob1 * 100).toFixed(1)}%</span>
        <span style="font-size:12px;color:#516173;">n=${node.samples} [${node.counts[0]}, ${node.counts[1]}] • imp=${node.impurity}</span>
      </div>
      ${
        !node.leaf && node.left && node.right
          ? `<div style="margin-top:4px;"><small style="color:#00798c;font-weight:700;">True (≤ ${node.threshold}) →</small>${renderDecisionTreeHtml(node.left)}</div>
             <div style="margin-top:4px;"><small style="color:#d1495b;font-weight:700;">False (> ${node.threshold}) →</small>${renderDecisionTreeHtml(node.right)}</div>`
          : ""
      }
    </div>`;
}

// ============================================================================
// Page Renderers
// ============================================================================
function renderOverviewPage() {
  const s = state.summary;
  const best = s.models[0];

  const rowsHtml = s.models
    .map(
      (m, idx) => `
      <tr class="${idx === 0 ? "highlight-row" : ""}">
        <td>
          <strong>${esc(m.model)}</strong>
          ${idx === 0 ? '<span class="badge badge-teal">Best F1</span>' : ""}
        </td>
        <td>${(m.cvAccuracyMean * 100).toFixed(1)}% ± ${(m.cvAccuracyStd * 100).toFixed(1)}%</td>
        <td>${(m.testAccuracy * 100).toFixed(1)}%</td>
        <td>${(m.precision * 100).toFixed(1)}%</td>
        <td><strong>${(m.recall * 100).toFixed(1)}%</strong></td>
        <td><strong>${m.f1Score.toFixed(3)}</strong></td>
        <td>${m.rocAuc.toFixed(3)}</td>
        <td><code>${esc(JSON.stringify(m.bestParams))}</code></td>
      </tr>`
    )
    .join("");

  return `
    <div class="page-header">
      <div>
        <h1>Diabetes Classification ML Workbench</h1>
        <p>Interactive web platform for <strong>diabetes_classification.ipynb</strong> — preprocesses data without leakage, tunes 4 classifiers, and supports live dataset insertion.</p>
      </div>
      <div class="btn-row">
        <a href="#/insert-dataset" class="btn btn-primary">+ Insert New Dataset</a>
        <a href="#/predict" class="btn btn-secondary">Predict Single Patient</a>
      </div>
    </div>

    <div class="grid grid-4 mb-16">
      <div class="card kpi-card">
        <span class="kpi-label">Active Dataset</span>
        <span class="kpi-value">${s.eda.totalCleanRows} rows</span>
        <span class="kpi-sub">${esc(s.datasetName)} • ${s.featureNames.length} features</span>
      </div>
      <div class="card kpi-card">
        <span class="kpi-label">Best Classifier (F1)</span>
        <span class="kpi-value">${esc(best.model)}</span>
        <span class="kpi-sub">F1 = ${best.f1Score.toFixed(3)} • AUC = ${best.rocAuc.toFixed(3)}</span>
      </div>
      <div class="card kpi-card">
        <span class="kpi-label">Held-Out Recall / Acc</span>
        <span class="kpi-value">${(best.recall * 100).toFixed(1)}% / ${(best.testAccuracy * 100).toFixed(1)}%</span>
        <span class="kpi-sub">Split: ${s.split.trainCount} train / ${s.split.testCount} test</span>
      </div>
      <div class="card kpi-card">
        <span class="kpi-label">Top Predictors (Tree)</span>
        <span class="kpi-value" style="font-size:18px;">${esc(s.topFeatures.join(", "))}</span>
        <span class="kpi-sub">Trained in ${s.trainedInMs} ms (${s.split.cvFolds}-fold CV)</span>
      </div>
    </div>

    <div class="card mb-16">
      <div class="page-header" style="margin-bottom:12px;">
        <div>
          <h2 style="margin-bottom:2px;">Model Comparison Table (Sorted by Test F1-Score)</h2>
          <p>Pipeline per classifier: <code>Zero-as-NaN → MedianImputer → StandardScaler → Balanced Classifier</code></p>
        </div>
        <a href="/api/datasets/active/export" class="btn btn-secondary btn-sm">Download Active CSV</a>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>5-Fold CV Acc</th>
              <th>Test Acc</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>F1-Score</th>
              <th>ROC-AUC</th>
              <th>Tuned Hyperparameters</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
    </div>

    <div class="grid grid-2">
      <div class="card">
        <h3>Notebook Report Summary</h3>
        <div class="report-box">${esc(s.reportText)}</div>
      </div>
      <div class="card">
        <h3>Methodology &amp; Ethical Notes</h3>
        <ul style="padding-left:18px;margin:0;color:var(--text-muted);font-size:14px;">
          <li><strong>Hidden Missing Values:</strong> Physiologically impossible zeros in <code>${esc(s.zeroAsMissingCols.join(", ") || "none")}</code> are converted to <code>null</code> and median-imputed strictly inside the training fold.</li>
          <li><strong>Imbalance Handling:</strong> Class distribution is ${s.eda.classBalance.negativePct}% negative vs ${s.eda.classBalance.positivePct}% positive; balanced class weighting improves recall on diabetic cases.</li>
          <li><strong>Retraining on New Data:</strong> Use <a href="#/insert-dataset">Insert New Dataset</a> to upload a custom CSV or append patient records and re-evaluate all 4 classifiers immediately.</li>
          <li><strong>Academic Disclaimer:</strong> Educational ML project — predictions must not be used for real medical diagnosis.</li>
        </ul>
      </div>
    </div>`;
}

function renderInsertDatasetPage() {
  const s = state.summary;
  const datasetRows = state.datasets
    .map(
      (ds) => `
      <tr class="${ds.isActive ? "highlight-row" : ""}">
        <td>
          <strong>${esc(ds.name)}</strong>
          ${ds.isDefault ? '<span class="badge badge-amber">Built-in</span>' : ""}
          ${ds.isActive ? '<span class="badge badge-green">Active</span>' : ""}
        </td>
        <td>${ds.rowCount}</td>
        <td><code>${esc(ds.targetColumn)}</code></td>
        <td>${ds.zeroAsMissingCols?.length ? esc(ds.zeroAsMissingCols.join(", ")) : "None"}</td>
        <td>
          <div class="btn-row">
            ${
              ds.isActive
                ? `<span class="kpi-sub">Currently trained</span>`
                : `<button class="btn btn-secondary btn-sm" data-activate-id="${esc(ds.id)}">Activate &amp; Train</button>`
            }
            ${
              !ds.isDefault
                ? `<button class="btn btn-danger btn-sm" data-delete-id="${esc(ds.id)}">Delete</button>`
                : ""
            }
          </div>
        </td>
      </tr>`
    )
    .join("");

  const featureInputs = s.featureNames
    .map(
      (f) => `
      <div class="field">
        <label for="row-input-${esc(f)}">${esc(f)}</label>
        <input type="number" step="any" id="row-input-${esc(f)}" data-row-field="${esc(f)}" placeholder="e.g. ${s.eda.summaryStats[f]?.median ?? 0}" required />
        <small>${esc(FEATURE_HINTS[f] || `Median: ${s.eda.summaryStats[f]?.median ?? 0}`)}</small>
      </div>`
    )
    .join("");

  const stagedHtml =
    state.pendingRows.length === 0
      ? `<p class="kpi-sub">No queued rows yet. Fill the form above and click "Queue Row" or submit directly.</p>`
      : `<div class="table-wrap mt-16">
          <table>
            <thead><tr>${s.headers.map((h) => `<th>${esc(h)}</th>`).join("")}<th></th></tr></thead>
            <tbody>
              ${state.pendingRows
                .map(
                  (r, i) => `
                  <tr>
                    ${s.headers.map((h) => `<td>${esc(r[h])}</td>`).join("")}
                    <td><button type="button" class="btn btn-danger btn-sm" data-remove-queued="${i}">Remove</button></td>
                  </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>`;

  return `
    <div class="page-header">
      <div>
        <h1>Insert New Dataset</h1>
        <p>Upload a new CSV dataset, paste raw CSV rows, or append labeled records to retrain Logistic Regression, KNN, Decision Tree, and SVM.</p>
      </div>
      <div class="btn-row">
        <button id="btn-reset-default" class="btn btn-secondary" ${s.datasetId === "default" ? "disabled" : ""}>Reset to Default diabetes.csv</button>
      </div>
    </div>

    <div id="insert-feedback"></div>

    <div class="card mb-16">
      <div class="tabs" role="tablist">
        <button class="tab-btn ${state.insertTab === "csv" ? "active" : ""}" data-insert-tab="csv">Upload / Paste CSV Dataset</button>
        <button class="tab-btn ${state.insertTab === "rows" ? "active" : ""}" data-insert-tab="rows">Insert Individual Patient Rows</button>
      </div>

      ${
        state.insertTab === "csv"
          ? `
        <div class="grid grid-2">
          <div>
            <div class="field mb-16">
              <label for="ds-name">Dataset Name</label>
              <input type="text" id="ds-name" placeholder="e.g. Clinic Cohort 2026" />
            </div>

            <div id="csv-dropzone" class="dropzone mb-16" tabindex="0">
              <strong>Drop a .csv file here or click to browse</strong>
              <p class="kpi-sub" style="margin:6px 0 0;">Requires numeric feature columns, a binary (0/1) target column, and at least 10 rows.</p>
              <input type="file" id="csv-file-input" accept=".csv,text/csv" class="hidden" />
            </div>

            <div class="field">
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <label for="csv-textarea">Or Paste Raw CSV Data</label>
                <button type="button" id="btn-load-sample-csv" class="btn btn-secondary btn-sm">Load Sample Custom Dataset</button>
              </div>
              <textarea id="csv-textarea" class="csv-input" placeholder="Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age,Outcome&#10;2,145,78,30,120,32.4,0.52,41,1&#10;..."></textarea>
            </div>
          </div>

          <div>
            <h3 style="margin-bottom:8px;">Schema &amp; Training Configuration</h3>
            <div id="csv-preview-status" class="alert alert-info">
              Paste CSV text or select a <code>.csv</code> file on the left to detect columns and preview rows.
            </div>

            <div class="form-grid mb-16">
              <div class="field">
                <label for="ds-target-col">Target Column (Binary 0/1)</label>
                <select id="ds-target-col"></select>
              </div>
              <div class="field">
                <label for="ds-test-size">Test Split Ratio</label>
                <select id="ds-test-size">
                  <option value="0.2" selected>20% Test / 80% Train (Notebook Default)</option>
                  <option value="0.25">25% Test / 75% Train</option>
                  <option value="0.3">30% Test / 70% Train</option>
                </select>
              </div>
            </div>

            <div class="field mb-16">
              <label>Zero-as-Missing Columns (replace 0 with median)</label>
              <div id="zero-missing-box" class="checkbox-pills"></div>
            </div>

            <div id="csv-preview-table-wrap" class="table-wrap mb-16"></div>

            <div class="btn-row">
              <button type="button" id="btn-upload-dataset" class="btn btn-primary">Insert Dataset &amp; Train All 4 Models</button>
            </div>
          </div>
        </div>`
          : `
        <div>
          <div class="alert alert-info">
            Adding rows while <strong>${esc(s.datasetName)}</strong> is active ${
              s.datasetId === "default"
                ? "automatically creates a new custom copy so the original 768-row <code>diabetes.csv</code> stays intact."
                : "appends directly to this custom dataset and retrains all 4 classifiers."
            }
          </div>

          <form id="append-row-form">
            <div class="form-grid mb-16">
              ${featureInputs}
              <div class="field">
                <label for="row-input-target">${esc(s.targetColumn)} (Target)</label>
                <select id="row-input-target" data-row-field="${esc(s.targetColumn)}">
                  <option value="0">0 — Non-diabetic</option>
                  <option value="1">1 — Diabetic</option>
                </select>
                <small>Ground-truth label for training</small>
              </div>
            </div>

            <div class="btn-row">
              <button type="button" id="btn-queue-row" class="btn btn-secondary">+ Queue Row</button>
              <button type="submit" id="btn-submit-rows" class="btn btn-primary">Insert Row(s) &amp; Retrain Models</button>
            </div>
          </form>

          <div class="mt-16">
            <h3>Queued Rows (${state.pendingRows.length})</h3>
            ${stagedHtml}
          </div>
        </div>`
      }
    </div>

    <div class="card">
      <h2>Saved Datasets</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Dataset Name</th>
              <th>Rows</th>
              <th>Target</th>
              <th>Zero-as-Missing</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>${datasetRows}</tbody>
        </table>
      </div>
    </div>`;
}

function renderEdaPage() {
  const s = state.summary;
  const eda = s.eda;
  const feat = state.edaSelectedFeature || s.featureNames[0];
  const statsRows = s.headers
    .map((h) => {
      const st = eda.summaryStats[h];
      return `
        <tr>
          <td><strong>${esc(h)}</strong></td>
          <td>${st.count}</td>
          <td>${st.mean}</td>
          <td>${st.std}</td>
          <td>${st.min}</td>
          <td>${st.q25}</td>
          <td>${st.median}</td>
          <td>${st.q75}</td>
          <td>${st.max}</td>
        </tr>`;
    })
    .join("");

  const featOptions = s.featureNames
    .map((f) => `<option value="${esc(f)}" ${f === feat ? "selected" : ""}>${esc(f)}</option>`)
    .join("");

  const rowsPage = state.activeRowsPage;
  const dataRowsHtml = rowsPage.rows
    .map(
      (r) => `
      <tr>
        <td>${r._rowNumber}</td>
        ${rowsPage.headers
          .map((h) =>
            h === s.targetColumn
              ? `<td><span class="badge ${r[h] === 1 ? "badge-red" : "badge-green"}">${r[h]}</span></td>`
              : `<td>${r[h] === null ? "<em>null</em>" : r[h]}</td>`
          )
          .join("")}
      </tr>`
    )
    .join("");

  return `
    <div class="page-header">
      <div>
        <h1>Exploratory Data Analysis &amp; Dataset Explorer</h1>
        <p>Inspecting <strong>${esc(s.datasetName)}</strong> — ${eda.totalCleanRows} records (${eda.duplicateCount} duplicates removed).</p>
      </div>
      <a href="/api/datasets/active/export" class="btn btn-secondary">Export Active CSV</a>
    </div>

    <div class="grid grid-2 mb-16">
      <div class="card">
        <h3>Class Distribution (${esc(s.targetColumn)})</h3>
        ${renderClassBalanceSvg(eda)}
        <p class="kpi-sub">Moderately imbalanced (${eda.classBalance.negativePct}% vs ${eda.classBalance.positivePct}%): recall, F1, and ROC-AUC are tracked alongside accuracy.</p>
      </div>
      <div class="card">
        <h3>Hidden Missing Values (Zeros → NaN)</h3>
        ${renderMissingSvg(eda)}
      </div>
    </div>

    <div class="card mb-16">
      <div class="page-header" style="margin-bottom:12px;">
        <div>
          <h3 style="margin:0;">Feature Distribution &amp; Box Plot by Outcome</h3>
        </div>
        <div style="min-width:240px;">
          <select id="eda-feature-select">${featOptions}</select>
        </div>
      </div>
      <div class="grid grid-2">
        <div>
          <strong>Histogram: ${esc(feat)}</strong>
          ${renderHistogramSvg(eda.histograms[feat], feat)}
        </div>
        <div>
          <strong>Box Plot by Outcome: ${esc(feat)}</strong>
          ${renderBoxplotSvg(eda.boxplots[feat], feat)}
        </div>
      </div>
    </div>

    <div class="card mb-16">
      <h3>Correlation Matrix (Pearson r)</h3>
      ${renderCorrelationMatrix(s)}
    </div>

    <div class="card mb-16">
      <h3>Summary Statistics (Raw Input)</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>Column</th><th>Count</th><th>Mean</th><th>Std</th><th>Min</th><th>25%</th><th>50%</th><th>75%</th><th>Max</th></tr>
          </thead>
          <tbody>${statsRows}</tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="page-header" style="margin-bottom:12px;">
        <div>
          <h3 style="margin:0;">Dataset Records (${rowsPage.total} matching)</h3>
        </div>
        <div class="btn-row">
          <input type="text" id="explorer-search" placeholder="Search value..." value="${esc(state.rowSearch)}" style="width:200px;" />
          <button id="btn-prev-rows" class="btn btn-secondary btn-sm" ${state.rowOffset <= 0 ? "disabled" : ""}>Prev</button>
          <span class="kpi-sub">${rowsPage.offset + 1}–${Math.min(rowsPage.offset + rowsPage.limit, rowsPage.total)} of ${rowsPage.total}</span>
          <button id="btn-next-rows" class="btn btn-secondary btn-sm" ${rowsPage.offset + rowsPage.limit >= rowsPage.total ? "disabled" : ""}>Next</button>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>#</th>${rowsPage.headers.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead>
          <tbody>${dataRowsHtml}</tbody>
        </table>
      </div>
    </div>`;
}

function renderModelsPage() {
  const s = state.summary;
  const cmCards = s.models
    .map((m) => {
      const { tn, fp, fn, tp } = m.confusionMatrix;
      return `
        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <strong>${esc(m.model)}</strong>
            <span class="badge badge-teal">F1 ${m.f1Score.toFixed(3)}</span>
          </div>
          <div class="cm-grid">
            <div class="cm-cell cm-tn"><strong>${tn}</strong><span>TN (True 0)</span></div>
            <div class="cm-cell cm-fp"><strong>${fp}</strong><span>FP (False 1)</span></div>
            <div class="cm-cell cm-fn"><strong>${fn}</strong><span>FN (Missed 1)</span></div>
            <div class="cm-cell cm-tp"><strong>${tp}</strong><span>TP (True 1)</span></div>
          </div>
        </div>`;
    })
    .join("");

  return `
    <div class="page-header">
      <div>
        <h1>Model Training &amp; Evaluation</h1>
        <p>5-fold stratified CV GridSearch results on <strong>${esc(s.datasetName)}</strong> (${s.split.trainCount} train / ${s.split.testCount} test).</p>
      </div>
    </div>

    <div class="grid grid-4 mb-16">
      ${cmCards}
    </div>

    <div class="grid grid-2 mb-16">
      <div class="card">
        <h3>ROC Curves (Held-Out Test Set)</h3>
        ${renderRocCurvesSvg(s.models)}
      </div>
      <div class="card">
        <h3>Feature Importance &amp; Scaled Coefficients</h3>
        <div class="mb-16">
          <strong>Decision Tree — Feature Importance</strong>
          ${renderHorizontalBarSvg(s.decisionTree?.featureImportances || [], "importance", "#00798c")}
        </div>
        <div>
          <strong>Logistic Regression — Scaled Coefficients</strong>
          ${renderHorizontalBarSvg(s.logisticCoefficients || [], "coefficient", "#d1495b", "#4c9f70")}
        </div>
      </div>
    </div>

    <div class="card">
      <h3>Decision Tree Rules (Top 3 Levels)</h3>
      <p class="kpi-sub">Thresholds operate on standardized features after median imputation.</p>
      ${renderDecisionTreeHtml(s.decisionTree?.treeSnapshot)}
    </div>`;
}

function renderPredictPage() {
  const s = state.summary;
  const inputsHtml = s.featureNames
    .map((f) => {
      const med = s.eda.summaryStats[f]?.median ?? 0;
      const hint = FEATURE_HINTS[f] || `Training median: ${s.preprocessingMedians[f]}`;
      return `
        <div class="field">
          <label for="pred-${esc(f)}">${esc(f)}</label>
          <input type="number" step="any" id="pred-${esc(f)}" data-pred-field="${esc(f)}" value="${med}" required />
          <small>${esc(hint)}</small>
        </div>`;
    })
    .join("");

  const modelOptions = [
    `<option value="">Best Model (${esc(s.bestModelName)})</option>`,
    ...s.models.map((m) => `<option value="${esc(m.model)}">${esc(m.model)} (F1: ${m.f1Score.toFixed(3)})</option>`),
  ].join("");

  const p = state.lastPrediction;
  const resultHtml = p
    ? `
    <div class="card mt-16">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
        <div>
          <span class="kpi-label">Prediction Result (${esc(p.modelUsed)})</span>
          <div class="kpi-value" style="color:${p.label === 1 ? "var(--red)" : "var(--green)"};">
            ${esc(p.predictionText)}
          </div>
        </div>
        <span class="badge ${p.label === 1 ? "badge-red" : "badge-green"}" style="font-size:16px;padding:8px 14px;">
          Probability: ${(p.probability * 100).toFixed(1)}%
        </span>
      </div>
      <div class="prob-meter">
        <div class="prob-fill" style="width:${Math.round(p.probability * 100)}%;background:${p.label === 1 ? "var(--red)" : "var(--green)"};"></div>
      </div>

      <div class="grid grid-2 mt-16">
        <div>
          <h4>4-Model Consensus</h4>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Classifier</th><th>Prediction</th><th>Probability</th></tr></thead>
              <tbody>
                ${Object.entries(p.consensus)
                  .map(
                    ([name, info]) => `
                    <tr>
                      <td><strong>${esc(name)}</strong></td>
                      <td><span class="badge ${info.label === 1 ? "badge-red" : "badge-green"}">${esc(info.predictionText)}</span></td>
                      <td>${(info.probability * 100).toFixed(1)}%</td>
                    </tr>`
                  )
                  .join("")}
              </tbody>
            </table>
          </div>
        </div>
        <div>
          <h4>Preprocessed Feature Values</h4>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Feature</th><th>Effective Value</th><th>Status</th></tr></thead>
              <tbody>
                ${Object.entries(p.imputedValues)
                  .map(
                    ([f, info]) => `
                    <tr>
                      <td>${esc(f)}</td>
                      <td>${info.value}</td>
                      <td>${info.imputed ? '<span class="badge badge-amber">Median Imputed</span>' : "Provided"}</td>
                    </tr>`
                  )
                  .join("")}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>`
    : "";

  return `
    <div class="page-header">
      <div>
        <h1>Live Patient Predictor</h1>
        <p>Run real-time inference against models trained on <strong>${esc(s.datasetName)}</strong>. Entering <code>0</code> for <code>${esc(s.zeroAsMissingCols.join(", ") || "none")}</code> triggers median imputation.</p>
      </div>
      <div class="btn-row">
        <button type="button" id="btn-preset-diabetic" class="btn btn-secondary btn-sm">Notebook Sample (High Risk)</button>
        <button type="button" id="btn-preset-healthy" class="btn btn-secondary btn-sm">Low-Risk Profile</button>
      </div>
    </div>

    <div class="card">
      <form id="predict-form">
        <div class="form-grid mb-16">
          ${inputsHtml}
          <div class="field">
            <label for="pred-model">Classifier</label>
            <select id="pred-model">${modelOptions}</select>
            <small>All 4 classifiers also shown in consensus</small>
          </div>
        </div>
        <button type="submit" class="btn btn-primary">Run Prediction</button>
      </form>
    </div>
    ${resultHtml}`;
}

// ============================================================================
// Event Wiring for Insert Dataset & Interactive Pages
// ============================================================================
function parsePreviewCsv(text) {
  const lines = text
    .replace(/^\uFEFF/, "")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  if (lines.length < 2) return null;
  const headers = lines[0].split(",").map((h) => h.trim());
  if (headers.length < 2) return null;
  const rows = lines.slice(1, 9).map((l) => l.split(",").map((v) => v.trim()));
  return { headers, rows, totalRows: lines.length - 1 };
}

function wireInsertDatasetEvents() {
  document.querySelectorAll("[data-insert-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.insertTab = btn.dataset.insertTab;
      render();
    });
  });

  const resetBtn = document.getElementById("btn-reset-default");
  if (resetBtn) {
    resetBtn.addEventListener("click", async () => {
      try {
        resetBtn.disabled = true;
        const res = await api("/api/datasets/activate", {
          method: "POST",
          body: JSON.stringify({ id: "default" }),
        });
        state.summary = res.summary;
        state.datasets = res.datasets;
        state.lastPrediction = null;
        await refreshRowsOnly();
        updateTopbar();
        showToast("Restored default Pima Indians Diabetes dataset.");
        render();
      } catch (err) {
        showToast(err.message, "error");
        resetBtn.disabled = false;
      }
    });
  }

  document.querySelectorAll("[data-activate-id]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        btn.disabled = true;
        const res = await api("/api/datasets/activate", {
          method: "POST",
          body: JSON.stringify({ id: btn.dataset.activateId }),
        });
        state.summary = res.summary;
        state.datasets = res.datasets;
        state.lastPrediction = null;
        await refreshRowsOnly();
        updateTopbar();
        showToast(res.message);
        render();
      } catch (err) {
        showToast(err.message, "error");
        btn.disabled = false;
      }
    });
  });

  document.querySelectorAll("[data-delete-id]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        btn.disabled = true;
        const res = await api(`/api/datasets/${encodeURIComponent(btn.dataset.deleteId)}`, {
          method: "DELETE",
        });
        state.summary = res.summary;
        state.datasets = res.datasets;
        await refreshRowsOnly();
        updateTopbar();
        showToast(res.message);
        render();
      } catch (err) {
        showToast(err.message, "error");
        btn.disabled = false;
      }
    });
  });

  if (state.insertTab === "csv") {
    const textarea = document.getElementById("csv-textarea");
    const dropzone = document.getElementById("csv-dropzone");
    const fileInput = document.getElementById("csv-file-input");
    const targetSel = document.getElementById("ds-target-col");
    const zeroBox = document.getElementById("zero-missing-box");
    const previewStatus = document.getElementById("csv-preview-status");
    const previewWrap = document.getElementById("csv-preview-table-wrap");
    const nameInput = document.getElementById("ds-name");

    function updateCsvPreview() {
      const parsed = parsePreviewCsv(textarea.value);
      if (!parsed) {
        previewStatus.className = "alert alert-info";
        previewStatus.textContent = "Paste CSV text or select a .csv file to detect columns and preview rows.";
        targetSel.innerHTML = "";
        zeroBox.innerHTML = "";
        previewWrap.innerHTML = "";
        return;
      }

      previewStatus.className = "alert alert-success";
      previewStatus.textContent = `Detected ${parsed.headers.length} columns and ${parsed.totalRows} data rows.`;

      const defaultTarget = parsed.headers.includes("Outcome")
        ? "Outcome"
        : parsed.headers[parsed.headers.length - 1];
      targetSel.innerHTML = parsed.headers
        .map((h) => `<option value="${esc(h)}" ${h === defaultTarget ? "selected" : ""}>${esc(h)}</option>`)
        .join("");

      const renderZeroChecks = () => {
        const tgt = targetSel.value;
        const defaults = new Set(["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]);
        zeroBox.innerHTML = parsed.headers
          .filter((h) => h !== tgt)
          .map(
            (h) => `
            <label class="pill-check">
              <input type="checkbox" value="${esc(h)}" ${defaults.has(h) ? "checked" : ""}/>
              ${esc(h)}
            </label>`
          )
          .join("");
      };
      renderZeroChecks();
      targetSel.onchange = renderZeroChecks;

      previewWrap.innerHTML = `
        <table>
          <thead><tr>${parsed.headers.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead>
          <tbody>
            ${parsed.rows
              .map((r) => `<tr>${r.map((v) => `<td>${esc(v)}</td>`).join("")}</tr>`)
              .join("")}
          </tbody>
        </table>`;
    }

    textarea.addEventListener("input", updateCsvPreview);

    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      const file = e.dataTransfer?.files?.[0];
      if (file) readCsvFile(file);
    });
    fileInput.addEventListener("change", () => {
      const file = fileInput.files?.[0];
      if (file) readCsvFile(file);
    });

    function readCsvFile(file) {
      const reader = new FileReader();
      reader.onload = () => {
        textarea.value = String(reader.result || "");
        if (!nameInput.value.trim()) {
          nameInput.value = file.name.replace(/\.csv$/i, "");
        }
        updateCsvPreview();
      };
      reader.readAsText(file);
    }

    document.getElementById("btn-load-sample-csv").addEventListener("click", () => {
      if (!nameInput.value.trim()) nameInput.value = "Clinic Cohort Sample (30 rows)";
      textarea.value = [
        "Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age,Outcome",
        "1,88,64,22,70,24.2,0.21,23,0",
        "4,168,84,35,210,36.8,0.89,47,1",
        "0,95,70,25,85,26.1,0.33,26,0",
        "7,182,92,40,0,41.2,1.15,52,1",
        "2,102,68,20,90,25.5,0.29,25,0",
        "6,155,80,33,190,34.9,0.74,44,1",
        "1,78,60,18,65,22.8,0.19,22,0",
        "9,174,88,38,240,39.4,0.95,55,1",
        "3,112,72,26,105,28.9,0.41,31,0",
        "5,149,78,31,175,35.2,0.68,42,1",
        "0,91,66,19,75,23.9,0.24,24,0",
        "8,189,90,42,260,42.5,1.32,58,1",
        "2,108,74,24,95,27.1,0.36,29,0",
        "6,161,82,34,195,36.1,0.82,46,1",
        "1,84,62,17,60,21.7,0.16,21,0",
        "4,142,76,29,165,33.4,0.61,39,1",
        "3,99,70,23,88,26.8,0.31,28,0",
        "7,171,86,37,225,38.0,1.04,49,1",
        "2,115,72,25,110,29.3,0.44,33,0",
        "5,158,84,32,185,35.7,0.77,45,1",
        "0,86,65,20,72,23.5,0.22,23,0",
        "10,192,94,44,280,43.8,1.45,60,1",
        "1,97,68,21,82,25.0,0.28,27,0",
        "4,146,80,30,170,34.1,0.65,41,1",
        "2,105,71,22,92,27.4,0.35,30,0",
        "8,179,88,39,235,40.1,1.12,53,1",
        "1,89,64,19,68,24.0,0.20,24,0",
        "6,164,84,35,205,36.6,0.86,48,1",
        "3,118,74,27,115,29.8,0.47,35,0",
        "5,151,79,32,180,34.7,0.71,43,1",
      ].join("\n");
      updateCsvPreview();
    });

    document.getElementById("btn-upload-dataset").addEventListener("click", async (e) => {
      const btn = e.currentTarget;
      const feedback = document.getElementById("insert-feedback");
      try {
        btn.disabled = true;
        btn.textContent = "Training 4 ML models...";
        const zeroCols = Array.from(zeroBox.querySelectorAll("input:checked")).map((c) => c.value);
        const res = await api("/api/datasets/upload", {
          method: "POST",
          body: JSON.stringify({
            name: nameInput.value,
            csvText: textarea.value,
            targetColumn: targetSel.value,
            zeroAsMissingCols: zeroCols,
            testSize: Number(document.getElementById("ds-test-size").value),
            tune: true,
          }),
        });
        state.summary = res.summary;
        state.datasets = res.datasets;
        state.lastPrediction = null;
        state.rowOffset = 0;
        await refreshRowsOnly();
        updateTopbar();
        showToast(res.message);
        render();
        document.getElementById("insert-feedback").innerHTML = `
          <div class="alert alert-success">
            <strong>${esc(res.message)}</strong> Best classifier: <strong>${esc(res.summary.bestModelName)}</strong>
            (F1 = ${res.summary.models[0].f1Score.toFixed(3)}, AUC = ${res.summary.models[0].rocAuc.toFixed(3)}).
            <a href="#/models">View Model Evaluation</a> or <a href="#/predict">Test Predictions</a>.
          </div>`;
      } catch (err) {
        feedback.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
        showToast(err.message, "error");
        btn.disabled = false;
        btn.textContent = "Insert Dataset & Train All 4 Models";
      }
    });
  } else {
    function readRowForm() {
      const row = {};
      document.querySelectorAll("[data-row-field]").forEach((el) => {
        row[el.dataset.rowField] = Number(el.value);
      });
      return row;
    }

    document.getElementById("btn-queue-row").addEventListener("click", () => {
      const form = document.getElementById("append-row-form");
      if (!form.reportValidity()) return;
      state.pendingRows.push(readRowForm());
      render();
    });

    document.querySelectorAll("[data-remove-queued]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.pendingRows.splice(Number(btn.dataset.removeQueued), 1);
        render();
      });
    });

    document.getElementById("append-row-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const submitBtn = document.getElementById("btn-submit-rows");
      const feedback = document.getElementById("insert-feedback");
      try {
        const rowsToSend = state.pendingRows.length > 0 ? [...state.pendingRows] : [readRowForm()];
        submitBtn.disabled = true;
        submitBtn.textContent = "Retraining models...";
        const res = await api("/api/datasets/append", {
          method: "POST",
          body: JSON.stringify({ rows: rowsToSend, tune: true }),
        });
        state.pendingRows = [];
        state.summary = res.summary;
        state.datasets = res.datasets;
        state.lastPrediction = null;
        await refreshRowsOnly();
        updateTopbar();
        showToast(res.message);
        render();
        document.getElementById("insert-feedback").innerHTML = `
          <div class="alert alert-success"><strong>${esc(res.message)}</strong> Active rows: ${res.summary.eda.totalRawRows}.</div>`;
      } catch (err) {
        feedback.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
        showToast(err.message, "error");
        submitBtn.disabled = false;
        submitBtn.textContent = "Insert Row(s) & Retrain Models";
      }
    });
  }
}

function wireEdaEvents() {
  const featSel = document.getElementById("eda-feature-select");
  if (featSel) {
    featSel.addEventListener("change", () => {
      state.edaSelectedFeature = featSel.value;
      render();
    });
  }

  const searchInput = document.getElementById("explorer-search");
  if (searchInput) {
    let debounce;
    searchInput.addEventListener("input", () => {
      clearTimeout(debounce);
      debounce = setTimeout(async () => {
        state.rowSearch = searchInput.value;
        state.rowOffset = 0;
        await refreshRowsOnly();
        render();
      }, 250);
    });
  }

  const prevBtn = document.getElementById("btn-prev-rows");
  if (prevBtn) {
    prevBtn.addEventListener("click", async () => {
      state.rowOffset = Math.max(0, state.rowOffset - 20);
      await refreshRowsOnly();
      render();
    });
  }

  const nextBtn = document.getElementById("btn-next-rows");
  if (nextBtn) {
    nextBtn.addEventListener("click", async () => {
      state.rowOffset += 20;
      await refreshRowsOnly();
      render();
    });
  }
}

function wirePredictEvents() {
  const form = document.getElementById("predict-form");
  if (!form) return;

  const setPreset = (values) => {
    Object.entries(values).forEach(([k, v]) => {
      const el = document.querySelector(`[data-pred-field="${CSS.escape(k)}"]`);
      if (el) el.value = v;
    });
  };

  document.getElementById("btn-preset-diabetic")?.addEventListener("click", () => {
    setPreset({
      Pregnancies: 2,
      Glucose: 150,
      BloodPressure: 80,
      SkinThickness: 30,
      Insulin: 0,
      BMI: 33.5,
      DiabetesPedigreeFunction: 0.55,
      Age: 45,
    });
  });

  document.getElementById("btn-preset-healthy")?.addEventListener("click", () => {
    setPreset({
      Pregnancies: 1,
      Glucose: 89,
      BloodPressure: 66,
      SkinThickness: 23,
      Insulin: 94,
      BMI: 24.1,
      DiabetesPedigreeFunction: 0.167,
      Age: 24,
    });
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const patient = {};
    document.querySelectorAll("[data-pred-field]").forEach((el) => {
      patient[el.dataset.predField] = Number(el.value);
    });
    const modelName = document.getElementById("pred-model").value || undefined;
    try {
      state.lastPrediction = await api("/api/predict", {
        method: "POST",
        body: JSON.stringify({ patient, modelName }),
      });
      render();
    } catch (err) {
      showToast(err.message, "error");
    }
  });
}

// ============================================================================
// Main Router
// ============================================================================
function render() {
  if (!state.summary) return;
  updateTopbar();
  const page = getRoute();
  const root = document.getElementById("app-content");

  if (page === "overview") {
    root.innerHTML = renderOverviewPage();
  } else if (page === "insert-dataset") {
    root.innerHTML = renderInsertDatasetPage();
    wireInsertDatasetEvents();
  } else if (page === "eda") {
    root.innerHTML = renderEdaPage();
    wireEdaEvents();
  } else if (page === "models") {
    root.innerHTML = renderModelsPage();
  } else if (page === "predict") {
    root.innerHTML = renderPredictPage();
    wirePredictEvents();
  }
}

window.addEventListener("hashchange", render);

(async function bootstrap() {
  try {
    await loadInitialData();
    render();
  } catch (err) {
    document.getElementById("app-content").innerHTML = `
      <div class="alert alert-error">Failed to load Diabetes ML Studio: ${esc(err.message)}</div>`;
  }
})();
