/**
 * CSV parsing, serialization, and ML schema validation utilities.
 */

export function parseCsvLine(line) {
  const fields = [];
  let current = "";
  let inQuotes = false;

  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === '"' && line[i + 1] === '"') {
        current += '"';
        i += 1;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        current += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      fields.push(current.trim());
      current = "";
    } else {
      current += ch;
    }
  }
  fields.push(current.trim());
  return fields;
}

export function parseCsv(csvText) {
  if (typeof csvText !== "string" || !csvText.trim()) {
    throw new Error("CSV input is empty.");
  }
  const lines = csvText
    .replace(/^\uFEFF/, "")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  if (lines.length < 2) {
    throw new Error("CSV must contain a header row and at least one data row.");
  }

  const headers = parseCsvLine(lines[0]);
  if (headers.length < 2) {
    throw new Error("CSV must have at least 2 columns (features + target).");
  }
  if (new Set(headers).size !== headers.length) {
    throw new Error("CSV contains duplicate column headers.");
  }
  if (headers.some((h) => !h)) {
    throw new Error("CSV contains an empty column header.");
  }

  const rows = [];
  for (let r = 1; r < lines.length; r += 1) {
    const values = parseCsvLine(lines[r]);
    if (values.length !== headers.length) {
      throw new Error(
        `Row ${r + 1} has ${values.length} columns, expected ${headers.length}.`
      );
    }
    const rowObj = {};
    for (let c = 0; c < headers.length; c += 1) {
      const raw = values[c];
      if (raw === "" || raw.toLowerCase() === "na" || raw.toLowerCase() === "null" || raw.toLowerCase() === "nan") {
        rowObj[headers[c]] = null;
      } else {
        const num = Number(raw);
        if (!Number.isFinite(num)) {
          throw new Error(
            `Non-numeric value "${raw}" at row ${r + 1}, column "${headers[c]}".`
          );
        }
        rowObj[headers[c]] = num;
      }
    }
    rows.push(rowObj);
  }

  return { headers, rows };
}

export function serializeCsv(headers, rows) {
  const escape = (val) => {
    if (val === null || val === undefined) return "";
    const s = String(val);
    return s.includes(",") || s.includes('"') || s.includes("\n")
      ? `"${s.replace(/"/g, '""')}"`
      : s;
  };
  const headerLine = headers.map(escape).join(",");
  const dataLines = rows.map((row) => headers.map((h) => escape(row[h])).join(","));
  return [headerLine, ...dataLines].join("\n") + "\n";
}

export function validateDataset(csvText, options = {}) {
  const { headers, rows } = parseCsv(csvText);

  if (rows.length < 10) {
    throw new Error(
      `Dataset must have at least 10 rows for train/test splitting and cross-validation (found ${rows.length}).`
    );
  }

  const targetColumn = options.targetColumn || (headers.includes("Outcome") ? "Outcome" : headers[headers.length - 1]);
  if (!headers.includes(targetColumn)) {
    throw new Error(`Target column "${targetColumn}" not found in CSV headers.`);
  }

  const featureNames = headers.filter((h) => h !== targetColumn);
  if (featureNames.length < 1) {
    throw new Error("Dataset must contain at least one feature column.");
  }

  let positiveCount = 0;
  let negativeCount = 0;
  for (let i = 0; i < rows.length; i += 1) {
    const t = rows[i][targetColumn];
    if (t !== 0 && t !== 1) {
      throw new Error(
        `Target column "${targetColumn}" must be binary (0 or 1). Found "${t}" at row ${i + 2}.`
      );
    }
    if (t === 1) positiveCount += 1;
    else negativeCount += 1;
  }

  if (positiveCount < 3 || negativeCount < 3) {
    throw new Error(
      `Target column "${targetColumn}" needs at least 3 samples of each class (found 0: ${negativeCount}, 1: ${positiveCount}).`
    );
  }

  const defaultZeroMissing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"];
  const zeroAsMissingCols = Array.isArray(options.zeroAsMissingCols)
    ? options.zeroAsMissingCols.filter((c) => featureNames.includes(c))
    : defaultZeroMissing.filter((c) => featureNames.includes(c));

  return {
    headers,
    featureNames,
    targetColumn,
    zeroAsMissingCols,
    rows,
  };
}
