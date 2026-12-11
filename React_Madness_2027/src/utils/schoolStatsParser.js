/**
 * Parses, cleans, and combines Sports-Reference Men's CBB School Stats
 * (Advanced School Stats & Advanced Opponent Stats, plus legacy Basic CSVs).
 */

const WL_GROUPS = ["Overall", "Conf", "Home", "Away"];

export const SEASON_TOTAL_COLUMNS = [
  "Tm.",
  "Opp.",
  "MP",
  "FG",
  "FGA",
  "3P",
  "3PA",
  "FT",
  "FTA",
  "ORB",
  "TRB",
  "AST",
  "STL",
  "BLK",
  "TOV",
  "PF",
];

export const OPP_ADVANCED_RENAME = {
  ORtg: "DRtg",
  FTr: "Opp_FTr",
  "3PAr": "Opp_3PAr",
  "TS%": "Opp_TS%",
  "TRB%": "Opp_TRB%",
  "AST%": "Opp_AST%",
  "STL%": "Opp_STL%",
  "BLK%": "Opp_BLK%",
  "eFG%": "Opp_eFG%",
  "TOV%": "Opp_TOV%",
  "ORB%": "Opp_ORB%",
  "FT/FGA": "Opp_FT/FGA",
};

function normalizeGroupPrefix(group) {
  const g = String(group || "").trim().replace(/\.$/, "");
  if (g === "Conf" || g === "Conference") return "Conf";
  if (g === "Home") return "Home";
  if (g === "Away") return "Away";
  return "";
}

/**
 * RFC-4180 CSV parser handling quoted commas and embedded quotes.
 */
export function parseCsvMatrix(text) {
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  const src = String(text || "").replace(/^\uFEFF/, "");
  for (let i = 0; i < src.length; i += 1) {
    const ch = src[i];
    if (inQuotes) {
      if (ch === '"') {
        if (src[i + 1] === '"') {
          field += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\r") {
      if (src[i + 1] === "\n") i += 1;
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else if (ch === "\n") {
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }
  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }
  return rows.filter((r) => r.some((cell) => cell.trim() !== ""));
}

/**
 * Disambiguate Sports-Reference's repeated W/L columns (Overall, Conf, Home, Away),
 * drop empty spacer columns, and rename opponent-advanced columns when kind === "OppAdvanced".
 */
function cleanHeadersAndRows(rawHeaders, rawRows, { extractNcaa = true, kind = null } = {}) {
  let wCount = 0;
  let lCount = 0;
  const keepIndices = [];
  const columns = [];

  const isOppAdv =
    kind === "OppAdvanced" ||
    rawHeaders.some((h) => String(h || "").trim() === "DRtg" || String(h || "").trim().startsWith("Opp_"));

  rawHeaders.forEach((rawCol, idx) => {
    const col = String(rawCol || "").trim();
    if (!col || /^Unnamed/i.test(col)) {
      return;
    }
    let name = col;
    if (col === "W") {
      const grp = WL_GROUPS[wCount] || `W${wCount + 1}`;
      name = grp === "Overall" ? "W" : `${grp}_W`;
      wCount += 1;
    } else if (col === "L") {
      const grp = WL_GROUPS[lCount] || `L${lCount + 1}`;
      name = grp === "Overall" ? "L" : `${grp}_L`;
      lCount += 1;
    } else if (isOppAdv && col in OPP_ADVANCED_RENAME) {
      name = OPP_ADVANCED_RENAME[col];
    }
    keepIndices.push(idx);
    columns.push(name);
  });

  const rkPos = columns.indexOf("Rk");
  const schoolPos = columns.indexOf("School");
  if (rkPos === -1 || schoolPos === -1) {
    throw new Error("Could not find 'Rk' and 'School' columns in the table.");
  }

  let outColumns = [...columns];
  const hasMadeNcaa = outColumns.includes("Made_NCAA");
  if (extractNcaa && !hasMadeNcaa) {
    outColumns.splice(schoolPos + 1, 0, "Made_NCAA");
  }

  const rows = [];
  let ncaaCount = 0;

  for (const rawRow of rawRows) {
    const picked = keepIndices.map((idx) => String(rawRow[idx] ?? "").trim());
    const rkVal = picked[rkPos];
    if (!/^\d+$/.test(rkVal)) {
      continue;
    }

    const record = {};
    columns.forEach((col, i) => {
      let val = picked[i];
      if (col === "School") {
        const isNcaa = /\s+NCAA$/.test(val);
        if (isNcaa) ncaaCount += 1;
        if (extractNcaa) {
          val = val.replace(/\s+NCAA$/, "").trim();
          record.Made_NCAA = isNcaa ? 1 : 0;
        }
        record[col] = val;
      } else if (col === "Made_NCAA") {
        const flag = val === "1" || val.toLowerCase() === "true" ? 1 : 0;
        if (flag) ncaaCount += 1;
        record[col] = flag;
      } else if (val === "") {
        record[col] = "";
      } else {
        const num = Number(val);
        record[col] = Number.isNaN(num) ? val : num;
      }
    });
    rows.push(record);
  }

  let detectedKind = kind;
  if (!detectedKind) {
    if (outColumns.includes("DRtg") || outColumns.some((c) => c.startsWith("Opp_"))) {
      detectedKind = "OppAdvanced";
    } else if (outColumns.includes("Pace") || outColumns.includes("ORtg")) {
      detectedKind = "Advanced";
    } else {
      detectedKind = "Basic";
    }
  }

  return {
    kind: detectedKind,
    columns: outColumns,
    rows,
    ncaaCount,
  };
}

/**
 * Parse a Sports-Reference CSV export (with or without the top super-header row).
 */
export function parseSchoolStatsCsv(csvText, options = {}) {
  const matrix = parseCsvMatrix(csvText);
  if (matrix.length < 2) {
    throw new Error("CSV appears to be empty.");
  }

  const headerIdx = matrix.findIndex(
    (r) => r.some((c) => c.trim() === "Rk") && r.some((c) => c.trim() === "School")
  );
  if (headerIdx === -1) {
    throw new Error("CSV does not contain 'Rk' and 'School' headers.");
  }

  const headers = matrix[headerIdx];
  const dataRows = matrix.slice(headerIdx + 1);
  return cleanHeadersAndRows(headers, dataRows, options);
}

/**
 * Parse a Sports-Reference HTML page (saved via Ctrl+S or fetched via HTTP).
 */
export function parseSchoolStatsHtml(htmlText, preferredKind = "Advanced", options = {}) {
  if (typeof DOMParser === "undefined") {
    throw new Error("HTML parsing requires a browser DOMParser environment.");
  }
  const doc = new DOMParser().parseFromString(htmlText, "text/html");

  const pageTitle = (doc.querySelector("title")?.textContent || "").toLowerCase();
  const oppTable =
    doc.querySelector("table#adv_opp_stats") ||
    doc.querySelector("table#advanced-opponent-stats") ||
    doc.querySelector("table#basic_opp_stats");
  const advTable =
    doc.querySelector("table#adv_school_stats") ||
    doc.querySelector("table#advanced-school-stats");

  let detectedKind = preferredKind;
  if (oppTable || pageTitle.includes("opponent")) {
    detectedKind = "OppAdvanced";
  } else if (advTable || pageTitle.includes("advanced school")) {
    detectedKind = "Advanced";
  }

  const table =
    (detectedKind === "OppAdvanced" ? oppTable : advTable) ||
    advTable ||
    oppTable ||
    Array.from(doc.querySelectorAll("table")).find((t) => {
      const txt = t.querySelector("thead")?.textContent || "";
      return txt.includes("Rk") && txt.includes("School");
    });

  if (!table) {
    throw new Error(
      "Could not find an Advanced School Stats or Advanced Opponent Stats table in the HTML."
    );
  }

  const headRows = Array.from(table.querySelectorAll("thead tr"));
  if (headRows.length === 0) {
    throw new Error("Table has no header rows.");
  }

  const groupRow = headRows.length > 1 ? headRows[0] : null;
  const colRow = headRows[headRows.length - 1];

  const groupLabels = [];
  if (groupRow) {
    for (const cell of Array.from(groupRow.children)) {
      const span = Number(cell.getAttribute("colspan") || 1);
      const label = cell.textContent.trim();
      for (let i = 0; i < span; i += 1) groupLabels.push(label);
    }
  }

  const rawHeaders = Array.from(colRow.children).map((cell, idx) => {
    const name = cell.textContent.trim();
    const prefix = normalizeGroupPrefix(groupLabels[idx]);
    if (!name) return "";
    if ((name === "W" || name === "L") && prefix) {
      return `${prefix}_${name}`;
    }
    return name;
  });

  const bodyRows = Array.from(table.querySelectorAll("tbody tr"))
    .filter((tr) => !tr.classList.contains("thead") && !tr.classList.contains("over_header"))
    .map((tr) => Array.from(tr.children).map((cell) => cell.textContent.trim()));

  return cleanHeadersAndRows(rawHeaders, bodyRows, { ...options, kind: detectedKind });
}

/**
 * Auto-detect HTML vs CSV input and parse cleanly.
 */
export function parseInputAuto(text, preferredKind = "Advanced", options = {}) {
  const sample = String(text || "").trimStart().slice(0, 400).toLowerCase();
  if (sample.includes("<!doctype") || sample.includes("<html") || sample.includes("<table")) {
    return parseSchoolStatsHtml(text, preferredKind, options);
  }
  return parseSchoolStatsCsv(text, { ...options, kind: preferredKind });
}

/**
 * Serialize columns + row objects to RFC-4180 CSV.
 */
export function toCsv(columns, rows) {
  const escape = (value) => {
    const str = value === null || value === undefined ? "" : String(value);
    if (/[",\r\n]/.test(str)) {
      return `"${str.replace(/"/g, '""')}"`;
    }
    return str;
  };
  const headerLine = columns.map(escape).join(",");
  const bodyLines = rows.map((row) => columns.map((col) => escape(row[col])).join(","));
  return `${headerLine}\n${bodyLines.join("\n")}\n`;
}

/**
 * Infer year and Advanced / OppAdvanced kind from a filename like "2025OppAdvanced.csv".
 */
export function inferMetaFromFilename(filename) {
  const yearMatch = String(filename || "").match(/(20\d{2}|19\d{2})/);
  const lower = String(filename || "").toLowerCase();
  let kind = null;
  if (lower.includes("opp")) {
    kind = "OppAdvanced";
  } else if (lower.includes("adv")) {
    kind = "Advanced";
  } else if (lower.includes("basic")) {
    kind = "Basic";
  }
  return {
    year: yearMatch ? Number(yearMatch[1]) : null,
    kind,
  };
}

/**
 * Combine multiple seasons of Advanced School Stats + Advanced Opponent Stats
 * into one unified per-game / tempo-free dataset (with DRtg and NetRtg).
 * Input: array of { year: number, advancedCsv?: string, oppAdvancedCsv?: string }
 */
export function combineSeasonDatasets(seasonEntries, options = {}) {
  const extractNcaa = options.extractNcaa ?? true;
  const perGame = options.perGame ?? true;
  const sorted = [...seasonEntries].sort((a, b) => a.year - b.year);

  const advColOrder = [];
  const oppOnlyColOrder = [];
  const combinedRows = [];
  const yearsIncluded = [];
  const warnings = [];
  let hasBothOrtgAndDrtg = false;

  for (const entry of sorted) {
    const adv = entry.advancedCsv
      ? parseSchoolStatsCsv(entry.advancedCsv, { extractNcaa, kind: "Advanced" })
      : null;
    const opp = entry.oppAdvancedCsv
      ? parseSchoolStatsCsv(entry.oppAdvancedCsv, { extractNcaa, kind: "OppAdvanced" })
      : null;
    if (!adv && !opp) continue;

    yearsIncluded.push(entry.year);

    if (adv) {
      for (const col of adv.columns) {
        if (!advColOrder.includes(col)) advColOrder.push(col);
      }
    }
    if (opp) {
      for (const col of opp.columns) {
        if (!advColOrder.includes(col) && !oppOnlyColOrder.includes(col)) {
          oppOnlyColOrder.push(col);
        }
      }
    }

    if (adv && !opp) {
      warnings.push(`${entry.year}: missing OppAdvanced.csv (defensive columns left blank).`);
    } else if (!adv && opp) {
      warnings.push(`${entry.year}: missing Advanced.csv (offensive columns left blank).`);
    }

    const oppBySchool = new Map();
    if (opp) {
      for (const row of opp.rows) oppBySchool.set(row.School, row);
    }

    const seenSchools = new Set();
    let unmatchedOppCount = 0;

    if (adv) {
      for (const aRow of adv.rows) {
        seenSchools.add(aRow.School);
        const oRow = oppBySchool.get(aRow.School);
        if (opp && !oRow) unmatchedOppCount += 1;

        const merged = { Year: entry.year, ...aRow };
        if (oRow) {
          for (const col of opp.columns) {
            if (!(col in merged) || merged[col] === "" || merged[col] === undefined) {
              merged[col] = oRow[col];
            }
          }
        }
        if (
          typeof merged.ORtg === "number" &&
          typeof merged.DRtg === "number"
        ) {
          merged.NetRtg = Math.round((merged.ORtg - merged.DRtg) * 100) / 100;
          hasBothOrtgAndDrtg = true;
        }
        combinedRows.push(merged);
      }
    }

    if (opp) {
      for (const oRow of opp.rows) {
        if (seenSchools.has(oRow.School)) continue;
        combinedRows.push({ Year: entry.year, ...oRow });
      }
    }

    if (unmatchedOppCount > 0) {
      warnings.push(
        `${entry.year}: ${unmatchedOppCount} team(s) in Advanced had no matching OppAdvanced row.`
      );
    }
  }

  // Place DRtg and NetRtg right next to ORtg when present for readability
  const baseOrder = [...advColOrder, ...oppOnlyColOrder];
  const columns = ["Year"];
  for (const col of baseOrder) {
    if (col === "DRtg" && hasBothOrtgAndDrtg) continue;
    columns.push(col);
    if (col === "ORtg" && hasBothOrtgAndDrtg) {
      columns.push("DRtg", "NetRtg");
    }
  }
  if (!columns.includes("DRtg") && baseOrder.includes("DRtg")) {
    columns.push("DRtg");
  }

  const totalColSet = new Set(SEASON_TOTAL_COLUMNS);

  const normalizedRows = combinedRows.map((row) => {
    const games = Number(row.G);
    const canDivide = perGame && Number.isFinite(games) && games > 0;
    const out = {};
    for (const col of columns) {
      const val = row[col] ?? "";
      if (canDivide && totalColSet.has(col) && val !== "" && Number.isFinite(Number(val))) {
        out[col] = Math.round((Number(val) / games) * 100) / 100;
      } else {
        out[col] = val;
      }
    }
    return out;
  });

  const ncaaCount = normalizedRows.filter(
    (r) => r.Made_NCAA === 1 || /\s+NCAA$/.test(String(r.School || ""))
  ).length;

  return {
    kind: "Combined",
    columns,
    rows: normalizedRows,
    years: yearsIncluded,
    ncaaCount,
    warnings,
  };
}

/**
 * Join FUHistory.csv tournament games with combined AllSchoolStats by (Year, AFTeam / AUTeam).
 */
export function combineStatsWithHistory(historyCsvText, combinedStats) {
  const matrix = parseCsvMatrix(historyCsvText);
  if (matrix.length < 2) {
    throw new Error("FUHistory.csv appears to be empty.");
  }
  const histHeaders = matrix[0].map((h) => h.trim());
  const yearIdx = histHeaders.indexOf("Year");
  const afIdx = histHeaders.indexOf("AFTeam");
  const auIdx = histHeaders.indexOf("AUTeam");
  if (yearIdx === -1 || afIdx === -1 || auIdx === -1) {
    throw new Error("FUHistory.csv must contain Year, AFTeam, and AUTeam columns.");
  }

  const availableYears = new Set(combinedStats.years);
  const statCols = combinedStats.columns.filter(
    (c) => c !== "Year" && c !== "School" && c !== "Rk" && c !== "Made_NCAA"
  );
  const statsIndex = new Map();
  for (const row of combinedStats.rows) {
    statsIndex.set(`${row.Year}||${row.School}`, row);
  }

  const columns = [
    ...histHeaders,
    ...statCols.map((c) => `F_${c}`),
    ...statCols.map((c) => `U_${c}`),
  ];

  const rows = [];
  const missingTeams = new Set();

  for (const rawRow of matrix.slice(1)) {
    const yr = Number(rawRow[yearIdx]);
    if (!availableYears.has(yr)) continue;

    const record = {};
    histHeaders.forEach((h, i) => {
      const val = String(rawRow[i] ?? "").trim();
      const num = Number(val);
      record[h] =
        val !== "" && !Number.isNaN(num) && h !== "Region" && h !== "AFTeam" && h !== "AUTeam"
          ? num
          : val;
    });

    const fStats = statsIndex.get(`${yr}||${record.AFTeam}`);
    const uStats = statsIndex.get(`${yr}||${record.AUTeam}`);
    if (!fStats) missingTeams.add(`${yr}: ${record.AFTeam}`);
    if (!uStats) missingTeams.add(`${yr}: ${record.AUTeam}`);

    for (const c of statCols) {
      record[`F_${c}`] = fStats ? (fStats[c] ?? "") : "";
      record[`U_${c}`] = uStats ? (uStats[c] ?? "") : "";
    }
    rows.push(record);
  }

  return {
    kind: "HistoryCombined",
    columns,
    rows,
    years: combinedStats.years,
    ncaaCount: rows.length,
    missingTeams: Array.from(missingTeams).sort(),
  };
}
