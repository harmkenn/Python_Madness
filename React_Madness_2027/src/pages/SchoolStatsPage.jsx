import React, { useEffect, useMemo, useState } from "react";
import {
  inferMetaFromFilename,
  parseCsvMatrix,
  parseInputAuto,
  toCsv,
} from "../utils/schoolStatsParser.js";

const YEARS = Array.from({ length: 20 }, (_, i) => 2027 - i); // 2027 down to 2008

function srUrl(year, kind) {
  const slug = kind === "Advanced" ? "advanced-school-stats" : "school-stats";
  return `https://www.sports-reference.com/cbb/seasons/men/${year}-${slug}.html`;
}

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

export default function App() {
  const [year, setYear] = useState(2025);
  const [extractNcaa, setExtractNcaa] = useState(true);
  const [pasteKind, setPasteKind] = useState("Basic");
  const [pasteText, setPasteText] = useState("");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState(null); // { tone: 'info'|'success'|'warn'|'error', text: string }
  const [dataFiles, setDataFiles] = useState([]);
  const [dataDir, setDataDir] = useState("React_Madness_2027/data");
  const [datasets, setDatasets] = useState({}); // key: "2025Basic.csv" -> { filename, year, kind, columns, rows, ncaaCount, source }
  const [activeKey, setActiveKey] = useState("");
  const [search, setSearch] = useState("");
  const [yearFilter, setYearFilter] = useState("ALL");
  const [ncaaOnly, setNcaaOnly] = useState(false);
  const [rowLimit, setRowLimit] = useState(200);
  const [sortConfig, setSortConfig] = useState({ col: "Rk", dir: "asc" });

  async function refreshDataFiles() {
    try {
      const resp = await fetch("/api/files");
      const json = await resp.json();
      if (resp.ok) {
        setDataFiles(json.files || []);
        if (json.dataDir) setDataDir(json.dataDir);
      }
    } catch {
      // Running outside Vite dev server (e.g., static preview); downloads still work.
    }
  }

  useEffect(() => {
    refreshDataFiles();
  }, []);

  function storeDataset(filename, parsed, meta) {
    const entry = {
      filename,
      year: meta.year,
      kind: parsed.kind || meta.kind,
      columns: parsed.columns,
      rows: parsed.rows,
      ncaaCount: parsed.ncaaCount,
      source: meta.source,
    };
    setDatasets((prev) => ({ ...prev, [filename]: entry }));
    setActiveKey(filename);
    setYearFilter("ALL");
    setSortConfig({
      col: parsed.columns.includes("Year") ? "Year" : parsed.columns.includes("Rk") ? "Rk" : parsed.columns[0],
      dir: parsed.columns.includes("Year") ? "desc" : "asc",
    });
  }

  async function saveCsvToDataFolder(filename, columns, rows) {
    const csv = toCsv(columns, rows);
    const resp = await fetch("/api/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename, csv }),
    });
    const json = await resp.json();
    if (!resp.ok || !json.ok) {
      throw new Error(json.error || "Failed to save file.");
    }
    await refreshDataFiles();
    return json;
  }

  async function handleFetch(kinds) {
    setBusy(true);
    setStatus({ tone: "info", text: `Requesting ${year} ${kinds.join(" & ")} from Sports-Reference...` });
    const warnings = [];
    const saved = [];

    try {
      for (let i = 0; i < kinds.length; i += 1) {
        const kind = kinds[i];
        if (i > 0) {
          setStatus({ tone: "info", text: "Waiting 3 seconds to respect Sports-Reference rate limits..." });
          await new Promise((resolve) => setTimeout(resolve, 3000));
        }

        const resp = await fetch("/api/fetch-sr", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ year, kind }),
        });
        const json = await resp.json();

        if (!json.ok) {
          warnings.push(json.error || `Failed to fetch ${year} ${kind}.`);
          continue;
        }

        const parsed = parseInputAuto(json.html, kind, { extractNcaa });
        const filename = `${year}${kind}.csv`;
        storeDataset(filename, parsed, { year, kind, source: json.url });
        await saveCsvToDataFolder(filename, parsed.columns, parsed.rows);
        saved.push(`${filename} (${parsed.rows.length} teams)`);
      }

      if (saved.length > 0 && warnings.length === 0) {
        setStatus({ tone: "success", text: `Saved ${saved.join(" and ")} into the data folder.` });
      } else if (saved.length > 0) {
        setStatus({ tone: "warn", text: `Saved ${saved.join(", ")}. Issue: ${warnings.join(" | ")}` });
      } else {
        setStatus({ tone: "warn", text: warnings.join(" | ") });
      }
    } catch (err) {
      setStatus({ tone: "error", text: err.message });
    } finally {
      setBusy(false);
    }
  }

  async function handleImportFiles(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0) return;

    setBusy(true);
    const loaded = [];
    const errors = [];

    try {
      for (const file of files) {
        try {
          const text = await file.text();
          const guessed = inferMetaFromFilename(file.name);
          const targetYear = guessed.year || year;
          const preferredKind = guessed.kind || pasteKind;
          const parsed = parseInputAuto(text, preferredKind, { extractNcaa });
          const finalKind = parsed.kind || preferredKind;
          const filename = `${targetYear}${finalKind}.csv`;
          storeDataset(filename, parsed, {
            year: targetYear,
            kind: finalKind,
            source: `Imported ${file.name}`,
          });
          loaded.push(`${filename} (${parsed.rows.length} teams)`);
        } catch (err) {
          errors.push(`${file.name}: ${err.message}`);
        }
      }

      if (loaded.length && !errors.length) {
        setStatus({
          tone: "success",
          text: `Parsed ${loaded.join(", ")}. Review below and click "Save to data/" to write the cleaned CSV.`,
        });
      } else if (loaded.length) {
        setStatus({ tone: "warn", text: `Parsed ${loaded.join(", ")}. Errors: ${errors.join(" | ")}` });
      } else {
        setStatus({ tone: "error", text: errors.join(" | ") });
      }
    } finally {
      setBusy(false);
    }
  }

  function handleParsePaste() {
    if (!pasteText.trim()) {
      setStatus({ tone: "warn", text: "Paste a Sports-Reference CSV export or page HTML first." });
      return;
    }
    try {
      const parsed = parseInputAuto(pasteText, pasteKind, { extractNcaa });
      const finalKind = parsed.kind || pasteKind;
      const filename = `${year}${finalKind}.csv`;
      storeDataset(filename, parsed, {
        year,
        kind: finalKind,
        source: "Pasted text",
      });
      setStatus({
        tone: "success",
        text: `Parsed ${parsed.rows.length} teams for ${filename}. Click "Save to data/" to store it.`,
      });
    } catch (err) {
      setStatus({ tone: "error", text: err.message });
    }
  }

  async function handleLoadExistingFile(filename) {
    setBusy(true);
    try {
      const resp = await fetch(`/api/file?name=${encodeURIComponent(filename)}`);
      const json = await resp.json();
      if (!resp.ok) throw new Error(json.error || "Could not read file.");
      const guessed = inferMetaFromFilename(filename);

      let parsed;
      if (/^\d{4}(Basic|Advanced)\.csv$/i.test(filename)) {
        parsed = parseInputAuto(json.content, guessed.kind || "Basic", { extractNcaa });
      } else {
        const matrix = parseCsvMatrix(json.content);
        if (matrix.length < 2) throw new Error(`${filename} is empty.`);
        const columns = matrix[0].map((c) => c.trim());
        const rows = matrix.slice(1).map((r) => {
          const rec = {};
          columns.forEach((col, i) => {
            const val = String(r[i] ?? "").trim();
            const num = Number(val);
            rec[col] = val !== "" && !Number.isNaN(num) && !["School", "AFTeam", "AUTeam", "Region"].includes(col)
              ? num
              : val;
          });
          return rec;
        });
        const ncaaCount = rows.filter((r) => r.Made_NCAA === 1).length;
        parsed = { kind: "Dataset", columns, rows, ncaaCount };
      }

      storeDataset(filename, parsed, {
        year: guessed.year || year,
        kind: parsed.kind,
        source: `Loaded from data/${filename}`,
      });
      setStatus({
        tone: "info",
        text: `Loaded ${filename} (${parsed.rows.length.toLocaleString()} rows, ${parsed.columns.length} columns).`,
      });
    } catch (err) {
      setStatus({ tone: "error", text: err.message });
    } finally {
      setBusy(false);
    }
  }

  async function handleCombineAll(includeHistory = false) {
    setBusy(true);
    const outName = includeHistory ? "FUStats.csv" : "AllSchoolStats.csv";
    setStatus({
      tone: "info",
      text: includeHistory
        ? "Combining all seasons of Basic + Advanced stats with FUHistory.csv..."
        : "Combining all seasons of Basic + Advanced stats into one dataset...",
    });
    try {
      const resp = await fetch("/api/combine", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          includeHistory,
          extractNcaa,
          filename: outName,
        }),
      });
      const json = await resp.json();
      if (!resp.ok || !json.ok) {
        throw new Error(json.error || "Failed to combine datasets.");
      }
      storeDataset(
        json.filename,
        {
          kind: includeHistory ? "HistoryCombined" : "Combined",
          columns: json.columns,
          rows: json.rows,
          ncaaCount: json.ncaaCount,
        },
        {
          year: null,
          kind: includeHistory ? "HistoryCombined" : "Combined",
          source: `Combined ${json.years[0]}–${json.years[json.years.length - 1]} (${json.years.length} seasons)`,
        }
      );
      await refreshDataFiles();
      const warnSuffix = json.warnings?.length ? ` Note: ${json.warnings.join(" ")}` : "";
      setStatus({
        tone: "success",
        text: `Saved ${json.filename} (${json.rows.length.toLocaleString()} rows, ${json.columns.length} columns, ${formatBytes(json.bytes)}) covering ${json.years.join(", ")}.${warnSuffix}`,
      });
    } catch (err) {
      setStatus({ tone: "error", text: err.message });
    } finally {
      setBusy(false);
    }
  }

  async function handleSaveActive() {
    if (!activeDataset) return;
    setBusy(true);
    try {
      const res = await saveCsvToDataFolder(
        activeDataset.filename,
        activeDataset.columns,
        activeDataset.rows
      );
      setStatus({
        tone: "success",
        text: `Saved ${res.filename} (${formatBytes(res.bytes)}) to ${res.path}`,
      });
    } catch (err) {
      setStatus({ tone: "error", text: err.message });
    } finally {
      setBusy(false);
    }
  }

  function handleDownloadActive() {
    if (!activeDataset) return;
    const csv = toCsv(activeDataset.columns, activeDataset.rows);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = activeDataset.filename;
    link.click();
    URL.revokeObjectURL(link.href);
  }

  const activeDataset = datasets[activeKey] || null;

  const detectedSeasonYears = useMemo(() => {
    const yrs = new Set();
    for (const f of dataFiles) {
      const m = f.name.match(/^(\d{4})(Basic|Advanced)\.csv$/i);
      if (m) yrs.add(Number(m[1]));
    }
    return Array.from(yrs).sort((a, b) => a - b);
  }, [dataFiles]);

  const hasHistoryFile = useMemo(
    () => dataFiles.some((f) => f.name.toLowerCase() === "fuhistory.csv"),
    [dataFiles]
  );

  const availablePreviewYears = useMemo(() => {
    if (!activeDataset || !activeDataset.columns.includes("Year")) return [];
    const yrs = new Set(activeDataset.rows.map((r) => r.Year).filter((v) => v !== "" && v !== undefined));
    return Array.from(yrs).sort((a, b) => Number(b) - Number(a));
  }, [activeDataset]);

  const visibleRows = useMemo(() => {
    if (!activeDataset) return [];
    let rows = activeDataset.rows;
    if (yearFilter !== "ALL" && activeDataset.columns.includes("Year")) {
      rows = rows.filter((r) => String(r.Year) === String(yearFilter));
    }
    if (search.trim()) {
      const q = search.trim().toLowerCase();
      rows = rows.filter(
        (r) =>
          String(r.School || "").toLowerCase().includes(q) ||
          String(r.AFTeam || "").toLowerCase().includes(q) ||
          String(r.AUTeam || "").toLowerCase().includes(q)
      );
    }
    if (ncaaOnly && (activeDataset.columns.includes("Made_NCAA") || activeDataset.columns.includes("School"))) {
      rows = rows.filter((r) => r.Made_NCAA === 1 || /\s+NCAA$/.test(String(r.School || "")));
    }
    if (sortConfig.col) {
      const { col, dir } = sortConfig;
      const mult = dir === "asc" ? 1 : -1;
      rows = [...rows].sort((a, b) => {
        const av = a[col];
        const bv = b[col];
        if (typeof av === "number" && typeof bv === "number") return (av - bv) * mult;
        return String(av ?? "").localeCompare(String(bv ?? "")) * mult;
      });
    }
    return rows;
  }, [activeDataset, yearFilter, search, ncaaOnly, sortConfig]);

  const displayedRows = useMemo(() => {
    if (rowLimit === 0) return visibleRows;
    return visibleRows.slice(0, rowLimit);
  }, [visibleRows, rowLimit]);

  function toggleSort(col) {
    setSortConfig((prev) =>
      prev.col === col
        ? { col, dir: prev.dir === "asc" ? "desc" : "asc" }
        : { col, dir: col === "School" || col === "Rk" ? "asc" : "desc" }
    );
  }

  return (
    <div className="collector-page">
      <header className="hero">
        <div>
          <p className="eyebrow">React Madness 2027</p>
          <h1>Sports-Reference School Stats Collector</h1>
          <p className="subtitle">
            Fetch or import Basic &amp; Advanced college basketball stats, clean repeated headers and
            duplicate W/L columns, and save directly to <code>data/</code>.
          </p>
        </div>
        <div className="year-box">
          <label htmlFor="season-year">Season</label>
          <select
            id="season-year"
            value={year}
            onChange={(e) => setYear(Number(e.target.value))}
          >
            {YEARS.map((y) => (
              <option key={y} value={y}>
                {y} ({y - 1}-{String(y).slice(-2)})
              </option>
            ))}
          </select>
          <label className="checkbox">
            <input
              type="checkbox"
              checked={extractNcaa}
              onChange={(e) => setExtractNcaa(e.target.checked)}
            />
            <span>Extract Made_NCAA &amp; strip &ldquo;NCAA&rdquo;</span>
          </label>
        </div>
      </header>

      {status && <div className={`banner banner-${status.tone}`}>{status.text}</div>}

      <section className="grid">
        <div className="card">
          <h2>1. Direct Fetch (Sports-Reference)</h2>
          <p className="muted">
            Tries a standard HTTP fetch via the local Vite dev server (with a 3s pause between Basic
            and Advanced). If Sports-Reference serves a Cloudflare 403 challenge, use Step 2 below.
          </p>
          <div className="button-row">
            <button
              className="btn btn-primary"
              disabled={busy}
              onClick={() => handleFetch(["Basic", "Advanced"])}
            >
              Fetch {year} Basic &amp; Advanced
            </button>
            <button
              className="btn"
              disabled={busy}
              onClick={() => handleFetch(["Basic"])}
            >
              Fetch {year} Basic
            </button>
            <button
              className="btn"
              disabled={busy}
              onClick={() => handleFetch(["Advanced"])}
            >
              Fetch {year} Advanced
            </button>
          </div>
          <div className="links-row">
            <span>Open in your browser:</span>
            <a href={srUrl(year, "Basic")} target="_blank" rel="noreferrer">
              {year} Basic Stats ↗
            </a>
            <a href={srUrl(year, "Advanced")} target="_blank" rel="noreferrer">
              {year} Advanced Stats ↗
            </a>
          </div>
        </div>

        <div className="card">
          <h2>2. Import Browser Export (HTML or CSV)</h2>
          <p className="muted">
            Save the page in your browser (<code>Ctrl+S</code>) or use{" "}
            <strong>Share &amp; Export → Get table as CSV</strong>, then drop files or paste here.
          </p>
          <label className="dropzone">
            <input
              type="file"
              accept=".csv,.html,.htm,.txt"
              multiple
              onChange={(e) => handleImportFiles(e.target.files)}
            />
            <span>Choose or drop {year}Basic / {year}Advanced (.csv or .html)</span>
          </label>
          <div className="paste-controls">
            <select value={pasteKind} onChange={(e) => setPasteKind(e.target.value)}>
              <option value="Basic">Basic ({year}Basic.csv)</option>
              <option value="Advanced">Advanced ({year}Advanced.csv)</option>
            </select>
            <button className="btn" disabled={busy} onClick={handleParsePaste}>
              Parse Pasted Data
            </button>
          </div>
          <textarea
            rows={4}
            value={pasteText}
            onChange={(e) => setPasteText(e.target.value)}
            placeholder="Or paste Sports-Reference CSV text or HTML here..."
          />
        </div>
      </section>

      <section className="card">
        <div className="section-head wrap">
          <div>
            <h2>Files in <code>data/</code></h2>
            <p className="muted small">
              {dataDir}
              {detectedSeasonYears.length > 0 &&
                ` · ${detectedSeasonYears.length} season(s) detected (${detectedSeasonYears[0]}–${detectedSeasonYears[detectedSeasonYears.length - 1]})`}
            </p>
          </div>
          <div className="button-row">
            <button
              className="btn btn-primary"
              disabled={busy || detectedSeasonYears.length === 0}
              onClick={() => handleCombineAll(false)}
            >
              Combine All Basic + Advanced → AllSchoolStats.csv
            </button>
            {hasHistoryFile && (
              <button
                className="btn"
                disabled={busy || detectedSeasonYears.length === 0}
                onClick={() => handleCombineAll(true)}
              >
                Combine with FUHistory → FUStats.csv
              </button>
            )}
            <button className="btn btn-sm" onClick={refreshDataFiles}>
              Refresh
            </button>
          </div>
        </div>
        {dataFiles.length === 0 ? (
          <p className="muted">No CSV files found in the data folder yet.</p>
        ) : (
          <div className="file-pills">
            {dataFiles.map((file) => (
              <button
                key={file.name}
                className={`file-pill ${activeKey === file.name ? "active" : ""}`}
                onClick={() => handleLoadExistingFile(file.name)}
              >
                <strong>{file.name}</strong>
                <span>{formatBytes(file.size)}</span>
              </button>
            ))}
          </div>
        )}
      </section>

      {activeDataset && (
        <section className="card">
          <div className="section-head wrap">
            <div>
              <h2>
                Preview: <code>{activeDataset.filename}</code>
              </h2>
              <p className="muted small">
                {activeDataset.rows.length.toLocaleString()} rows
                {activeDataset.ncaaCount > 0 && activeDataset.columns.includes("School")
                  ? ` · ${activeDataset.ncaaCount} NCAA tournament teams`
                  : ""}
                {" · "}
                {activeDataset.columns.length} columns · {activeDataset.source}
              </p>
            </div>
            <div className="button-row">
              {Object.keys(datasets).length > 1 && (
                <select value={activeKey} onChange={(e) => setActiveKey(e.target.value)}>
                  {Object.keys(datasets).map((k) => (
                    <option key={k} value={k}>
                      {k}
                    </option>
                  ))}
                </select>
              )}
              <button className="btn btn-primary" disabled={busy} onClick={handleSaveActive}>
                Save to data/{activeDataset.filename}
              </button>
              <button className="btn" onClick={handleDownloadActive}>
                Download CSV
              </button>
            </div>
          </div>

          <div className="table-toolbar">
            <input
              type="search"
              placeholder="Filter teams..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            {availablePreviewYears.length > 1 && (
              <select value={yearFilter} onChange={(e) => setYearFilter(e.target.value)}>
                <option value="ALL">All years ({availablePreviewYears.length})</option>
                {availablePreviewYears.map((yr) => (
                  <option key={yr} value={yr}>
                    {yr}
                  </option>
                ))}
              </select>
            )}
            {activeDataset.columns.includes("School") && (
              <label className="checkbox">
                <input
                  type="checkbox"
                  checked={ncaaOnly}
                  onChange={(e) => setNcaaOnly(e.target.checked)}
                />
                <span>NCAA teams only</span>
              </label>
            )}
            <select value={rowLimit} onChange={(e) => setRowLimit(Number(e.target.value))}>
              <option value={100}>Show 100 rows</option>
              <option value={200}>Show 200 rows</option>
              <option value={500}>Show 500 rows</option>
              <option value={0}>Show all rows</option>
            </select>
            <span className="muted small">
              Showing {displayedRows.length.toLocaleString()} of {visibleRows.length.toLocaleString()} matching rows
              {visibleRows.length !== activeDataset.rows.length
                ? ` (${activeDataset.rows.length.toLocaleString()} total)`
                : ""}
            </span>
          </div>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  {activeDataset.columns.map((col) => (
                    <th key={col} onClick={() => toggleSort(col)} title="Click to sort">
                      {col}
                      {sortConfig.col === col ? (sortConfig.dir === "asc" ? " ▲" : " ▼") : ""}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {displayedRows.map((row, idx) => (
                  <tr key={`${row.Year ?? ""}-${row.Game ?? ""}-${row.Rk ?? ""}-${row.School ?? ""}-${idx}`}>
                    {activeDataset.columns.map((col) => (
                      <td
                        key={col}
                        className={
                          col === "School" || col === "AFTeam" || col === "AUTeam"
                            ? "school-cell"
                            : "num-cell"
                        }
                      >
                        {row[col]}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
