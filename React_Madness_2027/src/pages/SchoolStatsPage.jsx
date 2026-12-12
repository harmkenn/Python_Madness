import React, { useEffect, useMemo, useState } from "react";
import {
  inferMetaFromFilename,
  parseCsvMatrix,
  parseInputAuto,
  toCsv,
} from "../utils/schoolStatsParser.js";

const MIN_YEAR = 2010;
const MAX_YEAR = 2027;
const YEARS = Array.from({ length: MAX_YEAR - MIN_YEAR + 1 }, (_, i) => MAX_YEAR - i); // 2027 down to 2010

function srUrl(year, kind) {
  const slug =
    kind === "OppAdvanced" ? "advanced-opponent-stats" : "advanced-school-stats";
  return `https://www.sports-reference.com/cbb/seasons/men/${year}-${slug}.html`;
}

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

export default function SchoolStatsPage() {
  const [year, setYear] = useState(2026);
  const [extractNcaa, setExtractNcaa] = useState(true);
  const [autoSave, setAutoSave] = useState(true);
  const [pasteKind, setPasteKind] = useState("OppAdvanced");
  const [pasteText, setPasteText] = useState("");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState(null);
  const [dataFiles, setDataFiles] = useState([]);
  const [dataDir, setDataDir] = useState("React_Madness_2027/data");
  const [datasets, setDatasets] = useState({});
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
      // Running outside Vite dev server; downloads still work.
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
      col: parsed.columns.includes("Year")
        ? "Year"
        : parsed.columns.includes("Rk")
          ? "Rk"
          : parsed.columns[0],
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

  function stepYear(delta) {
    setYear((prev) => Math.min(MAX_YEAR, Math.max(MIN_YEAR, prev + delta)));
  }

  async function handleFetch(kinds) {
    setBusy(true);
    setStatus({
      tone: "info",
      text: `Requesting ${year} ${kinds.join(" & ")} from Sports-Reference...`,
    });
    const warnings = [];
    const saved = [];

    try {
      for (let i = 0; i < kinds.length; i += 1) {
        const kind = kinds[i];
        if (i > 0) {
          setStatus({
            tone: "info",
            text: "Waiting 3 seconds to respect Sports-Reference rate limits...",
          });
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
        setStatus({
          tone: "warn",
          text: `Saved ${saved.join(", ")}. Issue: ${warnings.join(" | ")}`,
        });
      } else {
        setStatus({ tone: "warn", text: warnings.join(" | ") });
      }
    } catch (err) {
      setStatus({ tone: "error", text: err.message });
    } finally {
      setBusy(false);
    }
  }

  async function handleImportFiles(fileList, forcedKind = null) {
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
          const targetKind = forcedKind || guessed.kind || pasteKind;
          const parsed = parseInputAuto(text, targetKind, { extractNcaa });
          const finalKind = forcedKind || parsed.kind || targetKind;
          const filename = `${targetYear}${finalKind}.csv`;
          storeDataset(filename, parsed, {
            year: targetYear,
            kind: finalKind,
            source: `Imported ${file.name}`,
          });
          if (autoSave) {
            await saveCsvToDataFolder(filename, parsed.columns, parsed.rows);
            loaded.push(`${filename} (${parsed.rows.length} teams, saved)`);
          } else {
            loaded.push(`${filename} (${parsed.rows.length} teams)`);
          }
        } catch (err) {
          errors.push(`${file.name}: ${err.message}`);
        }
      }

      if (loaded.length && !errors.length) {
        setStatus({
          tone: "success",
          text: autoSave
            ? `Cleaned and saved ${loaded.join(", ")} to data/.`
            : `Parsed ${loaded.join(", ")}. Review below and click "Save to data/".`,
        });
      } else if (loaded.length) {
        setStatus({
          tone: "warn",
          text: `Processed ${loaded.join(", ")}. Errors: ${errors.join(" | ")}`,
        });
      } else {
        setStatus({ tone: "error", text: errors.join(" | ") });
      }
    } finally {
      setBusy(false);
    }
  }

  async function handleParsePaste() {
    if (!pasteText.trim()) {
      setStatus({
        tone: "warn",
        text: "Paste a Sports-Reference CSV export or page HTML first.",
      });
      return;
    }
    setBusy(true);
    try {
      const parsed = parseInputAuto(pasteText, pasteKind, { extractNcaa });
      const finalKind = pasteKind;
      const filename = `${year}${finalKind}.csv`;
      storeDataset(filename, parsed, {
        year,
        kind: finalKind,
        source: "Pasted text",
      });
      if (autoSave) {
        await saveCsvToDataFolder(filename, parsed.columns, parsed.rows);
        setPasteText("");
        setStatus({
          tone: "success",
          text: `Cleaned and saved ${filename} (${parsed.rows.length} teams) to data/.`,
        });
      } else {
        setStatus({
          tone: "success",
          text: `Parsed ${parsed.rows.length} teams for ${filename}. Click "Save to data/" to store it.`,
        });
      }
    } catch (err) {
      setStatus({ tone: "error", text: err.message });
    } finally {
      setBusy(false);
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
      if (/^\d{4}(Basic|Advanced|OppAdvanced)\.csv$/i.test(filename)) {
        parsed = parseInputAuto(json.content, guessed.kind || "Advanced", { extractNcaa });
      } else {
        const matrix = parseCsvMatrix(json.content);
        if (matrix.length < 2) throw new Error(`${filename} is empty.`);
        const columns = matrix[0].map((c) => c.trim());
        const rows = matrix.slice(1).map((r) => {
          const rec = {};
          columns.forEach((col, i) => {
            const val = String(r[i] ?? "").trim();
            const num = Number(val);
            rec[col] =
              val !== "" &&
              !Number.isNaN(num) &&
              !["School", "AFTeam", "AUTeam", "Region"].includes(col)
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
        ? "Combining all Advanced + OppAdvanced seasons with FUHistory.csv..."
        : "Combining all Advanced + OppAdvanced seasons into AllSchoolStats.csv...",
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

  const seasonCoverage = useMemo(() => {
    const map = new Map();
    for (const f of dataFiles) {
      const m = f.name.match(/^(\d{4})(Advanced|OppAdvanced)\.csv$/i);
      if (!m) continue;
      const yr = Number(m[1]);
      if (!map.has(yr)) map.set(yr, { year: yr, adv: false, opp: false });
      const entry = map.get(yr);
      if (m[2].toLowerCase() === "oppadvanced") entry.opp = true;
      else entry.adv = true;
    }
    return Array.from(map.values()).sort((a, b) => b.year - a.year);
  }, [dataFiles]);

  const hasHistoryFile = useMemo(
    () => dataFiles.some((f) => f.name.toLowerCase() === "fuhistory.csv"),
    [dataFiles]
  );

  const availablePreviewYears = useMemo(() => {
    if (!activeDataset || !activeDataset.columns.includes("Year")) return [];
    const yrs = new Set(
      activeDataset.rows.map((r) => r.Year).filter((v) => v !== "" && v !== undefined)
    );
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
    if (
      ncaaOnly &&
      (activeDataset.columns.includes("Made_NCAA") || activeDataset.columns.includes("School"))
    ) {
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
          <h1>Advanced School &amp; Opponent Stats Collector</h1>
          <p className="subtitle">
            Collect <strong>Advanced School Stats</strong> (offense) and{" "}
            <strong>Advanced Opponent Stats</strong> (defense → <code>DRtg</code> &amp;{" "}
            <code>Opp_*</code>), then combine all seasons into <code>AllSchoolStats.csv</code> with
            per-game PPG and <code>NetRtg</code>.
          </p>
        </div>
        <div className="year-box">
          <label htmlFor="season-year">Season</label>
          <div className="year-step-row">
            <button
              type="button"
              className="btn-step"
              disabled={year <= MIN_YEAR}
              onClick={() => stepYear(-1)}
              title="Previous season"
            >
              ‹
            </button>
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
            <button
              type="button"
              className="btn-step"
              disabled={year >= MAX_YEAR}
              onClick={() => stepYear(1)}
              title="Next season"
            >
              ›
            </button>
          </div>
          <label className="checkbox">
            <input
              type="checkbox"
              checked={extractNcaa}
              onChange={(e) => setExtractNcaa(e.target.checked)}
            />
            <span>Extract Made_NCAA &amp; strip &ldquo;NCAA&rdquo;</span>
          </label>
          <label className="checkbox">
            <input
              type="checkbox"
              checked={autoSave}
              onChange={(e) => setAutoSave(e.target.checked)}
            />
            <span>Auto-save to data/ on import or paste</span>
          </label>
        </div>
      </header>

      {status && <div className={`banner banner-${status.tone}`}>{status.text}</div>}

      <section className="grid">
        <div className="card">
          <h2>1. Open or Fetch ({year} Advanced Pair)</h2>
          <p className="muted">
            Open both Sports-Reference pages in your browser (or try a direct HTTP fetch). Opponent{" "}
            <code>ORtg</code> is automatically renamed to <code>DRtg</code> and opponent rates are
            prefixed <code>Opp_*</code>.
          </p>
          <div className="links-cards">
            <a className="sr-link-card" href={srUrl(year, "Advanced")} target="_blank" rel="noreferrer">
              <strong>{year} Advanced School Stats ↗</strong>
              <span>Offense · saves as {year}Advanced.csv</span>
            </a>
            <a className="sr-link-card" href={srUrl(year, "OppAdvanced")} target="_blank" rel="noreferrer">
              <strong>{year} Advanced Opponent Stats ↗</strong>
              <span>Defense (DRtg, Opp_*) · saves as {year}OppAdvanced.csv</span>
            </a>
          </div>
          <div className="button-row">
            <button
              className="btn btn-primary"
              disabled={busy}
              onClick={() => handleFetch(["Advanced", "OppAdvanced"])}
            >
              Try Fetch Both ({year})
            </button>
            <button className="btn" disabled={busy} onClick={() => handleFetch(["Advanced"])}>
              Fetch {year} Advanced
            </button>
            <button className="btn" disabled={busy} onClick={() => handleFetch(["OppAdvanced"])}>
              Fetch {year} OppAdvanced
            </button>
          </div>
        </div>

        <div className="card">
          <h2>2. Import Browser Export (HTML or CSV)</h2>
          <p className="muted">
            Use <strong>Share &amp; Export → Get table as CSV</strong> or save the page (
            <code>Ctrl+S</code>), then drop into the matching slot or paste below.
          </p>
          <div className="dropzone-pair">
            <label className="dropzone">
              <input
                type="file"
                accept=".csv,.html,.htm,.txt"
                multiple
                onChange={(e) => {
                  handleImportFiles(e.target.files, "Advanced");
                  e.target.value = "";
                }}
              />
              <strong>Import {year}Advanced</strong>
              <span className="muted small">Offense (.csv or .html)</span>
            </label>
            <label className="dropzone dropzone-opp">
              <input
                type="file"
                accept=".csv,.html,.htm,.txt"
                multiple
                onChange={(e) => {
                  handleImportFiles(e.target.files, "OppAdvanced");
                  e.target.value = "";
                }}
              />
              <strong>Import {year}OppAdvanced</strong>
              <span className="muted small">Defense (.csv or .html)</span>
            </label>
          </div>
          <div className="paste-controls">
            <select value={pasteKind} onChange={(e) => setPasteKind(e.target.value)}>
              <option value="Advanced">Advanced ({year}Advanced.csv)</option>
              <option value="OppAdvanced">OppAdvanced ({year}OppAdvanced.csv)</option>
            </select>
            <button className="btn btn-primary" disabled={busy} onClick={handleParsePaste}>
              {autoSave ? `Parse & Save ${year}${pasteKind}.csv` : "Parse Pasted Data"}
            </button>
          </div>
          <textarea
            rows={4}
            value={pasteText}
            onChange={(e) => setPasteText(e.target.value)}
            placeholder={`Paste Sports-Reference ${year} ${pasteKind} CSV text or HTML here...`}
          />
        </div>
      </section>

      <section className="card">
        <div className="section-head wrap">
          <div>
            <h2>
              Collected Seasons &amp; Combine (<code>data/</code>)
            </h2>
            <p className="muted small">
              {dataDir}
              {seasonCoverage.length > 0 &&
                ` · ${seasonCoverage.filter((s) => s.adv && s.opp).length}/${seasonCoverage.length} seasons have both Advanced + OppAdvanced`}
            </p>
          </div>
          <div className="button-row">
            <button
              className="btn btn-primary"
              disabled={busy || seasonCoverage.length === 0}
              onClick={() => handleCombineAll(false)}
            >
              Combine Advanced + OppAdvanced → AllSchoolStats.csv
            </button>
            {hasHistoryFile && (
              <button
                className="btn"
                disabled={busy || seasonCoverage.length === 0}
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

        {seasonCoverage.length > 0 && (
          <div className="coverage-row">
            {seasonCoverage.map((s) => (
              <button
                key={s.year}
                type="button"
                className={`coverage-chip ${s.adv && s.opp ? "complete" : "partial"}`}
                onClick={() => {
                  setYear(s.year);
                  setPasteKind(s.opp ? "Advanced" : "OppAdvanced");
                }}
                title="Click to select this season above"
              >
                <strong>{s.year}</strong>
                <span>Adv {s.adv ? "✓" : "—"}</span>
                <span>Opp {s.opp ? "✓" : "—"}</span>
              </button>
            ))}
          </div>
        )}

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
              Showing {displayedRows.length.toLocaleString()} of{" "}
              {visibleRows.length.toLocaleString()} matching rows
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
                  <tr
                    key={`${row.Year ?? ""}-${row.Game ?? ""}-${row.Rk ?? ""}-${row.School ?? ""}-${idx}`}
                  >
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
