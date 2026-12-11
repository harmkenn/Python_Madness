import React, { useEffect, useMemo, useState } from "react";
import { parseCsvMatrix, toCsv } from "../utils/schoolStatsParser.js";
import { applyColumnFilters } from "../utils/tableFilter.js";

const COLUMN_PRESETS = {
  overview: {
    label: "Overview",
    cols: [
      "Year", "School", "Made_NCAA", "G", "W", "L", "W-L%",
      "SRS", "SOS", "Tm.", "Opp.", "Pace", "ORtg", "DRtg", "NetRtg", "eFG%", "Opp_eFG%", "TS%",
    ],
  },
  basic: {
    label: "Offense",
    cols: [
      "Year", "School", "Made_NCAA", "G", "W", "L", "Tm.", "Pace", "ORtg",
      "eFG%", "TS%", "FTr", "3PAr", "TOV%", "ORB%", "TRB%", "AST%", "FT/FGA",
    ],
  },
  advanced: {
    label: "Defense",
    cols: [
      "Year", "School", "Made_NCAA", "G", "W", "L", "Opp.", "Pace", "DRtg", "NetRtg",
      "Opp_eFG%", "Opp_TS%", "Opp_FTr", "Opp_3PAr", "Opp_TOV%", "Opp_ORB%", "Opp_TRB%",
      "Opp_AST%", "STL%", "BLK%", "Opp_FT/FGA",
    ],
  },
  all: {
    label: "All Columns",
    cols: null, // means all columns in file
  },
};

export default function TeamStatsPage() {
  const [allColumns, setAllColumns] = useState([]);
  const [rows, setRows] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const [preset, setPreset] = useState("overview");
  const [visibleCols, setVisibleCols] = useState([]);
  const [showColPicker, setShowColPicker] = useState(false);

  const [yearFilter, setYearFilter] = useState("ALL");
  const [ncaaOnly, setNcaaOnly] = useState(false);
  const [columnFilters, setColumnFilters] = useState({});
  const [sortConfig, setSortConfig] = useState({ col: "SRS", dir: "desc" });
  const [pageSize, setPageSize] = useState(50);
  const [page, setPage] = useState(1);

  useEffect(() => {
    let cancelled = false;
    async function load() {
      setLoading(true);
      setError("");
      try {
        const resp = await fetch("/api/school-stats");
        const json = await resp.json();
        if (!resp.ok || !json.ok || !json.csv) {
          throw new Error(
            "AllSchoolStats.csv was not found in data/. Open Update Data and click 'Combine All Basic + Advanced' first."
          );
        }
        const matrix = parseCsvMatrix(json.csv);
        if (matrix.length < 2) throw new Error("AllSchoolStats.csv is empty.");

        const cols = matrix[0].map((c) => c.trim());
        const parsed = matrix.slice(1).map((r) => {
          const rec = {};
          cols.forEach((col, i) => {
            const val = String(r[i] ?? "").trim();
            if (col === "School" || val === "") {
              rec[col] = val;
            } else {
              const num = Number(val);
              rec[col] = Number.isNaN(num) ? val : num;
            }
          });
          return rec;
        });

        if (!cancelled) {
          setAllColumns(cols);
          setRows(parsed);
          const defaultCols = COLUMN_PRESETS.overview.cols.filter((c) => cols.includes(c));
          setVisibleCols(defaultCols.length ? defaultCols : cols);
          const maxYear = Math.max(...parsed.map((r) => Number(r.Year)).filter(Number.isFinite));
          if (Number.isFinite(maxYear)) setYearFilter(String(maxYear));
        }
      } catch (err) {
        if (!cancelled) setError(err.message);
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    load();
    return () => {
      cancelled = true;
    };
  }, []);

  const availableYears = useMemo(() => {
    const yrs = new Set(rows.map((r) => r.Year).filter((v) => v !== "" && v !== undefined));
    return Array.from(yrs).sort((a, b) => Number(b) - Number(a));
  }, [rows]);

  const activeFilterCount = useMemo(
    () => Object.values(columnFilters).filter((v) => String(v || "").trim() !== "").length,
    [columnFilters]
  );

  const filteredRows = useMemo(() => {
    let list = rows;
    if (yearFilter !== "ALL") {
      list = list.filter((r) => String(r.Year) === String(yearFilter));
    }
    if (ncaaOnly) {
      list = list.filter((r) => r.Made_NCAA === 1);
    }
    list = applyColumnFilters(list, columnFilters);

    if (sortConfig.col) {
      const { col, dir } = sortConfig;
      const mult = dir === "asc" ? 1 : -1;
      list = [...list].sort((a, b) => {
        const av = a[col];
        const bv = b[col];
        const aEmpty = av === "" || av === null || av === undefined;
        const bEmpty = bv === "" || bv === null || bv === undefined;
        if (aEmpty && bEmpty) return 0;
        if (aEmpty) return 1;
        if (bEmpty) return -1;
        if (typeof av === "number" && typeof bv === "number") return (av - bv) * mult;
        return String(av).localeCompare(String(bv)) * mult;
      });
    }
    return list;
  }, [rows, yearFilter, ncaaOnly, columnFilters, sortConfig]);

  const totalPages = Math.max(1, Math.ceil(filteredRows.length / pageSize));
  const safePage = Math.min(page, totalPages);
  const pageRows = useMemo(() => {
    const start = (safePage - 1) * pageSize;
    return filteredRows.slice(start, start + pageSize);
  }, [filteredRows, safePage, pageSize]);

  function applyPreset(key) {
    setPreset(key);
    const spec = COLUMN_PRESETS[key];
    if (!spec || !spec.cols) {
      setVisibleCols(allColumns);
    } else {
      setVisibleCols(spec.cols.filter((c) => allColumns.includes(c)));
    }
  }

  function toggleColumn(col) {
    setPreset("custom");
    setVisibleCols((prev) => {
      if (prev.includes(col)) {
        if (prev.length === 1) return prev;
        return prev.filter((c) => c !== col);
      }
      return allColumns.filter((c) => c === col || prev.includes(c));
    });
  }

  function setColFilter(col, value) {
    setColumnFilters((prev) => ({ ...prev, [col]: value }));
    setPage(1);
  }

  function clearAllFilters() {
    setColumnFilters({});
    setYearFilter("ALL");
    setNcaaOnly(false);
    setPage(1);
  }

  function toggleSort(col) {
    setSortConfig((prev) =>
      prev.col === col
        ? { col, dir: prev.dir === "asc" ? "desc" : "asc" }
        : { col, dir: col === "School" || col === "Rk" ? "asc" : "desc" }
    );
  }

  function handleDownloadCsv() {
    const csv = toCsv(visibleCols, filteredRows);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `TeamStats_${yearFilter === "ALL" ? "AllYears" : yearFilter}.csv`;
    link.click();
    URL.revokeObjectURL(link.href);
  }

  return (
    <div className="stats-page">
      <div className="stats-header">
        <div>
          <h1>Team Stats Explorer</h1>
          <p className="muted">
            Per-game Basic &amp; Advanced school stats from <code>AllSchoolStats.csv</code>. Filter
            any column directly below its header using text or numeric expressions like{" "}
            <code>&gt; 20</code>, <code>&lt;= 68</code>, <code>= 1</code>, or <code>70..85</code>.
          </p>
        </div>
        <div className="stats-header-actions">
          <button
            type="button"
            className="btn-secondary"
            onClick={() => setShowColPicker((s) => !s)}
          >
            {showColPicker ? "Hide Columns" : `Columns (${visibleCols.length}/${allColumns.length})`}
          </button>
          <button
            type="button"
            className="btn-secondary"
            disabled={loading || filteredRows.length === 0}
            onClick={handleDownloadCsv}
          >
            Export Filtered CSV
          </button>
        </div>
      </div>

      <div className="stats-toolbar">
        <div className="control-group">
          <label htmlFor="stats-year">Season</label>
          <select
            id="stats-year"
            value={yearFilter}
            onChange={(e) => {
              setYearFilter(e.target.value);
              setPage(1);
            }}
          >
            <option value="ALL">All seasons ({availableYears.length})</option>
            {availableYears.map((y) => (
              <option key={y} value={String(y)}>
                {y}
              </option>
            ))}
          </select>
        </div>

        <div className="control-group">
          <label>Column view</label>
          <div className="segmented" role="group" aria-label="Column presets">
            {Object.entries(COLUMN_PRESETS).map(([key, cfg]) => (
              <button
                key={key}
                type="button"
                className={preset === key ? "active" : ""}
                onClick={() => applyPreset(key)}
              >
                {cfg.label}
              </button>
            ))}
          </div>
        </div>

        <label className="stats-checkbox">
          <input
            type="checkbox"
            checked={ncaaOnly}
            onChange={(e) => {
              setNcaaOnly(e.target.checked);
              setPage(1);
            }}
          />
          <span>NCAA teams only</span>
        </label>

        <div className="control-group">
          <label htmlFor="stats-size">Rows</label>
          <select
            id="stats-size"
            value={pageSize}
            onChange={(e) => {
              setPageSize(Number(e.target.value));
              setPage(1);
            }}
          >
            <option value={25}>25</option>
            <option value={50}>50</option>
            <option value={100}>100</option>
            <option value={250}>250</option>
          </select>
        </div>

        {(activeFilterCount > 0 || ncaaOnly || yearFilter !== "ALL") && (
          <button type="button" className="btn-clear" onClick={clearAllFilters}>
            Clear filters{activeFilterCount > 0 ? ` (${activeFilterCount})` : ""}
          </button>
        )}
      </div>

      {showColPicker && allColumns.length > 0 && (
        <div className="col-picker">
          {allColumns.map((col) => (
            <label key={col} className="col-chip">
              <input
                type="checkbox"
                checked={visibleCols.includes(col)}
                onChange={() => toggleColumn(col)}
              />
              <span>{col}</span>
            </label>
          ))}
        </div>
      )}

      {loading && <p className="muted">Loading team stats...</p>}
      {error && <div className="error-msg">{error}</div>}

      {!loading && !error && (
        <>
          <div className="stats-meta">
            <span className="muted small">
              Showing {pageRows.length} of {filteredRows.length.toLocaleString()} matching teams
              {filteredRows.length !== rows.length ? ` (${rows.length.toLocaleString()} total)` : ""}
              {" · "}Page {safePage} of {totalPages}
            </span>
            <div className="pager">
              <button
                type="button"
                className="btn-sm"
                disabled={safePage <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
              >
                Prev
              </button>
              <button
                type="button"
                className="btn-sm"
                disabled={safePage >= totalPages}
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              >
                Next
              </button>
            </div>
          </div>

          <div className="stats-table-wrap">
            <table>
              <thead>
                <tr className="header-row">
                  {visibleCols.map((col) => (
                    <th
                      key={col}
                      className={col === "School" ? "school-col" : ""}
                      onClick={() => toggleSort(col)}
                      title="Click to sort"
                    >
                      {col}
                      {sortConfig.col === col ? (sortConfig.dir === "asc" ? " ▲" : " ▼") : ""}
                    </th>
                  ))}
                </tr>
                <tr className="filter-row">
                  {visibleCols.map((col) => (
                    <th key={col} className={col === "School" ? "school-col" : ""}>
                      <input
                        type="text"
                        className={`col-filter-input ${
                          columnFilters[col]?.trim() ? "has-value" : ""
                        }`}
                        value={columnFilters[col] || ""}
                        onChange={(e) => setColFilter(col, e.target.value)}
                        placeholder={col === "School" ? "filter..." : "e.g. >10"}
                        aria-label={`Filter ${col}`}
                      />
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {pageRows.length === 0 ? (
                  <tr>
                    <td colSpan={visibleCols.length} className="muted">
                      No teams match the active column filters.
                    </td>
                  </tr>
                ) : (
                  pageRows.map((row, idx) => (
                    <tr key={`${row.Year}-${row.School}-${idx}`}>
                      {visibleCols.map((col) => (
                        <td
                          key={col}
                          className={col === "School" ? "school-cell" : "num-cell"}
                        >
                          {row[col]}
                        </td>
                      ))}
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
