import React, { useEffect, useMemo, useState } from "react";
import { computeSeedHistory, parseHistoryCsv } from "../utils/bracketData.js";
import { toCsv } from "../utils/schoolStatsParser.js";

const STAGE_COLS = [
  { key: "r1", label: "Round of 64", short: "R64", heat: false },
  { key: "r2", label: "Round of 32", short: "R32", heat: true },
  { key: "r3", label: "Sweet 16", short: "S16", heat: true },
  { key: "r4", label: "Elite Eight", short: "E8", heat: true },
  { key: "r5", label: "Final Four", short: "F4", heat: true },
  { key: "r6", label: "Title Game", short: "Final", heat: true },
  { key: "champ", label: "Champion", short: "W", heat: true },
];

function pct(count, base) {
  if (!base) return 0;
  return (count / base) * 100;
}

function heatStyle(count, base, enabled) {
  if (!enabled || !base || !count) return undefined;
  const ratio = Math.min(1, count / base);
  const alpha = 0.08 + ratio * 0.42;
  return { backgroundColor: `rgba(31, 94, 255, ${alpha.toFixed(3)})` };
}

export default function SeedHistoryPage() {
  const [games, setGames] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [startYear, setStartYear] = useState(2008);
  const [endYear, setEndYear] = useState(2026);
  const [displayMode, setDisplayMode] = useState("both"); // "counts" | "pct" | "both"
  const [sortConfig, setSortConfig] = useState({ col: "seed", dir: "asc" });

  useEffect(() => {
    let cancelled = false;
    async function load() {
      setLoading(true);
      setError("");
      try {
        const resp = await fetch("/api/history");
        const json = await resp.json();
        if (!resp.ok || !json.ok) {
          throw new Error(json.error || "Could not load FUHistory.csv");
        }
        const parsed = parseHistoryCsv(json.csv);
        const yrs = Array.from(new Set(parsed.filter((g) => g.Game >= 1).map((g) => g.Year))).sort(
          (a, b) => a - b
        );
        if (!cancelled) {
          setGames(parsed);
          if (yrs.length) {
            setStartYear(yrs[0]);
            setEndYear(yrs[yrs.length - 1]);
          }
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

  const allYears = useMemo(() => {
    return Array.from(new Set(games.filter((g) => g.Game >= 1).map((g) => g.Year))).sort(
      (a, b) => a - b
    );
  }, [games]);

  const summary = useMemo(
    () => computeSeedHistory(games, { startYear, endYear }),
    [games, startYear, endYear]
  );

  const sortedRows = useMemo(() => {
    const { col, dir } = sortConfig;
    const mult = dir === "asc" ? 1 : -1;
    return [...summary.rows].sort((a, b) => (a[col] - b[col]) * mult);
  }, [summary.rows, sortConfig]);

  function toggleSort(col) {
    setSortConfig((prev) =>
      prev.col === col
        ? { col, dir: prev.dir === "asc" ? "desc" : "asc" }
        : { col, dir: col === "seed" ? "asc" : "desc" }
    );
  }

  function handleDownloadCsv() {
    const cols = ["Seed", "R64", "R32", "Sweet16", "Elite8", "FinalFour", "TitleGame", "Champion", "ExpWins"];
    const rows = summary.rows.map((r) => ({
      Seed: r.seed,
      R64: r.r1,
      R32: r.r2,
      Sweet16: r.r3,
      Elite8: r.r4,
      FinalFour: r.r5,
      TitleGame: r.r6,
      Champion: r.champ,
      ExpWins: Number(r.expWins.toFixed(4)),
    }));
    const csv = toCsv(cols, rows);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `SeedHistory_${startYear}_${endYear}.csv`;
    link.click();
    URL.revokeObjectURL(link.href);
  }

  function formatCell(row, key) {
    const val = row[key];
    if (key === "r1" || displayMode === "counts") {
      return <span>{val}</span>;
    }
    const p = pct(val, row.r1).toFixed(1);
    if (displayMode === "pct") {
      return <span>{p}%</span>;
    }
    return (
      <span className="cell-stack">
        <strong>{val}</strong>
        <small>{p}%</small>
      </span>
    );
  }

  const totalChamps = summary.rows.reduce((s, r) => s + r.champ, 0);

  return (
    <div className="seed-page">
      <div className="seed-header">
        <div>
          <h1>
            Seed Success History ({startYear}–{endYear})
          </h1>
          <p className="muted">
            How often and how far each NCAA Tournament seed advances across{" "}
            <strong>{summary.years.length}</strong> tournaments ({summary.gameCount.toLocaleString()}{" "}
            games, {totalChamps} champions).
          </p>
        </div>
        <button
          type="button"
          className="btn-export"
          disabled={loading || summary.years.length === 0}
          onClick={handleDownloadCsv}
        >
          Download CSV
        </button>
      </div>

      <div className="seed-controls">
        <div className="control-group">
          <label htmlFor="seed-start">From year</label>
          <select
            id="seed-start"
            value={startYear}
            onChange={(e) => {
              const v = Number(e.target.value);
              setStartYear(v);
              if (v > endYear) setEndYear(v);
            }}
          >
            {allYears.map((y) => (
              <option key={y} value={y}>
                {y}
              </option>
            ))}
          </select>
        </div>
        <div className="control-group">
          <label htmlFor="seed-end">To year</label>
          <select
            id="seed-end"
            value={endYear}
            onChange={(e) => {
              const v = Number(e.target.value);
              setEndYear(v);
              if (v < startYear) setStartYear(v);
            }}
          >
            {allYears.map((y) => (
              <option key={y} value={y}>
                {y}
              </option>
            ))}
          </select>
        </div>
        <div className="control-group">
          <label>Display</label>
          <div className="segmented" role="group" aria-label="Display mode">
            {[
              ["both", "Count + %"],
              ["counts", "Counts"],
              ["pct", "Percentages"],
            ].map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                className={displayMode === mode ? "active" : ""}
                onClick={() => setDisplayMode(mode)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {loading && <p className="muted">Loading tournament history...</p>}
      {error && <div className="error-msg">{error}</div>}

      {!loading && !error && (
        <div className="seed-table-wrap">
          <table>
            <thead>
              <tr>
                <th onClick={() => toggleSort("seed")} title="Click to sort">
                  Seed
                  {sortConfig.col === "seed" ? (sortConfig.dir === "asc" ? " ▲" : " ▼") : ""}
                </th>
                {STAGE_COLS.map((c) => (
                  <th key={c.key} onClick={() => toggleSort(c.key)} title="Click to sort">
                    {c.label}
                    {sortConfig.col === c.key ? (sortConfig.dir === "asc" ? " ▲" : " ▼") : ""}
                  </th>
                ))}
                <th onClick={() => toggleSort("expWins")} title="Average tournament wins per team">
                  Exp Wins
                  {sortConfig.col === "expWins" ? (sortConfig.dir === "asc" ? " ▲" : " ▼") : ""}
                </th>
              </tr>
            </thead>
            <tbody>
              {sortedRows.map((row) => (
                <tr key={row.seed}>
                  <td className="seed-badge-cell">#{row.seed}</td>
                  {STAGE_COLS.map((c) => (
                    <td
                      key={c.key}
                      className="num-cell"
                      style={heatStyle(row[c.key], row.r1, c.heat)}
                    >
                      {formatCell(row, c.key)}
                    </td>
                  ))}
                  <td className="num-cell exp-wins-cell">{row.expWins.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
