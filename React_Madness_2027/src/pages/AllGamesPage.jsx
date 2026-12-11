import React, { useEffect, useMemo, useState } from "react";
import { parseHistoryCsv } from "../utils/bracketData.js";

const COLUMNS = [
  "Year",
  "Round",
  "Region",
  "Game",
  "AFSeed",
  "AFTeam",
  "AFScore",
  "AUSeed",
  "AUTeam",
  "AUScore",
];

export default function AllGamesPage() {
  const [games, setGames] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [teamQuery, setTeamQuery] = useState("");
  const [yearFilter, setYearFilter] = useState("ALL");
  const [pageSize, setPageSize] = useState(50);
  const [page, setPage] = useState(1);
  const [sortConfig, setSortConfig] = useState({ col: "Year", dir: "desc" });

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
        const parsed = parseHistoryCsv(json.csv).filter((g) => g.Year <= 2026);
        if (!cancelled) setGames(parsed);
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
    const yrs = new Set(games.map((g) => g.Year));
    return Array.from(yrs).sort((a, b) => b - a);
  }, [games]);

  const filtered = useMemo(() => {
    let rows = games;
    if (yearFilter !== "ALL") {
      rows = rows.filter((g) => String(g.Year) === String(yearFilter));
    }
    if (teamQuery.trim()) {
      const q = teamQuery.trim().toLowerCase();
      rows = rows.filter(
        (g) =>
          g.AFTeam.toLowerCase().includes(q) ||
          g.AUTeam.toLowerCase().includes(q)
      );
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
  }, [games, yearFilter, teamQuery, sortConfig]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / pageSize));
  const safePage = Math.min(page, totalPages);
  const pageRows = useMemo(() => {
    const start = (safePage - 1) * pageSize;
    return filtered.slice(start, start + pageSize);
  }, [filtered, safePage, pageSize]);

  function toggleSort(col) {
    setSortConfig((prev) =>
      prev.col === col
        ? { col, dir: prev.dir === "asc" ? "desc" : "asc" }
        : { col, dir: col === "Year" ? "desc" : "asc" }
    );
  }

  return (
    <div className="games-page">
      <h1>All Tournament Games Since 2008</h1>

      <div className="games-controls">
        <div className="control-group">
          <label htmlFor="games-team">Filter by team</label>
          <input
            id="games-team"
            type="search"
            placeholder="Any team"
            value={teamQuery}
            onChange={(e) => {
              setTeamQuery(e.target.value);
              setPage(1);
            }}
          />
        </div>
        <div className="control-group">
          <label htmlFor="games-year">Year</label>
          <select
            id="games-year"
            value={yearFilter}
            onChange={(e) => {
              setYearFilter(e.target.value);
              setPage(1);
            }}
          >
            <option value="ALL">All years ({availableYears.length})</option>
            {availableYears.map((y) => (
              <option key={y} value={y}>
                {y}
              </option>
            ))}
          </select>
        </div>
        <div className="control-group">
          <label htmlFor="games-size">Rows per page</label>
          <select
            id="games-size"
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
      </div>

      {loading && <p className="muted">Loading games...</p>}
      {error && <div className="error-msg">{error}</div>}

      {!loading && !error && (
        <>
          <div className="games-meta">
            <span className="muted small">
              Showing {pageRows.length} of {filtered.length.toLocaleString()} games (page {safePage} of {totalPages})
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

          <div className="games-table-wrap">
            <table>
              <thead>
                <tr>
                  {COLUMNS.map((col) => (
                    <th key={col} onClick={() => toggleSort(col)}>
                      {col}
                      {sortConfig.col === col ? (sortConfig.dir === "asc" ? " ▲" : " ▼") : ""}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {pageRows.length === 0 ? (
                  <tr>
                    <td colSpan={COLUMNS.length} className="muted">
                      No rows match the selected options.
                    </td>
                  </tr>
                ) : (
                  pageRows.map((g, idx) => {
                    const afWon = g.AFScore !== null && g.AUScore !== null && g.AFScore > g.AUScore;
                    const auWon = g.AFScore !== null && g.AUScore !== null && g.AUScore > g.AFScore;
                    return (
                      <tr key={`${g.Year}-${g.Game}-${idx}`}>
                        <td>{g.Year}</td>
                        <td>{g.Round}</td>
                        <td>{g.Region}</td>
                        <td>{g.Game}</td>
                        <td>{g.AFSeed}</td>
                        <td className={afWon ? "winner-cell" : ""}>{g.AFTeam}</td>
                        <td className="num-cell">{g.AFScore}</td>
                        <td>{g.AUSeed}</td>
                        <td className={auWon ? "winner-cell" : ""}>{g.AUTeam}</td>
                        <td className="num-cell">{g.AUScore}</td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
