import React, { useEffect, useMemo, useState } from "react";
import {
  REGIONS,
  ROUND_NAMES,
  getRegionRounds,
  parseHistoryCsv,
  parseSchoolStatsIndex,
} from "../utils/bracketData.js";
import { parseCsvMatrix, toCsv } from "../utils/schoolStatsParser.js";
import { MODEL_MODES, predictTournamentBracket } from "../utils/ridgePredictor.js";

const ALPHA_STOPS = [0.1, 1, 10, 50, 100, 250];
const ROUND_SHORT = {
  1: "R64",
  2: "R32",
  3: "Sweet 16",
  4: "Elite 8",
  5: "Final Four",
  6: "Title",
};

function PredTeamLine({ seed, team, score, isWinner, correct, compact }) {
  const stateCls = isWinner ? (correct ? "pick-right" : "pick-wrong") : "";
  return (
    <div className={`pred-team-line ${compact ? "compact" : ""} ${stateCls}`}>
      <span className="seed">{seed}</span>
      <span className="team-name" title={team}>
        {team}
      </span>
      <span className="score">{score.toFixed(1)}</span>
    </div>
  );
}

function PredGameCard({ game, compact = false, showProb = false }) {
  const fWon = game.PWTeam === game.PFTeam;
  const title = game.ActualWinner
    ? `Game ${game.Game} · Pick: ${game.PWTeam} (${game.WinProb.toFixed(1)}%) · Actual: ${game.ActualMatchup} (+${game.ESPN_Score} pts)`
    : `Game ${game.Game} · Pick: ${game.PWTeam} (${game.WinProb.toFixed(1)}%)`;

  return (
    <div className={`pred-game-card ${game.Correct ? "card-right" : "card-wrong"}`} title={title}>
      <PredTeamLine
        seed={game.PFSeed}
        team={game.PFTeam}
        score={game.PFScore}
        isWinner={fWon}
        correct={game.Correct}
        compact={compact}
      />
      <div className="divider" />
      <PredTeamLine
        seed={game.PUSeed}
        team={game.PUTeam}
        score={game.PUScore}
        isWinner={!fWon}
        correct={game.Correct}
        compact={compact}
      />
      {showProb && (
        <div className="prob-strip">
          Win prob: <strong>{game.WinProb.toFixed(1)}%</strong>
        </div>
      )}
    </div>
  );
}

function PredictedRegion({ byGame, region }) {
  const rounds = getRegionRounds(byGame, region);
  return (
    <section className="region-box">
      <h3 className={`region-title ${region.mirrored ? "mirrored" : ""}`}>{region.name}</h3>
      <div className={`region-rounds ${region.mirrored ? "mirrored" : ""}`}>
        {rounds.map(({ roundNo, label, games }) => (
          <div className="round-col" key={roundNo}>
            <div className={`round-label ${region.mirrored ? "mirrored" : ""}`}>{label}</div>
            <div
              className="round-games"
              style={{
                height: games.length ? "440px" : "0px",
                gridTemplateRows: `repeat(${Math.max(1, games.length)}, minmax(0, 1fr))`,
              }}
            >
              {games.map((g) => (
                <PredGameCard key={g.Game} game={g} compact />
              ))}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

export default function PredictBracketPage() {
  const [games, setGames] = useState([]);
  const [allStatsColumns, setAllStatsColumns] = useState([]);
  const [statsIndex, setStatsIndex] = useState(() => new Map());
  const [statsYears, setStatsYears] = useState([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState("");

  const [modelMode, setModelMode] = useState("ensemble");
  const [targetYear, setTargetYear] = useState(2026);
  const [trainStartYear, setTrainStartYear] = useState(2021);
  const [trainEndYear, setTrainEndYear] = useState(2025);
  const [alphaIdx, setAlphaIdx] = useState(2); // 10
  const [excludeRecordCols, setExcludeRecordCols] = useState(false);
  const [activeTab, setActiveTab] = useState("bracket"); // "bracket" | "table" | "drivers"
  const [roundFilter, setRoundFilter] = useState("ALL");

  useEffect(() => {
    let cancelled = false;
    async function load() {
      setLoading(true);
      setLoadError("");
      try {
        const [histResp, statsResp] = await Promise.all([
          fetch("/api/history"),
          fetch("/api/school-stats"),
        ]);
        const histJson = await histResp.json();
        const statsJson = await statsResp.json();
        if (!histResp.ok || !histJson.ok) {
          throw new Error(histJson.error || "Could not load FUHistory.csv");
        }
        if (!statsResp.ok || !statsJson.ok || !statsJson.csv) {
          throw new Error(
            "AllSchoolStats.csv was not found. Open Update Data and combine your Advanced + OppAdvanced files first."
          );
        }

        const parsedGames = parseHistoryCsv(histJson.csv);
        const matrix = parseCsvMatrix(statsJson.csv);
        const cols = matrix[0].map((c) => c.trim());
        const idx = parseSchoolStatsIndex(statsJson.csv);

        const yrs = Array.from(
          new Set(
            matrix
              .slice(1)
              .map((r) => Number(r[0]))
              .filter(Number.isFinite)
          )
        ).sort((a, b) => a - b);

        if (!cancelled) {
          setGames(parsedGames);
          setAllStatsColumns(cols);
          setStatsIndex(idx);
          setStatsYears(yrs);
          if (yrs.length >= 2) {
            const maxY = yrs[yrs.length - 1];
            const minY = yrs[0];
            setTargetYear(maxY);
            setTrainStartYear(minY);
            setTrainEndYear(yrs[yrs.length - 2]);
          }
        }
      } catch (err) {
        if (!cancelled) setLoadError(err.message);
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    load();
    return () => {
      cancelled = true;
    };
  }, []);

  const alpha = ALPHA_STOPS[alphaIdx] ?? 10;

  const prediction = useMemo(() => {
    if (loading || loadError || games.length === 0 || allStatsColumns.length === 0) {
      return { result: null, error: "" };
    }
    try {
      const result = predictTournamentBracket({
        games,
        allStatsColumns,
        statsIndex,
        targetYear,
        trainStartYear,
        trainEndYear,
        alpha,
        excludeRecordCols,
        modelMode,
      });
      return { result, error: "" };
    } catch (err) {
      return { result: null, error: err.message };
    }
  }, [
    loading,
    loadError,
    games,
    allStatsColumns,
    statsIndex,
    targetYear,
    trainStartYear,
    trainEndYear,
    alpha,
    excludeRecordCols,
    modelMode,
  ]);

  const result = prediction.result;

  const byGame = useMemo(() => {
    const m = new Map();
    if (result) {
      for (const g of result.bracket) m.set(g.Game, g);
    }
    return m;
  }, [result]);

  const tableRows = useMemo(() => {
    if (!result) return [];
    if (roundFilter === "ALL") return result.bracket;
    return result.bracket.filter((g) => String(g.Round) === String(roundFilter));
  }, [result, roundFilter]);

  function handleTargetYearChange(newYear) {
    setTargetYear(newYear);
    const priorYears = statsYears.filter((y) => y < newYear);
    if (priorYears.length > 0) {
      setTrainStartYear(priorYears[0]);
      setTrainEndYear(priorYears[priorYears.length - 1]);
    }
  }

  function handleDownloadCsv() {
    if (!result) return;
    const cols = [
      "Year",
      "Round",
      "Game",
      "PFSeed",
      "PFTeam",
      "PFScore",
      "PUSeed",
      "PUTeam",
      "PUScore",
      "PWSeed",
      "PWTeam",
      "WinProb",
      "ActualWinner",
      "Correct",
      "ESPN_Score",
    ];
    const csv = toCsv(cols, result.bracket);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `PredictedBracket_${result.targetYear}_${result.modelMode}_a${result.alpha}.csv`;
    link.click();
    URL.revokeObjectURL(link.href);
  }

  const [nw, sw, ne, se] = REGIONS;
  const semi1 = byGame.get(61);
  const semi2 = byGame.get(62);
  const finalGame = byGame.get(63);

  const predictableYears = statsYears.slice(1);
  const trainYearOptions = statsYears.filter((y) => y < targetYear);
  const isSymmetric = modelMode !== "ridge_scores";

  return (
    <div className="predict-page">
      <div className="predict-header">
        <div>
          <h1>Tournament Bracket Predictor</h1>
          <p className="muted">
            Symmetric difference features (<code>ΔStat = Team A − Team B</code>) with 2× symmetry
            augmentation, <code>DRtg</code>/<code>NetRtg</code>, L2 Logistic Regression, and Ridge
            Regression trained chronologically on <code>AllSchoolStats.csv</code>.
          </p>
        </div>
        <button
          type="button"
          className="btn-secondary"
          disabled={!result}
          onClick={handleDownloadCsv}
        >
          Export Prediction CSV
        </button>
      </div>

      <section className="predict-controls">
        <div className="control-group">
          <label htmlFor="pred-model">Model</label>
          <select
            id="pred-model"
            value={modelMode}
            onChange={(e) => setModelMode(e.target.value)}
          >
            {MODEL_MODES.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="pred-target">Predict year</label>
          <select
            id="pred-target"
            value={targetYear}
            onChange={(e) => handleTargetYearChange(Number(e.target.value))}
          >
            {(predictableYears.length ? predictableYears : [2026]).map((y) => (
              <option key={y} value={y}>
                {y}
              </option>
            ))}
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="pred-train-start">Train from</label>
          <select
            id="pred-train-start"
            value={trainStartYear}
            onChange={(e) => {
              const v = Number(e.target.value);
              setTrainStartYear(v);
              if (v > trainEndYear) setTrainEndYear(v);
            }}
          >
            {trainYearOptions.map((y) => (
              <option key={y} value={y}>
                {y}
              </option>
            ))}
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="pred-train-end">Train to</label>
          <select
            id="pred-train-end"
            value={trainEndYear}
            onChange={(e) => {
              const v = Number(e.target.value);
              setTrainEndYear(v);
              if (v < trainStartYear) setTrainStartYear(v);
            }}
          >
            {trainYearOptions.map((y) => (
              <option key={y} value={y}>
                {y}
              </option>
            ))}
          </select>
        </div>

        <div className="control-group slider-group">
          <label htmlFor="pred-alpha">
            L2 penalty (alpha): <strong>{alpha}</strong>
          </label>
          <input
            id="pred-alpha"
            type="range"
            min={0}
            max={ALPHA_STOPS.length - 1}
            step={1}
            value={alphaIdx}
            onChange={(e) => setAlphaIdx(Number(e.target.value))}
          />
          <div className="alpha-ticks">
            {ALPHA_STOPS.map((a) => (
              <span key={a}>{a}</span>
            ))}
          </div>
        </div>

        <label className="predict-checkbox">
          <input
            type="checkbox"
            checked={excludeRecordCols}
            onChange={(e) => setExcludeRecordCols(e.target.checked)}
          />
          <span>Exclude record columns (G, W, L, W-L%)</span>
        </label>
      </section>

      {loading && <p className="muted">Loading stats and tournament history...</p>}
      {loadError && <div className="error-msg">{loadError}</div>}
      {prediction.error && <div className="error-msg">{prediction.error}</div>}

      {result && (
        <>
          <section className="kpi-grid">
            <div className="kpi-card">
              <span className="kpi-label">ESPN Bracket Score</span>
              <strong className="kpi-value">
                {result.totalEspn.toLocaleString()} <small>/ 1,920</small>
              </strong>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Games Correct</span>
              <strong className="kpi-value">
                {result.totalCorrect} / {result.totalGames}{" "}
                <small>({((result.totalCorrect / result.totalGames) * 100).toFixed(1)}%)</small>
              </strong>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Predicted Champion</span>
              <strong className="kpi-value">
                #{result.predictedChampion?.seed} {result.predictedChampion?.team}
              </strong>
              {result.actualChampion && (
                <span className="kpi-sub">
                  Actual: {result.actualChampion}
                  {finalGame ? ` · Title win prob ${finalGame.WinProb.toFixed(1)}%` : ""}
                </span>
              )}
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Training Data</span>
              <strong className="kpi-value">
                {result.trainYears[0]}–{result.trainYears[result.trainYears.length - 1]}
              </strong>
              <span className="kpi-sub">
                {result.trainGameCount} games
                {isSymmetric ? ` (${result.effectiveTrainRows} symmetric rows)` : ""} ·{" "}
                {result.featureCount} {isSymmetric ? "Δ features" : "features"}
              </span>
            </div>
          </section>

          <section className="round-strip">
            {[1, 2, 3, 4, 5, 6].map((r) => {
              const info = result.roundSummary[r] || { games: 0, correct: 0, points: 0 };
              return (
                <div className="round-pill" key={r}>
                  <span className="round-pill-name">{ROUND_SHORT[r]}</span>
                  <strong>
                    {info.correct}/{info.games}
                  </strong>
                  <span className="round-pill-pts">+{info.points} pts</span>
                </div>
              );
            })}
          </section>

          <div className="view-tabs">
            <div className="segmented" role="tablist">
              {[
                ["bracket", "Predicted Bracket"],
                ["table", "All 63 Matchups"],
                ["drivers", "Top Model Drivers"],
              ].map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  role="tab"
                  aria-selected={activeTab === id}
                  className={activeTab === id ? "active" : ""}
                  onClick={() => setActiveTab(id)}
                >
                  {label}
                </button>
              ))}
            </div>
            {activeTab === "bracket" && (
              <div className="legend">
                <span className="legend-dot right" /> Correct pick
                <span className="legend-dot wrong" /> Missed pick
              </div>
            )}
          </div>

          {activeTab === "bracket" && (
            <div className="pred-bracket-wrap">
              <div className="national-wrap">
                <section className="national-box">
                  <div className="national-head">
                    <h2>Predicted Final Four &amp; Championship ({result.targetYear})</h2>
                  </div>
                  <div className="national-row">
                    <div className="national-slot">
                      <div className="slot-label">Semifinal 1</div>
                      {semi1 && <PredGameCard game={semi1} showProb />}
                    </div>
                    <div className="national-slot">
                      <div className="slot-label">Semifinal 2</div>
                      {semi2 && <PredGameCard game={semi2} showProb />}
                    </div>
                    <div className="national-slot champ-slot">
                      <div className="slot-label">National Championship</div>
                      {finalGame && <PredGameCard game={finalGame} showProb />}
                    </div>
                  </div>
                </section>
              </div>

              <div className="regions-grid">
                <div className="regions-side">
                  <PredictedRegion byGame={byGame} region={nw} />
                  <PredictedRegion byGame={byGame} region={sw} />
                </div>
                <div className="regions-side">
                  <PredictedRegion byGame={byGame} region={ne} />
                  <PredictedRegion byGame={byGame} region={se} />
                </div>
              </div>
            </div>
          )}

          {activeTab === "table" && (
            <section className="pred-table-section">
              <div className="pred-table-toolbar">
                <label htmlFor="pred-round-filter">Round</label>
                <select
                  id="pred-round-filter"
                  value={roundFilter}
                  onChange={(e) => setRoundFilter(e.target.value)}
                >
                  <option value="ALL">All rounds (63)</option>
                  {[1, 2, 3, 4, 5, 6].map((r) => (
                    <option key={r} value={String(r)}>
                      Round {r} · {ROUND_NAMES[r] || ROUND_SHORT[r]}
                    </option>
                  ))}
                </select>
              </div>
              <div className="pred-table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Round</th>
                      <th>Game</th>
                      <th>Favored</th>
                      <th>Pred</th>
                      <th>Underdog</th>
                      <th>Pred</th>
                      <th>Predicted Winner</th>
                      <th>Win %</th>
                      <th>Actual Winner</th>
                      <th>ESPN</th>
                    </tr>
                  </thead>
                  <tbody>
                    {tableRows.map((g) => (
                      <tr key={g.Game} className={g.Correct ? "row-right" : "row-wrong"}>
                        <td>{ROUND_SHORT[g.Round]}</td>
                        <td className="num-cell">{g.Game}</td>
                        <td>
                          #{g.PFSeed} {g.PFTeam}
                        </td>
                        <td className="num-cell">{g.PFScore.toFixed(1)}</td>
                        <td>
                          #{g.PUSeed} {g.PUTeam}
                        </td>
                        <td className="num-cell">{g.PUScore.toFixed(1)}</td>
                        <td className="winner-col">
                          #{g.PWSeed} {g.PWTeam}
                        </td>
                        <td className="num-cell">{g.WinProb.toFixed(1)}%</td>
                        <td>{g.ActualWinner || "—"}</td>
                        <td className="num-cell espn-col">{g.ESPN_Score}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {activeTab === "drivers" && (
            <section className="drivers-card">
              <h3>
                Top 20 Model Drivers (
                {MODEL_MODES.find((m) => m.id === result.modelMode)?.label || result.modelMode})
              </h3>
              <p className="muted small">
                {isSymmetric
                  ? "Positive weights mean having a higher value of that stat increases a team's win probability / margin (e.g., +ΔSRS, +ΔNetRtg); negative weights mean lower is better (e.g., −ΔDRtg, −ΔSeed, −ΔTOV%)."
                  : "Positive values increase predicted margin for the favored team; negative values favor the underdog."}
              </p>
              <div className="drivers-list">
                {result.featureWeights.slice(0, 20).map((fw) => {
                  const maxAbs = Math.max(0.01, Math.abs(result.featureWeights[0].marginCoef));
                  const pctWidth = Math.min(100, (Math.abs(fw.marginCoef) / maxAbs) * 100);
                  const pos = fw.marginCoef >= 0;
                  return (
                    <div className="driver-row" key={fw.feature}>
                      <code className="driver-name">{fw.feature}</code>
                      <div className="driver-bar-track">
                        <div
                          className={`driver-bar ${pos ? "pos" : "neg"}`}
                          style={{ width: `${pctWidth.toFixed(1)}%` }}
                        />
                      </div>
                      <span className="driver-val num-cell">
                        {pos ? "+" : ""}
                        {fw.marginCoef.toFixed(2)}
                      </span>
                    </div>
                  );
                })}
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
}
