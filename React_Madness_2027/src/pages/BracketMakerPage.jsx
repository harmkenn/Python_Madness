import React, { useEffect, useMemo, useState } from "react";
import {
  REGIONS,
  ROUND_NAMES,
  getRegionRounds,
  parseHistoryCsv,
  parseSchoolStatsIndex,
} from "../utils/bracketData.js";
import { parseCsvMatrix, toCsv } from "../utils/schoolStatsParser.js";
import {
  MODEL_MODES,
  runMonteCarloSimulations,
  simulateBracketFromModel,
  trainBracketModel,
} from "../utils/ridgePredictor.js";

const ALPHA_STOPS = [0.1, 1, 10, 50, 100, 250];
const ROUND_SHORT = {
  1: "R64",
  2: "R32",
  3: "Sweet 16",
  4: "Elite 8",
  5: "Final Four",
  6: "Title",
};

function SimTeamLine({ seed, team, score, isWinner, correct, flipped, compact }) {
  const stateCls = isWinner ? (correct ? "pick-right" : "pick-wrong") : "";
  return (
    <div className={`pred-team-line ${compact ? "compact" : ""} ${stateCls}`}>
      <span className="seed">{seed}</span>
      <span className="team-name" title={team}>
        {flipped && isWinner ? "★ " : ""}
        {team}
      </span>
      <span className="score">{score.toFixed(1)}</span>
    </div>
  );
}

function SimGameCard({ game, compact = false, showProb = false }) {
  const fWon = game.PWTeam === game.PFTeam;
  const flipNote = game.Flipped ? ` · FLIP vs model (${game.ModelWinner})` : "";
  const title = game.ActualWinner
    ? `Game ${game.Game} · Pick: ${game.PWTeam} (${game.WinProb.toFixed(1)}%)${flipNote} · Base: ${game.BasePFScore}-${game.BasePUScore} · Actual: ${game.ActualMatchup} (+${game.ESPN_Score} pts)`
    : `Game ${game.Game} · Pick: ${game.PWTeam} (${game.WinProb.toFixed(1)}%)${flipNote}`;

  return (
    <div
      className={`pred-game-card ${game.Correct ? "card-right" : "card-wrong"} ${
        game.Flipped ? "card-flipped" : ""
      }`}
      title={title}
    >
      <SimTeamLine
        seed={game.PFSeed}
        team={game.PFTeam}
        score={game.PFScore}
        isWinner={fWon}
        correct={game.Correct}
        flipped={game.Flipped}
        compact={compact}
      />
      <div className="divider" />
      <SimTeamLine
        seed={game.PUSeed}
        team={game.PUTeam}
        score={game.PUScore}
        isWinner={!fWon}
        correct={game.Correct}
        flipped={game.Flipped}
        compact={compact}
      />
      {showProb && (
        <div className="prob-strip">
          {game.Flipped && <span className="flip-tag">FLIP</span>}
          <span>
            Win prob: <strong>{game.WinProb.toFixed(1)}%</strong>
          </span>
        </div>
      )}
    </div>
  );
}

function SimulatedRegion({ byGame, region }) {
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
                <SimGameCard key={g.Game} game={g} compact />
              ))}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

export default function BracketMakerPage() {
  const [games, setGames] = useState([]);
  const [allStatsColumns, setAllStatsColumns] = useState([]);
  const [statsIndex, setStatsIndex] = useState(() => new Map());
  const [statsYears, setStatsYears] = useState([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState("");

  // Model parameters
  const [modelMode, setModelMode] = useState("ensemble");
  const [targetYear, setTargetYear] = useState(2026);
  const [trainStartYear, setTrainStartYear] = useState(2021);
  const [trainEndYear, setTrainEndYear] = useState(2025);
  const [alphaIdx, setAlphaIdx] = useState(2); // 10
  const [excludeRecordCols, setExcludeRecordCols] = useState(false);

  // Variation / simulation parameters
  const [variationMode, setVariationMode] = useState("score"); // "score" | "prob"
  const [scoreSigma, setScoreSigma] = useState(5.0);
  const [chaos, setChaos] = useState(1.0);
  const [progressive, setProgressive] = useState(false);
  const [seed, setSeed] = useState(2026);

  // View state
  const [activeTab, setActiveTab] = useState("bracket"); // "bracket" | "table" | "montecarlo"
  const [roundFilter, setRoundFilter] = useState("ALL");
  const [flipsOnly, setFlipsOnly] = useState(false);
  const [mcRuns, setMcRuns] = useState(500);
  const [mcBaseSeed, setMcBaseSeed] = useState(1000);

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

  // 1. Fit model ONCE per model/year config (~15ms)
  const trainedState = useMemo(() => {
    if (loading || loadError || games.length === 0 || allStatsColumns.length === 0) {
      return { trained: null, error: "" };
    }
    try {
      const trained = trainBracketModel({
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
      return { trained, error: "" };
    } catch (err) {
      return { trained: null, error: err.message };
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

  const trained = trainedState.trained;

  // Deterministic chalk baseline for comparison
  const chalkBaseline = useMemo(() => {
    if (!trained) return null;
    return simulateBracketFromModel(trained, { variationMode: "none" });
  }, [trained]);

  // 2. Simulate the active varied bracket (~1ms)
  const simResult = useMemo(() => {
    if (!trained) return null;
    return simulateBracketFromModel(trained, {
      variationMode,
      scoreSigma,
      chaos,
      progressive,
      seed,
    });
  }, [trained, variationMode, scoreSigma, chaos, progressive, seed]);

  // 3. Monte Carlo simulations (computed lazily when viewing the Monte Carlo tab)
  const monteCarlo = useMemo(() => {
    if (!trained || activeTab !== "montecarlo") return null;
    return runMonteCarloSimulations(trained, {
      runs: mcRuns,
      variationMode,
      scoreSigma,
      chaos,
      progressive,
      baseSeed: mcBaseSeed,
    });
  }, [trained, activeTab, mcRuns, variationMode, scoreSigma, chaos, progressive, mcBaseSeed]);

  const byGame = useMemo(() => {
    const m = new Map();
    if (simResult) {
      for (const g of simResult.bracket) m.set(g.Game, g);
    }
    return m;
  }, [simResult]);

  const tableRows = useMemo(() => {
    if (!simResult) return [];
    let rows = simResult.bracket;
    if (roundFilter !== "ALL") {
      rows = rows.filter((g) => String(g.Round) === String(roundFilter));
    }
    if (flipsOnly) {
      rows = rows.filter((g) => g.Flipped);
    }
    return rows;
  }, [simResult, roundFilter, flipsOnly]);

  function handleTargetYearChange(newYear) {
    setTargetYear(newYear);
    const priorYears = statsYears.filter((y) => y < newYear);
    if (priorYears.length > 0) {
      setTrainStartYear(priorYears[0]);
      setTrainEndYear(priorYears[priorYears.length - 1]);
    }
  }

  function handleRollNewBracket() {
    const nextSeed = Math.floor(Math.random() * 900000) + 100000;
    setSeed(nextSeed);
  }

  function handleLoadSeed(targetSeed) {
    setSeed(targetSeed);
    setActiveTab("bracket");
  }

  function handleDownloadCsv() {
    if (!simResult) return;
    const cols = [
      "Year",
      "Round",
      "Game",
      "PFSeed",
      "PFTeam",
      "BasePFScore",
      "PFScore",
      "PUSeed",
      "PUTeam",
      "BasePUScore",
      "PUScore",
      "ModelWinner",
      "PWSeed",
      "PWTeam",
      "Flipped",
      "WinProb",
      "ActualWinner",
      "Correct",
      "ESPN_Score",
    ];
    const csv = toCsv(cols, simResult.bracket);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `BracketMaker_${simResult.targetYear}_${variationMode}_seed${simResult.seed}.csv`;
    link.click();
    URL.revokeObjectURL(link.href);
  }

  const [nw, sw, ne, se] = REGIONS;
  const semi1 = byGame.get(61);
  const semi2 = byGame.get(62);
  const finalGame = byGame.get(63);

  const predictableYears = statsYears.slice(1);
  const trainYearOptions = statsYears.filter((y) => y < targetYear);
  const deltaVsChalk =
    simResult && chalkBaseline ? simResult.totalEspn - chalkBaseline.totalEspn : 0;

  return (
    <div className="predict-page maker-page">
      <div className="predict-header">
        <div>
          <h1>Bracket Maker (Varied Simulations &amp; Monte Carlo)</h1>
          <p className="muted">
            Generate unique, realistic brackets by adding Gaussian point variation or sampling from
            calibrated win probabilities—and run hundreds of Monte Carlo simulations to see team
            title odds.
          </p>
        </div>
        <div className="maker-header-actions">
          <button
            type="button"
            className="btn-roll"
            disabled={!trained}
            onClick={handleRollNewBracket}
          >
            Roll New Bracket
          </button>
          <button
            type="button"
            className="btn-secondary"
            disabled={!simResult}
            onClick={handleDownloadCsv}
          >
            Export CSV
          </button>
        </div>
      </div>

      <section className="variation-panel">
        <div className="control-group">
          <label>Variation method</label>
          <div className="segmented" role="group" aria-label="Variation method">
            <button
              type="button"
              className={variationMode === "score" ? "active" : ""}
              onClick={() => setVariationMode("score")}
            >
              Score Noise (± pts)
            </button>
            <button
              type="button"
              className={variationMode === "prob" ? "active" : ""}
              onClick={() => setVariationMode("prob")}
            >
              Probability Sampling (Chaos)
            </button>
          </div>
        </div>

        {variationMode === "score" ? (
          <div className="control-group slider-group">
            <label htmlFor="maker-sigma">
              Score noise (σ): <strong>±{scoreSigma.toFixed(1)} pts</strong> per team
            </label>
            <input
              id="maker-sigma"
              type="range"
              min={0}
              max={15}
              step={0.5}
              value={scoreSigma}
              onChange={(e) => setScoreSigma(Number(e.target.value))}
            />
            <div className="alpha-ticks">
              <span>0 (chalk)</span>
              <span>5</span>
              <span>10</span>
              <span>15</span>
            </div>
          </div>
        ) : (
          <div className="control-group slider-group">
            <label htmlFor="maker-chaos">
              Chaos (Temperature): <strong>{chaos.toFixed(1)}</strong>
            </label>
            <input
              id="maker-chaos"
              type="range"
              min={0}
              max={2}
              step={0.1}
              value={chaos}
              onChange={(e) => setChaos(Number(e.target.value))}
            />
            <div className="alpha-ticks">
              <span>0.0 (chalk)</span>
              <span>1.0 (calibrated)</span>
              <span>2.0 (wild)</span>
            </div>
          </div>
        )}

        <label className="predict-checkbox">
          <input
            type="checkbox"
            checked={progressive}
            onChange={(e) => setProgressive(e.target.checked)}
          />
          <span>Increase variation each round</span>
        </label>

        <div className="control-group">
          <label htmlFor="maker-seed">Bracket seed</label>
          <div className="seed-input-row">
            <input
              id="maker-seed"
              type="number"
              className="seed-input"
              value={seed}
              onChange={(e) => setSeed(Number(e.target.value) || 1)}
            />
            <button
              type="button"
              className="btn-secondary"
              onClick={() => setSeed((s) => s + 1)}
              title="Next seed"
            >
              +1
            </button>
          </div>
        </div>
      </section>

      <section className="predict-controls">
        <div className="control-group">
          <label htmlFor="maker-model">Model</label>
          <select
            id="maker-model"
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
          <label htmlFor="maker-target">Predict year</label>
          <select
            id="maker-target"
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
          <label htmlFor="maker-train-start">Train from</label>
          <select
            id="maker-train-start"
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
          <label htmlFor="maker-train-end">Train to</label>
          <select
            id="maker-train-end"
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
          <label htmlFor="maker-alpha">
            L2 penalty (alpha): <strong>{alpha}</strong>
          </label>
          <input
            id="maker-alpha"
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
          <span>Exclude record columns</span>
        </label>
      </section>

      {loading && <p className="muted">Loading stats and tournament history...</p>}
      {loadError && <div className="error-msg">{loadError}</div>}
      {trainedState.error && <div className="error-msg">{trainedState.error}</div>}

      {simResult && (
        <>
          <section className="kpi-grid">
            <div className="kpi-card">
              <span className="kpi-label">Simulated ESPN Score</span>
              <strong className="kpi-value">
                {simResult.totalEspn.toLocaleString()} <small>/ 1,920</small>
              </strong>
              {chalkBaseline && (
                <span className="kpi-sub">
                  Chalk baseline: {chalkBaseline.totalEspn.toLocaleString()} (
                  {deltaVsChalk >= 0 ? "+" : ""}
                  {deltaVsChalk})
                </span>
              )}
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Games Correct</span>
              <strong className="kpi-value">
                {simResult.totalCorrect} / {simResult.totalGames}{" "}
                <small>
                  ({((simResult.totalCorrect / simResult.totalGames) * 100).toFixed(1)}%)
                </small>
              </strong>
              <span className="kpi-sub">Bracket seed #{simResult.seed}</span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Flips vs. Model</span>
              <strong className="kpi-value">
                {simResult.upsetFlips} <small>games flipped</small>
              </strong>
              <span className="kpi-sub">
                {variationMode === "score"
                  ? `Gaussian ±${scoreSigma.toFixed(1)} pts${progressive ? " (progressive)" : ""}`
                  : `Prob sampling T=${chaos.toFixed(1)}${progressive ? " (progressive)" : ""}`}
              </span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Simulated Champion</span>
              <strong className="kpi-value">
                #{simResult.predictedChampion?.seed} {simResult.predictedChampion?.team}
              </strong>
              {simResult.actualChampion && (
                <span className="kpi-sub">
                  Actual: {simResult.actualChampion}
                  {chalkBaseline?.predictedChampion
                    ? ` · Chalk: ${chalkBaseline.predictedChampion.team}`
                    : ""}
                </span>
              )}
            </div>
          </section>

          <section className="round-strip">
            {[1, 2, 3, 4, 5, 6].map((r) => {
              const info = simResult.roundSummary[r] || { games: 0, correct: 0, points: 0 };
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
                ["bracket", "Simulated Bracket"],
                ["table", "All 63 Matchups"],
                ["montecarlo", `Monte Carlo Odds (${mcRuns} Sims)`],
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
                <span className="legend-dot right" /> Correct
                <span className="legend-dot wrong" /> Missed
                <span className="legend-flip">★ Flipped vs. model</span>
              </div>
            )}
          </div>

          {activeTab === "bracket" && (
            <div className="pred-bracket-wrap">
              <div className="national-wrap">
                <section className="national-box">
                  <div className="national-head">
                    <h2>
                      Simulated Final Four &amp; Championship ({simResult.targetYear} · Seed #
                      {simResult.seed})
                    </h2>
                  </div>
                  <div className="national-row">
                    <div className="national-slot">
                      <div className="slot-label">Semifinal 1</div>
                      {semi1 && <SimGameCard game={semi1} showProb />}
                    </div>
                    <div className="national-slot">
                      <div className="slot-label">Semifinal 2</div>
                      {semi2 && <SimGameCard game={semi2} showProb />}
                    </div>
                    <div className="national-slot champ-slot">
                      <div className="slot-label">National Championship</div>
                      {finalGame && <SimGameCard game={finalGame} showProb />}
                    </div>
                  </div>
                </section>
              </div>

              <div className="regions-grid">
                <div className="regions-side">
                  <SimulatedRegion byGame={byGame} region={nw} />
                  <SimulatedRegion byGame={byGame} region={sw} />
                </div>
                <div className="regions-side">
                  <SimulatedRegion byGame={byGame} region={ne} />
                  <SimulatedRegion byGame={byGame} region={se} />
                </div>
              </div>
            </div>
          )}

          {activeTab === "table" && (
            <section className="pred-table-section">
              <div className="pred-table-toolbar">
                <label htmlFor="maker-round-filter">Round</label>
                <select
                  id="maker-round-filter"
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
                <label className="predict-checkbox">
                  <input
                    type="checkbox"
                    checked={flipsOnly}
                    onChange={(e) => setFlipsOnly(e.target.checked)}
                  />
                  <span>Flipped games only ({simResult.upsetFlips})</span>
                </label>
              </div>
              <div className="pred-table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Round</th>
                      <th>Game</th>
                      <th>Favored</th>
                      <th>Sim</th>
                      <th>Underdog</th>
                      <th>Sim</th>
                      <th>Sim Winner</th>
                      <th>Model Pick</th>
                      <th>Win %</th>
                      <th>Actual</th>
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
                          {g.Flipped ? "★ " : ""}#{g.PWSeed} {g.PWTeam}
                        </td>
                        <td className="muted">{g.ModelWinner}</td>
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

          {activeTab === "montecarlo" && monteCarlo && (
            <section className="mc-section">
              <div className="mc-toolbar">
                <div className="control-group">
                  <label htmlFor="mc-runs">Simulations</label>
                  <select
                    id="mc-runs"
                    value={mcRuns}
                    onChange={(e) => setMcRuns(Number(e.target.value))}
                  >
                    <option value={100}>100 brackets</option>
                    <option value={250}>250 brackets</option>
                    <option value={500}>500 brackets</option>
                    <option value={1000}>1,000 brackets</option>
                  </select>
                </div>
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={() => setMcBaseSeed((s) => s + mcRuns)}
                >
                  Re-run New Batch
                </button>
                <button
                  type="button"
                  className="btn-roll"
                  onClick={() => handleLoadSeed(monteCarlo.best.seed)}
                >
                  Load Best Bracket (Seed #{monteCarlo.best.seed} · {monteCarlo.best.espn} pts)
                </button>
              </div>

              <div className="kpi-grid">
                <div className="kpi-card">
                  <span className="kpi-label">Avg / Median ESPN</span>
                  <strong className="kpi-value">
                    {monteCarlo.avgEspn} <small>/ {monteCarlo.medianEspn}</small>
                  </strong>
                  <span className="kpi-sub">90th percentile: {monteCarlo.p90Espn} pts</span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Best / Worst Sim</span>
                  <strong className="kpi-value">
                    {monteCarlo.best.espn} <small>/ {monteCarlo.worst.espn}</small>
                  </strong>
                  <span className="kpi-sub">
                    Best champ: #{monteCarlo.best.champion?.seed} {monteCarlo.best.champion?.team}
                  </span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Unique Champions</span>
                  <strong className="kpi-value">{monteCarlo.uniqueChampions}</strong>
                  <span className="kpi-sub">across {monteCarlo.runs} brackets</span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Avg Flips per Bracket</span>
                  <strong className="kpi-value">{monteCarlo.avgFlips}</strong>
                  <span className="kpi-sub">games differing from deterministic model</span>
                </div>
              </div>

              <div className="mc-table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Team</th>
                      <th>Seed</th>
                      <th>Sweet 16</th>
                      <th>Elite 8</th>
                      <th>Final Four</th>
                      <th>Title Game</th>
                      <th>Champion %</th>
                    </tr>
                  </thead>
                  <tbody>
                    {monteCarlo.teamOdds.slice(0, 32).map((t) => (
                      <tr key={t.team}>
                        <td className="school-cell">{t.team}</td>
                        <td className="num-cell">#{t.seed}</td>
                        <td className="num-cell">{t.s16Pct.toFixed(1)}%</td>
                        <td className="num-cell">{t.e8Pct.toFixed(1)}%</td>
                        <td className="num-cell">{t.f4Pct.toFixed(1)}%</td>
                        <td className="num-cell">{t.finalPct.toFixed(1)}%</td>
                        <td className="champ-bar-cell">
                          <div className="champ-bar-wrap">
                            <div
                              className="champ-bar-fill"
                              style={{ width: `${Math.min(100, t.champPct * 2.5).toFixed(1)}%` }}
                            />
                            <span className="num-cell">{t.champPct.toFixed(1)}%</span>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
}
