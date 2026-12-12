import React, { useEffect, useMemo, useState } from "react";
import {
  REGIONS,
  getRegionRounds,
  getWinner,
  parseHistoryCsv,
  parseSchoolStatsIndex,
} from "../utils/bracketData.js";

const YEARS = Array.from({ length: 19 }, (_, i) => 2008 + i); // 2008..2026

function TeamLine({ seed, team, score, won, compact, highlighted }) {
  const cls = [
    "team-line",
    compact ? "compact" : "",
    won ? "won" : "",
    highlighted ? "highlighted" : "",
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <div className={cls}>
      <span className="seed">{seed ? Math.trunc(seed) : ""}</span>
      <span className="team-name" title={team}>
        {team}
      </span>
      <span className="score">{score !== null && score !== undefined ? Math.trunc(score) : ""}</span>
    </div>
  );
}

function GameCard({ game, compact = false, query = "", selected = false, onSelect }) {
  const afWon = game.AFScore !== null && game.AUScore !== null && game.AFScore > game.AUScore;
  const auWon = game.AFScore !== null && game.AUScore !== null && game.AUScore > game.AFScore;
  const q = query.trim().toLowerCase();
  const afMatch = Boolean(q) && game.AFTeam.toLowerCase().includes(q);
  const auMatch = Boolean(q) && game.AUTeam.toLowerCase().includes(q);

  return (
    <button
      type="button"
      className={`game-card ${selected ? "selected" : ""}`}
      onClick={() => onSelect?.(game)}
      title={`Game ${game.Game} · Click to inspect matchup`}
    >
      <TeamLine
        seed={game.AFSeed}
        team={game.AFTeam}
        score={game.AFScore}
        won={afWon}
        compact={compact}
        highlighted={afMatch}
      />
      <div className="divider" />
      <TeamLine
        seed={game.AUSeed}
        team={game.AUTeam}
        score={game.AUScore}
        won={auWon}
        compact={compact}
        highlighted={auMatch}
      />
    </button>
  );
}

function RegionBracket({ byGame, region, query, selectedGame, onSelectGame }) {
  const rounds = getRegionRounds(byGame, region);
  return (
    <section className="region-box">
      <h2 className={`region-title ${region.mirrored ? "mirrored" : ""}`}>{region.name}</h2>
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
                <GameCard
                  key={g.Game}
                  game={g}
                  compact
                  query={query}
                  selected={selectedGame?.Game === g.Game}
                  onSelect={onSelectGame}
                />
              ))}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

function NationalBracket({ byGame, query, selectedGame, onSelectGame }) {
  const semi1 = byGame.get(61);
  const semi2 = byGame.get(62);
  const finalGame = byGame.get(63);
  const champion = getWinner(finalGame);

  return (
    <section className="national-box">
      <div className="national-head">
        <h2>Final Four and Championship</h2>
        {champion && (
          <span className="champ-badge">
            Champion: #{champion.seed} {champion.team}
          </span>
        )}
      </div>
      <div className="national-row">
        <div className="national-slot">
          <div className="slot-label">Semifinal 1</div>
          {semi1 ? (
            <GameCard
              game={semi1}
              query={query}
              selected={selectedGame?.Game === semi1.Game}
              onSelect={onSelectGame}
            />
          ) : (
            <div className="empty-slot">Not played</div>
          )}
        </div>
        <div className="national-slot">
          <div className="slot-label">Semifinal 2</div>
          {semi2 ? (
            <GameCard
              game={semi2}
              query={query}
              selected={selectedGame?.Game === semi2.Game}
              onSelect={onSelectGame}
            />
          ) : (
            <div className="empty-slot">Not played</div>
          )}
        </div>
        <div className="national-slot champ-slot">
          <div className="slot-label">National Championship</div>
          {finalGame ? (
            <GameCard
              game={finalGame}
              query={query}
              selected={selectedGame?.Game === finalGame.Game}
              onSelect={onSelectGame}
            />
          ) : (
            <div className="empty-slot">Championship not played</div>
          )}
        </div>
      </div>
    </section>
  );
}

function MatchupInspector({ game, statsIndex, onClose }) {
  if (!game) return null;
  const fStats = statsIndex.get(`${game.Year}||${game.AFTeam}`);
  const uStats = statsIndex.get(`${game.Year}||${game.AUTeam}`);
  const metrics = [
    ["Record", (s) => `${s.W}-${s.L} (${s["W-L%"]})`],
    ["SRS / SOS", (s) => `${s.SRS} / ${s.SOS}`],
    ["PPG / Opp", (s) => `${s["Tm."]} / ${s["Opp."]}`],
    ["FG% / 3P% / FT%", (s) => `${s["FG%"]} / ${s["3P%"]} / ${s["FT%"]}`],
    ["TRB / AST / TOV", (s) => `${s.TRB} / ${s.AST} / ${s.TOV}`],
    ["Pace / ORtg / eFG%", (s) => `${s.Pace} / ${s.ORtg} / ${s["eFG%"]}`],
  ];

  return (
    <section className="inspector">
      <div className="inspector-head">
        <div>
          <strong>
            {game.Year} · Round {game.Round} · Game {game.Game}
          </strong>
          <span className="inspector-score">
            #{game.AFSeed} {game.AFTeam} {game.AFScore} — {game.AUScore} #{game.AUSeed} {game.AUTeam}
          </span>
        </div>
        <button type="button" className="btn-close" onClick={onClose}>
          Close
        </button>
      </div>
      {fStats || uStats ? (
        <div className="inspector-table-wrap">
          <table className="inspector-table">
            <thead>
              <tr>
                <th>Metric (Per Game)</th>
                <th>
                  #{game.AFSeed} {game.AFTeam}
                </th>
                <th>
                  #{game.AUSeed} {game.AUTeam}
                </th>
              </tr>
            </thead>
            <tbody>
              {metrics.map(([label, fmt]) => (
                <tr key={label}>
                  <td>{label}</td>
                  <td>{fStats ? fmt(fStats) : "—"}</td>
                  <td>{uStats ? fmt(uStats) : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="muted small">
          Per-game season stats in <code>AllSchoolStats.csv</code> are available for seasons you have imported
          (currently 2010–2026).
        </p>
      )}
    </section>
  );
}

export default function App() {
  const [year, setYear] = useState(2026);
  const [games, setGames] = useState([]);
  const [statsIndex, setStatsIndex] = useState(() => new Map());
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [query, setQuery] = useState("");
  const [selectedGame, setSelectedGame] = useState(null);

  useEffect(() => {
    let cancelled = false;
    async function load() {
      setLoading(true);
      setError("");
      try {
        const [histResp, statsResp] = await Promise.all([
          fetch("/api/history"),
          fetch("/api/school-stats"),
        ]);
        const histJson = await histResp.json();
        if (!histResp.ok || !histJson.ok) {
          throw new Error(histJson.error || "Failed to load FUHistory.csv");
        }
        const parsedGames = parseHistoryCsv(histJson.csv);
        const statsJson = await statsResp.json().catch(() => ({ ok: false }));
        const parsedStats = statsJson.ok ? parseSchoolStatsIndex(statsJson.csv) : new Map();

        if (!cancelled) {
          setGames(parsedGames);
          setStatsIndex(parsedStats);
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

  const yearGames = useMemo(
    () => games.filter((g) => g.Year === year && g.Game >= 1),
    [games, year]
  );

  const firstFour = useMemo(
    () => games.filter((g) => g.Year === year && g.Game <= 0).sort((a, b) => a.Game - b.Game),
    [games, year]
  );

  const byGame = useMemo(() => {
    const map = new Map();
    for (const g of yearGames) map.set(g.Game, g);
    return map;
  }, [yearGames]);

  function stepYear(delta) {
    const idx = YEARS.indexOf(year);
    const nextIdx = Math.min(YEARS.length - 1, Math.max(0, idx + delta));
    setYear(YEARS[nextIdx]);
    setSelectedGame(null);
  }

  const [nw, sw, ne, se] = REGIONS;

  return (
    <div className="brackets-page">
      <header className="topbar">
        <div>
          <p className="eyebrow">React Madness 2027</p>
          <h1>Tournament Bracket</h1>
        </div>
        <div className="controls">
          <div className="control-group">
            <label htmlFor="bracket-year">Tournament year</label>
            <div className="year-nav">
              <button
                type="button"
                className="btn-nav"
                disabled={year <= YEARS[0]}
                onClick={() => stepYear(-1)}
                title="Previous year"
              >
                ‹
              </button>
              <select
                id="bracket-year"
                value={year}
                onChange={(e) => {
                  setYear(Number(e.target.value));
                  setSelectedGame(null);
                }}
              >
                {YEARS.map((y) => (
                  <option key={y} value={y}>
                    {y}
                  </option>
                ))}
              </select>
              <button
                type="button"
                className="btn-nav"
                disabled={year >= YEARS[YEARS.length - 1]}
                onClick={() => stepYear(1)}
                title="Next year"
              >
                ›
              </button>
            </div>
          </div>
          <div className="control-group">
            <label htmlFor="team-search">Highlight team</label>
            <input
              id="team-search"
              type="search"
              placeholder="e.g. Michigan, Duke..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
        </div>
      </header>

      {loading && <p className="status-msg">Loading tournament history...</p>}
      {error && <div className="error-msg">{error}</div>}

      {!loading && !error && year === 2020 && (
        <div className="empty-state">No tournament was held in 2020.</div>
      )}

      {!loading && !error && year !== 2020 && yearGames.length === 0 && (
        <div className="empty-state">No bracket data is available for {year}.</div>
      )}

      {!loading && !error && year !== 2020 && yearGames.length > 0 && (
        <main className="bracket-container">
          <div className="year-heading-row">
            <h2 className="year-heading">{year} NCAA Tournament</h2>
            <span className="muted small">Click any matchup to inspect team stats</span>
          </div>

          <div className="national-wrap">
            <NationalBracket
              byGame={byGame}
              query={query}
              selectedGame={selectedGame}
              onSelectGame={setSelectedGame}
            />
          </div>

          <MatchupInspector
            game={selectedGame}
            statsIndex={statsIndex}
            onClose={() => setSelectedGame(null)}
          />

          <div className="regions-grid">
            <div className="regions-side">
              <RegionBracket
                byGame={byGame}
                region={nw}
                query={query}
                selectedGame={selectedGame}
                onSelectGame={setSelectedGame}
              />
              <RegionBracket
                byGame={byGame}
                region={sw}
                query={query}
                selectedGame={selectedGame}
                onSelectGame={setSelectedGame}
              />
            </div>
            <div className="regions-side">
              <RegionBracket
                byGame={byGame}
                region={ne}
                query={query}
                selectedGame={selectedGame}
                onSelectGame={setSelectedGame}
              />
              <RegionBracket
                byGame={byGame}
                region={se}
                query={query}
                selectedGame={selectedGame}
                onSelectGame={setSelectedGame}
              />
            </div>
          </div>

          {firstFour.length > 0 && (
            <section className="first-four">
              <h3>First Four</h3>
              <div className="first-four-row">
                {firstFour.map((g) => (
                  <div className="first-four-slot" key={g.Game}>
                    <GameCard
                      game={g}
                      query={query}
                      selected={selectedGame?.Game === g.Game}
                      onSelect={setSelectedGame}
                    />
                  </div>
                ))}
              </div>
            </section>
          )}
        </main>
      )}
    </div>
  );
}
