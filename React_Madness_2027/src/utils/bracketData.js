export const REGIONS = [
  { code: "NW", name: "East Region", firstGame: 1, index: 0, mirrored: false },
  { code: "SW", name: "South Region", firstGame: 9, index: 1, mirrored: false },
  { code: "NE", name: "West Region", firstGame: 17, index: 2, mirrored: true },
  { code: "SE", name: "Midwest Region", firstGame: 25, index: 3, mirrored: true },
];

export const ROUND_NAMES = {
  1: "Round of 64",
  2: "Round of 32",
  3: "Sweet 16",
  4: "Elite Eight",
};

export function parseCsv(text) {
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

  const nonEmpty = rows.filter((r) => r.some((cell) => cell.trim() !== ""));
  if (nonEmpty.length < 2) return [];
  const headers = nonEmpty[0].map((h) => h.trim());
  return nonEmpty.slice(1).map((r) => {
    const obj = {};
    headers.forEach((h, idx) => {
      obj[h] = String(r[idx] ?? "").trim();
    });
    return obj;
  });
}

export function parseHistoryCsv(csvText) {
  const raw = parseCsv(csvText);
  return raw
    .map((r) => ({
      Year: Number(r.Year),
      Round: Number(r.Round),
      Region: r.Region,
      Game: Number(r.Game),
      AFSeed: r.AFSeed === "" ? 0 : Number(r.AFSeed),
      AFTeam: r.AFTeam,
      AFScore: r.AFScore === "" ? null : Number(r.AFScore),
      AUSeed: r.AUSeed === "" ? 0 : Number(r.AUSeed),
      AUTeam: r.AUTeam,
      AUScore: r.AUScore === "" ? null : Number(r.AUScore),
    }))
    .filter((g) => Number.isFinite(g.Year) && Number.isFinite(g.Game));
}

export function parseSchoolStatsIndex(csvText) {
  const map = new Map();
  if (!csvText) return map;
  for (const row of parseCsv(csvText)) {
    const key = `${Number(row.Year)}||${row.School}`;
    map.set(key, row);
  }
  return map;
}

export function getRegionRounds(byGame, region) {
  const { firstGame, index } = region;
  const spec = [
    { roundNo: 1, ids: Array.from({ length: 8 }, (_, i) => firstGame + i) },
    { roundNo: 2, ids: Array.from({ length: 4 }, (_, i) => 33 + index * 4 + i) },
    { roundNo: 3, ids: Array.from({ length: 2 }, (_, i) => 49 + index * 2 + i) },
    { roundNo: 4, ids: [57 + index] },
  ];
  return spec.map(({ roundNo, ids }) => ({
    roundNo,
    label: ROUND_NAMES[roundNo],
    games: ids.map((id) => byGame.get(id)).filter(Boolean),
  }));
}

export function getWinner(game) {
  if (!game || game.AFScore === null || game.AUScore === null) return null;
  if (game.AFScore > game.AUScore) return { team: game.AFTeam, seed: game.AFSeed, score: game.AFScore };
  if (game.AUScore > game.AFScore) return { team: game.AUTeam, seed: game.AUSeed, score: game.AUScore };
  return null;
}

/**
 * Compute how often and how far each seed (1..16) advances across the given games.
 * Matches Dash_Madness_2026's step05d_SeedHistory.csv calculation.
 */
export function computeSeedHistory(games, { startYear = 2008, endYear = 2026 } = {}) {
  const filtered = games.filter(
    (g) => g.Game >= 1 && g.Round >= 1 && g.Round <= 6 && g.Year >= startYear && g.Year <= endYear
  );
  const years = Array.from(new Set(filtered.map((g) => g.Year))).sort((a, b) => a - b);

  const table = Array.from({ length: 16 }, (_, idx) => ({
    seed: idx + 1,
    r1: 0,
    r2: 0,
    r3: 0,
    r4: 0,
    r5: 0,
    r6: 0,
    champ: 0,
    expWins: 0,
  }));

  for (const g of filtered) {
    const rKey = `r${g.Round}`;
    if (g.AFSeed >= 1 && g.AFSeed <= 16) table[g.AFSeed - 1][rKey] += 1;
    if (g.AUSeed >= 1 && g.AUSeed <= 16) table[g.AUSeed - 1][rKey] += 1;
    if (g.Round === 6) {
      const winner = getWinner(g);
      if (winner && winner.seed >= 1 && winner.seed <= 16) {
        table[winner.seed - 1].champ += 1;
      }
    }
  }

  for (const row of table) {
    const totalWins = row.r2 + row.r3 + row.r4 + row.r5 + row.r6 + row.champ;
    row.expWins = row.r1 > 0 ? totalWins / row.r1 : 0;
  }

  return {
    years,
    gameCount: filtered.length,
    rows: table,
  };
}
