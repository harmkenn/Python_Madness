/**
 * Pure-JS StandardScaler + Ridge Regression and 6-round NCAA Tournament
 * bracket simulator using AllSchoolStats.csv and FUHistory.csv.
 */
import { getWinner } from "./bracketData.js";

export const RECORD_COLUMNS = new Set([
  "G",
  "W",
  "L",
  "W-L%",
  "Conf_W",
  "Conf_L",
  "Home_W",
  "Home_L",
  "Away_W",
  "Away_L",
]);

const NON_FEATURE_COLUMNS = new Set(["Year", "Rk", "School", "Made_NCAA"]);

const NEXT_ROUND_GAME_START = { 1: 33, 2: 49, 3: 57, 4: 61, 5: 63 };

/**
 * Solve linear system A * x = b using Gaussian elimination with partial pivoting.
 */
function solveLinearSystem(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col += 1) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r += 1) {
      const val = Math.abs(M[r][col]);
      if (val > maxAbs) {
        maxAbs = val;
        pivotRow = r;
      }
    }
    if (maxAbs < 1e-12) {
      M[col][col] = 1e-12;
    } else if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    const pivot = M[col][col];
    for (let r = col + 1; r < n; r += 1) {
      const factor = M[r][col] / pivot;
      if (factor === 0) continue;
      for (let c = col; c <= n; c += 1) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }

  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r -= 1) {
    let sum = M[r][n];
    for (let c = r + 1; c < n; c += 1) {
      sum -= M[r][c] * x[c];
    }
    x[r] = sum / M[r][r];
  }
  return x;
}

/**
 * Fit StandardScaler + Ridge(alpha) matching sklearn.pipeline.make_pipeline(StandardScaler(), Ridge(alpha)).
 */
export function fitStandardizedRidge(X, y, alpha = 10.0) {
  const n = X.length;
  if (n === 0) throw new Error("Cannot fit Ridge regression on empty training data.");
  const p = X[0].length;

  const meanX = new Array(p).fill(0);
  for (let i = 0; i < n; i += 1) {
    const row = X[i];
    for (let j = 0; j < p; j += 1) meanX[j] += row[j];
  }
  for (let j = 0; j < p; j += 1) meanX[j] /= n;

  const stdX = new Array(p).fill(0);
  for (let i = 0; i < n; i += 1) {
    const row = X[i];
    for (let j = 0; j < p; j += 1) {
      const d = row[j] - meanX[j];
      stdX[j] += d * d;
    }
  }
  for (let j = 0; j < p; j += 1) {
    const s = Math.sqrt(stdX[j] / n);
    stdX[j] = s > 1e-12 ? s : 1.0;
  }

  let meanY = 0;
  for (let i = 0; i < n; i += 1) meanY += y[i];
  meanY /= n;

  // Build standardized design matrix Z and solve (Z^T Z + alpha * I) w = Z^T (y - meanY)
  const Z = new Array(n);
  for (let i = 0; i < n; i += 1) {
    const zRow = new Float64Array(p);
    const xRow = X[i];
    for (let j = 0; j < p; j += 1) {
      zRow[j] = (xRow[j] - meanX[j]) / stdX[j];
    }
    Z[i] = zRow;
  }

  const A = Array.from({ length: p }, () => new Array(p).fill(0));
  const rhs = new Array(p).fill(0);

  for (let i = 0; i < n; i += 1) {
    const z = Z[i];
    const yc = y[i] - meanY;
    for (let j = 0; j < p; j += 1) {
      const zj = z[j];
      rhs[j] += zj * yc;
      for (let k = j; k < p; k += 1) {
        A[j][k] += zj * z[k];
      }
    }
  }
  for (let j = 0; j < p; j += 1) {
    A[j][j] += Number(alpha);
    for (let k = 0; k < j; k += 1) {
      A[j][k] = A[k][j];
    }
  }

  const coef = solveLinearSystem(A, rhs);

  return {
    alpha: Number(alpha),
    meanX,
    stdX,
    intercept: meanY,
    coef,
    predictRow(xRow) {
      let pred = meanY;
      for (let j = 0; j < p; j += 1) {
        pred += ((xRow[j] - meanX[j]) / stdX[j]) * coef[j];
      }
      return pred;
    },
  };
}

function toNum(v) {
  if (v === "" || v === null || v === undefined) return 0;
  const n = Number(v);
  return Number.isFinite(n) ? n : 0;
}

/**
 * Determine numeric stat columns from AllSchoolStats rows.
 */
export function getStatFeatureColumns(allStatsColumns, { excludeRecordCols = false } = {}) {
  return allStatsColumns.filter((col) => {
    if (NON_FEATURE_COLUMNS.has(col)) return false;
    if (excludeRecordCols && RECORD_COLUMNS.has(col)) return false;
    return true;
  });
}

function buildFeatureVector(statCols, fStats, uStats, pfSeed, puSeed) {
  const vec = [];
  for (const col of statCols) vec.push(fStats ? toNum(fStats[col]) : 0);
  for (const col of statCols) vec.push(uStats ? toNum(uStats[col]) : 0);
  vec.push(pfSeed);
  vec.push(puSeed);
  vec.push(Math.abs(pfSeed - puSeed));
  vec.push(Math.min(pfSeed, puSeed));
  return vec;
}

/**
 * Train Ridge models on seasons in [trainStartYear..trainEndYear] (excluding targetYear)
 * and simulate the full 6-round bracket for targetYear.
 */
export function predictTournamentBracket({
  games,
  allStatsColumns,
  statsIndex,
  targetYear = 2026,
  trainStartYear = 2021,
  trainEndYear = 2025,
  alpha = 10.0,
  excludeRecordCols = false,
}) {
  const statCols = getStatFeatureColumns(allStatsColumns, { excludeRecordCols });
  const featureNames = [
    ...statCols.map((c) => `F_${c}`),
    ...statCols.map((c) => `U_${c}`),
    "PFSeed",
    "PUSeed",
    "seed_diff",
    "higher_seed",
  ];

  // Build training dataset from completed games in the requested training range.
  const trainGames = games.filter(
    (g) =>
      g.Game >= 1 &&
      g.Year >= trainStartYear &&
      g.Year <= trainEndYear &&
      g.Year !== targetYear &&
      g.AFScore !== null &&
      g.AUScore !== null
  );

  const X = [];
  const yF = [];
  const yU = [];
  const trainYearsSet = new Set();

  for (const g of trainGames) {
    const fStats = statsIndex.get(`${g.Year}||${g.AFTeam}`);
    const uStats = statsIndex.get(`${g.Year}||${g.AUTeam}`);
    if (!fStats || !uStats) continue;
    X.push(buildFeatureVector(statCols, fStats, uStats, g.AFSeed, g.AUSeed));
    yF.push(g.AFScore);
    yU.push(g.AUScore);
    trainYearsSet.add(g.Year);
  }

  if (X.length < 10) {
    throw new Error(
      `Not enough historical games with matching school stats in ${trainStartYear}–${trainEndYear} (found ${X.length}).`
    );
  }

  const modelF = fitStandardizedRidge(X, yF, alpha);
  const modelU = fitStandardizedRidge(X, yU, alpha);

  // Target tournament games (actual winners for ESPN scoring + Round 1 seedings)
  const targetGames = games.filter((g) => g.Year === targetYear && g.Game >= 1);
  const actualByGame = new Map();
  for (const g of targetGames) {
    const w = getWinner(g);
    actualByGame.set(g.Game, {
      winner: w ? w.team : null,
      afTeam: g.AFTeam,
      auTeam: g.AUTeam,
      afScore: g.AFScore,
      auScore: g.AUScore,
    });
  }

  const round1 = targetGames
    .filter((g) => g.Round === 1)
    .sort((a, b) => a.Game - b.Game);

  if (round1.length === 0) {
    throw new Error(`No Round 1 tournament games found in FUHistory.csv for ${targetYear}.`);
  }

  let current = round1.map((g) => ({
    Game: g.Game,
    Round: 1,
    Region: g.Region,
    PFSeed: g.AFSeed,
    PFTeam: g.AFTeam,
    PUSeed: g.AUSeed,
    PUTeam: g.AUTeam,
  }));

  const bracket = [];
  const roundSummary = {};

  for (let roundNo = 1; roundNo <= 6; roundNo += 1) {
    if (current.length === 0) break;
    current.sort((a, b) => a.Game - b.Game);

    const winners = [];
    let roundCorrect = 0;
    let roundPoints = 0;

    for (const matchup of current) {
      const fStats = statsIndex.get(`${targetYear}||${matchup.PFTeam}`);
      const uStats = statsIndex.get(`${targetYear}||${matchup.PUTeam}`);
      const vec = buildFeatureVector(statCols, fStats, uStats, matchup.PFSeed, matchup.PUSeed);

      const predF = modelF.predictRow(vec);
      const predU = modelU.predictRow(vec);
      const wonF = predF >= predU;
      const pwTeam = wonF ? matchup.PFTeam : matchup.PUTeam;
      const pwSeed = wonF ? matchup.PFSeed : matchup.PUSeed;

      const actual = actualByGame.get(matchup.Game);
      const actualWinner = actual?.winner || null;
      const correct = Boolean(actualWinner) && actualWinner === pwTeam;
      const espnPoints = correct ? 10 * 2 ** (roundNo - 1) : 0;

      if (correct) roundCorrect += 1;
      roundPoints += espnPoints;

      bracket.push({
        Year: targetYear,
        Round: roundNo,
        Region: matchup.Region,
        Game: matchup.Game,
        PFSeed: matchup.PFSeed,
        PFTeam: matchup.PFTeam,
        PFScore: Math.round(predF * 10) / 10,
        PUSeed: matchup.PUSeed,
        PUTeam: matchup.PUTeam,
        PUScore: Math.round(predU * 10) / 10,
        PWTeam: pwTeam,
        PWSeed: pwSeed,
        ActualWinner: actualWinner,
        ActualMatchup: actual ? `${actual.afTeam} ${actual.afScore} - ${actual.auScore} ${actual.auTeam}` : "",
        Correct: correct,
        ESPN_Score: espnPoints,
      });

      winners.push({ seed: pwSeed, team: pwTeam, region: matchup.Region });
    }

    roundSummary[roundNo] = {
      games: current.length,
      correct: roundCorrect,
      points: roundPoints,
    };

    if (roundNo === 6) break;

    const nextStart = NEXT_ROUND_GAME_START[roundNo];
    const nextRound = [];
    for (let i = 0; i < Math.floor(winners.length / 2); i += 1) {
      const a = winners[i * 2];
      const b = winners[i * 2 + 1];
      const aIsFav = a.seed <= b.seed;
      nextRound.push({
        Game: nextStart + i,
        Round: roundNo + 1,
        Region: roundNo < 4 ? a.region : "FF",
        PFSeed: aIsFav ? a.seed : b.seed,
        PFTeam: aIsFav ? a.team : b.team,
        PUSeed: aIsFav ? b.seed : a.seed,
        PUTeam: aIsFav ? b.team : a.team,
      });
    }
    current = nextRound;
  }

  // Compute top margin drivers (standardized weight for PFScore - PUScore)
  const featureWeights = featureNames
    .map((name, idx) => ({
      feature: name,
      coefF: modelF.coef[idx],
      coefU: modelU.coef[idx],
      marginCoef: modelF.coef[idx] - modelU.coef[idx],
    }))
    .sort((a, b) => Math.abs(b.marginCoef) - Math.abs(a.marginCoef));

  const totalEspn = bracket.reduce((sum, g) => sum + g.ESPN_Score, 0);
  const totalCorrect = bracket.filter((g) => g.Correct).length;
  const finalGame = bracket.find((g) => g.Round === 6);
  const actualChamp = actualByGame.get(63)?.winner || null;

  return {
    targetYear,
    trainYears: Array.from(trainYearsSet).sort((a, b) => a - b),
    trainGameCount: X.length,
    featureCount: featureNames.length,
    alpha: Number(alpha),
    totalEspn,
    totalCorrect,
    totalGames: bracket.length,
    predictedChampion: finalGame ? { team: finalGame.PWTeam, seed: finalGame.PWSeed } : null,
    actualChampion: actualChamp,
    roundSummary,
    bracket,
    featureWeights,
  };
}
