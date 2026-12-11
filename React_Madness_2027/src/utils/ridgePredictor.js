/**
 * Pure-JS ML modeling engine for NCAA Tournament bracket prediction:
 *   - Symmetric Difference Features (Stat_A - Stat_B) with 2x symmetry augmentation
 *   - Derived Scoring_Margin plus automatic Est_DRtg / Est_NetRtg fallback when DRtg is absent
 *   - StandardScaler + L2 Logistic Regression (exact Newton-Raphson / IRLS)
 *   - StandardScaler + Ridge Regression (point margin or 2-score legacy)
 *   - Ensemble blending calibrated LogReg & Ridge win probabilities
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

export const MODEL_MODES = [
  { id: "ensemble", label: "Ensemble (LogReg + Ridge)" },
  { id: "logreg", label: "Logistic Regression (Win %)" },
  { id: "ridge_diff", label: "Symmetric Ridge (Margin)" },
  { id: "ridge_scores", label: "2-Score Ridge (Legacy)" },
];

const NON_FEATURE_COLUMNS = new Set(["Year", "Rk", "School", "Made_NCAA"]);
const NEXT_ROUND_GAME_START = { 1: 33, 2: 49, 3: 57, 4: 61, 5: 63 };

function sigmoid(z) {
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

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

function standardizeMatrix(X) {
  const n = X.length;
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

  const Z = new Array(n);
  for (let i = 0; i < n; i += 1) {
    const zRow = new Float64Array(p);
    const xRow = X[i];
    for (let j = 0; j < p; j += 1) {
      zRow[j] = (xRow[j] - meanX[j]) / stdX[j];
    }
    Z[i] = zRow;
  }

  return { meanX, stdX, Z };
}

/**
 * Fit StandardScaler + Ridge(alpha) matching sklearn.pipeline.make_pipeline(StandardScaler(), Ridge(alpha)).
 */
export function fitStandardizedRidge(X, y, alpha = 10.0) {
  const n = X.length;
  if (n === 0) throw new Error("Cannot fit Ridge regression on empty training data.");
  const p = X[0].length;
  const { meanX, stdX, Z } = standardizeMatrix(X);

  let meanY = 0;
  for (let i = 0; i < n; i += 1) meanY += y[i];
  meanY /= n;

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
    for (let k = 0; k < j; k += 1) A[j][k] = A[k][j];
  }

  const coef = solveLinearSystem(A, rhs);

  // Compute training residual std for converting predicted margins into probabilities
  let sqErr = 0;
  for (let i = 0; i < n; i += 1) {
    const z = Z[i];
    let pred = meanY;
    for (let j = 0; j < p; j += 1) pred += z[j] * coef[j];
    const err = y[i] - pred;
    sqErr += err * err;
  }
  const residualStd = Math.sqrt(sqErr / Math.max(1, n));

  return {
    alpha: Number(alpha),
    meanX,
    stdX,
    intercept: meanY,
    coef,
    residualStd,
    predictRow(xRow) {
      let pred = meanY;
      for (let j = 0; j < p; j += 1) {
        pred += ((xRow[j] - meanX[j]) / stdX[j]) * coef[j];
      }
      return pred;
    },
  };
}

/**
 * Fit StandardScaler + L2 Logistic Regression (C = 1 / alpha) via Newton-Raphson / IRLS.
 * Minimizes: sum_i log(1 + exp(-y_i' (w^T z_i + b))) + 0.5 * alpha * ||w||^2
 * Matches sklearn LogisticRegression(C = 1 / alpha, penalty="l2") to < 1e-6.
 */
export function fitStandardizedLogReg(X, y, alpha = 10.0, maxIter = 25) {
  const n = X.length;
  if (n === 0) throw new Error("Cannot fit Logistic Regression on empty training data.");
  const p = X[0].length;
  const { meanX, stdX, Z } = standardizeMatrix(X);
  const lambda = Math.max(1e-6, Number(alpha));

  // Parameter vector [w_0..w_{p-1}, b] (intercept unpenalized)
  const w = new Array(p + 1).fill(0);

  for (let iter = 0; iter < maxIter; iter += 1) {
    const H = Array.from({ length: p + 1 }, () => new Array(p + 1).fill(0));
    const g = new Array(p + 1).fill(0);

    for (let i = 0; i < n; i += 1) {
      const z = Z[i];
      let eta = w[p];
      for (let j = 0; j < p; j += 1) eta += z[j] * w[j];
      const prob = sigmoid(eta);
      const diff = prob - y[i];
      const weight = Math.max(1e-9, prob * (1 - prob));

      for (let j = 0; j < p; j += 1) {
        const zj = z[j];
        g[j] += zj * diff;
        const wzj = weight * zj;
        for (let k = j; k < p; k += 1) {
          H[j][k] += wzj * z[k];
        }
        H[j][p] += wzj;
      }
      g[p] += diff;
      H[p][p] += weight;
    }

    for (let j = 0; j < p; j += 1) {
      g[j] += lambda * w[j];
      H[j][j] += lambda;
      for (let k = 0; k < j; k += 1) H[j][k] = H[k][j];
      H[p][j] = H[j][p];
    }

    const step = solveLinearSystem(H, g);
    let maxStep = 0;
    for (let j = 0; j <= p; j += 1) {
      w[j] -= step[j];
      const a = Math.abs(step[j]);
      if (a > maxStep) maxStep = a;
    }
    if (maxStep < 1e-7) break;
  }

  const coef = w.slice(0, p);
  const intercept = w[p];

  return {
    alpha: lambda,
    meanX,
    stdX,
    intercept,
    coef,
    predictProbaRow(xRow) {
      let eta = intercept;
      for (let j = 0; j < p; j += 1) {
        eta += ((xRow[j] - meanX[j]) / stdX[j]) * coef[j];
      }
      return sigmoid(eta);
    },
  };
}

function toNum(v) {
  if (v === "" || v === null || v === undefined) return 0;
  const n = Number(v);
  return Number.isFinite(n) ? n : 0;
}

/**
 * Enrich a team's stats row with Scoring_Margin and derived DRtg/NetRtg fallback
 * if DRtg/NetRtg aren't present in AllSchoolStats.csv.
 */
function getEnrichedStat(row, col) {
  if (!row) return 0;
  if (col === "Scoring_Margin") {
    return toNum(row["Tm."]) - toNum(row["Opp."]);
  }
  if (col === "Est_DRtg") {
    if (row.DRtg !== undefined && row.DRtg !== "") return toNum(row.DRtg);
    const pace = toNum(row.Pace);
    const mp = row.MP !== undefined && row.MP !== "" ? toNum(row.MP) : 40;
    const opp = toNum(row["Opp."]);
    return pace > 0 && mp > 0 ? (opp / (pace * (mp / 40))) * 100 : 100;
  }
  if (col === "Est_NetRtg") {
    if (row.NetRtg !== undefined && row.NetRtg !== "") return toNum(row.NetRtg);
    return toNum(row.ORtg) - getEnrichedStat(row, "Est_DRtg");
  }
  return toNum(row[col]);
}

/**
 * Determine numeric stat columns from AllSchoolStats rows, plus derived metrics.
 */
export function getStatFeatureColumns(allStatsColumns, { excludeRecordCols = false } = {}) {
  const cols = allStatsColumns.filter((col) => {
    if (NON_FEATURE_COLUMNS.has(col)) return false;
    if (excludeRecordCols && RECORD_COLUMNS.has(col)) return false;
    return true;
  });

  if (allStatsColumns.includes("Tm.") && allStatsColumns.includes("Opp.") && !cols.includes("Scoring_Margin")) {
    cols.push("Scoring_Margin");
  }
  if (!allStatsColumns.includes("DRtg") && allStatsColumns.includes("Pace") && allStatsColumns.includes("Opp.")) {
    cols.push("Est_DRtg");
  }
  if (!allStatsColumns.includes("NetRtg") && allStatsColumns.includes("ORtg")) {
    cols.push("Est_NetRtg");
  }
  return cols;
}

function buildTwoScoreVector(statCols, fStats, uStats, pfSeed, puSeed) {
  const vec = [];
  for (const col of statCols) vec.push(getEnrichedStat(fStats, col));
  for (const col of statCols) vec.push(getEnrichedStat(uStats, col));
  vec.push(pfSeed);
  vec.push(puSeed);
  vec.push(Math.abs(pfSeed - puSeed));
  vec.push(Math.min(pfSeed, puSeed));
  return vec;
}

function buildSymmetricDiffVector(statCols, aStats, bStats, aSeed, bSeed) {
  const vec = [];
  for (const col of statCols) {
    vec.push(getEnrichedStat(aStats, col) - getEnrichedStat(bStats, col));
  }
  vec.push(aSeed - bSeed);
  return vec;
}

function buildTotalPointsVector(statCols, aStats, bStats) {
  // Symmetric sum features (invariant to swapping Team A and Team B) for realistic total points
  const keys = ["Tm.", "Opp.", "Pace", "ORtg", "DRtg", "Est_DRtg", "eFG%", "Opp_eFG%", "TOV%", "Opp_TOV%"].filter(
    (k) => statCols.includes(k)
  );
  return keys.map((k) => getEnrichedStat(aStats, k) + getEnrichedStat(bStats, k));
}

/**
 * Train selected model on seasons in [trainStartYear..trainEndYear] (excluding targetYear)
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
  modelMode = "ensemble", // "ensemble" | "logreg" | "ridge_diff" | "ridge_scores"
}) {
  const statCols = getStatFeatureColumns(allStatsColumns, { excludeRecordCols });

  const trainGames = games.filter(
    (g) =>
      g.Game >= 1 &&
      g.Year >= trainStartYear &&
      g.Year <= trainEndYear &&
      g.Year !== targetYear &&
      g.AFScore !== null &&
      g.AUScore !== null
  );

  const validTrain = [];
  const trainYearsSet = new Set();
  for (const g of trainGames) {
    const fStats = statsIndex.get(`${g.Year}||${g.AFTeam}`);
    const uStats = statsIndex.get(`${g.Year}||${g.AUTeam}`);
    if (!fStats || !uStats) continue;
    validTrain.push({ g, fStats, uStats });
    trainYearsSet.add(g.Year);
  }

  if (validTrain.length < 10) {
    throw new Error(
      `Not enough historical games with matching school stats in ${trainStartYear}–${trainEndYear} (found ${validTrain.length}).`
    );
  }

  let featureNames = [];
  let featureWeights = [];
  let predictMatchup;
  let effectiveTrainRows = validTrain.length;

  if (modelMode === "ridge_scores") {
    featureNames = [
      ...statCols.map((c) => `F_${c}`),
      ...statCols.map((c) => `U_${c}`),
      "PFSeed",
      "PUSeed",
      "seed_diff",
      "higher_seed",
    ];
    const X = [];
    const yF = [];
    const yU = [];
    for (const { g, fStats, uStats } of validTrain) {
      X.push(buildTwoScoreVector(statCols, fStats, uStats, g.AFSeed, g.AUSeed));
      yF.push(g.AFScore);
      yU.push(g.AUScore);
    }
    const modelF = fitStandardizedRidge(X, yF, alpha);
    const modelU = fitStandardizedRidge(X, yU, alpha);
    const marginScale = Math.max(6, Math.hypot(modelF.residualStd, modelU.residualStd) * 0.6);

    featureWeights = featureNames
      .map((name, idx) => ({
        feature: name,
        marginCoef: modelF.coef[idx] - modelU.coef[idx],
      }))
      .sort((a, b) => Math.abs(b.marginCoef) - Math.abs(a.marginCoef));

    predictMatchup = (fStats, uStats, pfSeed, puSeed) => {
      const vec = buildTwoScoreVector(statCols, fStats, uStats, pfSeed, puSeed);
      const predF = modelF.predictRow(vec);
      const predU = modelU.predictRow(vec);
      const margin = predF - predU;
      const winProbF = sigmoid(margin / marginScale);
      return { predF, predU, winProbF, wonF: predF >= predU };
    };
  } else {
    // Symmetric difference features + 2x symmetry augmentation
    featureNames = [...statCols.map((c) => `Δ${c}`), "ΔSeed"];
    const XDiff = [];
    const yMargin = [];
    const yWin = [];
    const XTotal = [];
    const yTotal = [];

    for (const { g, fStats, uStats } of validTrain) {
      const diff = buildSymmetricDiffVector(statCols, fStats, uStats, g.AFSeed, g.AUSeed);
      const negDiff = diff.map((v) => -v);
      const margin = g.AFScore - g.AUScore;
      const won = margin >= 0 ? 1 : 0;

      XDiff.push(diff);
      yMargin.push(margin);
      yWin.push(won);

      XDiff.push(negDiff);
      yMargin.push(-margin);
      yWin.push(1 - won);

      XTotal.push(buildTotalPointsVector(statCols, fStats, uStats));
      yTotal.push(g.AFScore + g.AUScore);
    }
    effectiveTrainRows = XDiff.length;

    const totalModel =
      XTotal[0].length > 0 ? fitStandardizedRidge(XTotal, yTotal, Math.max(10, Number(alpha))) : null;
    const meanTotal = yTotal.reduce((a, b) => a + b, 0) / yTotal.length;

    const ridgeMargin =
      modelMode === "ridge_diff" || modelMode === "ensemble"
        ? fitStandardizedRidge(XDiff, yMargin, alpha)
        : null;
    const logReg =
      modelMode === "logreg" || modelMode === "ensemble"
        ? fitStandardizedLogReg(XDiff, yWin, alpha)
        : null;

    // Logistic scale factor calibrated to training margin residual std: s = std * sqrt(3) / pi
    const ridgeProbScale = ridgeMargin
      ? Math.max(5.5, (ridgeMargin.residualStd * Math.sqrt(3)) / Math.PI)
      : 7.5;

    if (modelMode === "logreg") {
      featureWeights = featureNames
        .map((name, idx) => ({ feature: name, marginCoef: logReg.coef[idx] }))
        .sort((a, b) => Math.abs(b.marginCoef) - Math.abs(a.marginCoef));
    } else if (modelMode === "ridge_diff") {
      featureWeights = featureNames
        .map((name, idx) => ({ feature: name, marginCoef: ridgeMargin.coef[idx] }))
        .sort((a, b) => Math.abs(b.marginCoef) - Math.abs(a.marginCoef));
    } else {
      // Ensemble combined standardized driver (average of LogReg log-odds coef + scaled Ridge margin coef)
      featureWeights = featureNames
        .map((name, idx) => ({
          feature: name,
          marginCoef: 0.5 * logReg.coef[idx] + 0.5 * (ridgeMargin.coef[idx] / ridgeProbScale),
        }))
        .sort((a, b) => Math.abs(b.marginCoef) - Math.abs(a.marginCoef));
    }

    predictMatchup = (fStats, uStats, pfSeed, puSeed) => {
      const diff = buildSymmetricDiffVector(statCols, fStats, uStats, pfSeed, puSeed);
      const totalPts = totalModel
        ? totalModel.predictRow(buildTotalPointsVector(statCols, fStats, uStats))
        : meanTotal;

      let winProbF = 0.5;
      let margin = 0;

      if (modelMode === "logreg") {
        winProbF = logReg.predictProbaRow(diff);
        const clamped = Math.min(0.995, Math.max(0.005, winProbF));
        margin = Math.log(clamped / (1 - clamped)) * ridgeProbScale;
      } else if (modelMode === "ridge_diff") {
        margin = ridgeMargin.predictRow(diff);
        winProbF = sigmoid(margin / ridgeProbScale);
      } else {
        const pLog = logReg.predictProbaRow(diff);
        const mRidge = ridgeMargin.predictRow(diff);
        const pRidge = sigmoid(mRidge / ridgeProbScale);
        winProbF = 0.5 * pLog + 0.5 * pRidge;
        const clamped = Math.min(0.995, Math.max(0.005, winProbF));
        const mLog = Math.log(clamped / (1 - clamped)) * ridgeProbScale;
        margin = 0.5 * mLog + 0.5 * mRidge;
      }

      const predF = (totalPts + margin) / 2;
      const predU = (totalPts - margin) / 2;
      return { predF, predU, winProbF, wonF: winProbF >= 0.5 };
    };
  }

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
      const { predF, predU, winProbF, wonF } = predictMatchup(
        fStats,
        uStats,
        matchup.PFSeed,
        matchup.PUSeed
      );

      const pwTeam = wonF ? matchup.PFTeam : matchup.PUTeam;
      const pwSeed = wonF ? matchup.PFSeed : matchup.PUSeed;
      const winProb = wonF ? winProbF : 1 - winProbF;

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
        WinProb: Math.round(winProb * 1000) / 10, // e.g., 74.3 (%)
        ActualWinner: actualWinner,
        ActualMatchup: actual
          ? `${actual.afTeam} ${actual.afScore} - ${actual.auScore} ${actual.auTeam}`
          : "",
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

  const totalEspn = bracket.reduce((sum, g) => sum + g.ESPN_Score, 0);
  const totalCorrect = bracket.filter((g) => g.Correct).length;
  const finalGame = bracket.find((g) => g.Round === 6);
  const actualChamp = actualByGame.get(63)?.winner || null;

  return {
    modelMode,
    targetYear,
    trainYears: Array.from(trainYearsSet).sort((a, b) => a - b),
    trainGameCount: validTrain.length,
    effectiveTrainRows,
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
