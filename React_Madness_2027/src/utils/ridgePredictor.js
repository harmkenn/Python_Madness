/**
 * Pure-JS ML modeling & Monte Carlo simulation engine for NCAA Tournament brackets:
 *   - Symmetric Difference Features (Stat_A - Stat_B) with 2x symmetry augmentation
 *   - Derived Scoring_Margin plus automatic Est_DRtg / Est_NetRtg fallback when DRtg is absent
 *   - StandardScaler + L2 Logistic Regression (exact Newton-Raphson / IRLS)
 *   - StandardScaler + Ridge Regression (point margin or 2-score legacy)
 *   - Ensemble blending calibrated LogReg & Ridge win probabilities
 *   - Seeded stochastic bracket simulation (Gaussian Score Variation & Probability Sampling)
 *   - Fast Monte Carlo multi-bracket odds & ESPN distribution engine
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

function logit(p) {
  const clamped = Math.min(0.999, Math.max(0.001, p));
  return Math.log(clamped / (1 - clamped));
}

/**
 * Fast, reproducible seeded PRNG (Mulberry32).
 */
export function createRng(seed = 42) {
  let a = (Number(seed) >>> 0) || 1;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Standard Normal N(0, 1) sample via Box-Muller transform.
 */
function sampleGaussian(rng) {
  let u1 = rng();
  const u2 = rng();
  if (u1 < 1e-12) u1 = 1e-12;
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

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

export function fitStandardizedLogReg(X, y, alpha = 10.0, maxIter = 25) {
  const n = X.length;
  if (n === 0) throw new Error("Cannot fit Logistic Regression on empty training data.");
  const p = X[0].length;
  const { meanX, stdX, Z } = standardizeMatrix(X);
  const lambda = Math.max(1e-6, Number(alpha));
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
  const keys = ["Tm.", "Opp.", "Pace", "ORtg", "DRtg", "Est_DRtg", "eFG%", "Opp_eFG%", "TOV%", "Opp_TOV%"].filter(
    (k) => statCols.includes(k)
  );
  return keys.map((k) => getEnrichedStat(aStats, k) + getEnrichedStat(bStats, k));
}

/**
 * Fit the selected model once and return a reusable bundle with memoized matchup lookup.
 */
export function trainBracketModel({
  games,
  allStatsColumns,
  statsIndex,
  targetYear = 2026,
  trainStartYear = 2021,
  trainEndYear = 2025,
  alpha = 10.0,
  excludeRecordCols = false,
  modelMode = "ensemble",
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
        margin = logit(winProbF) * ridgeProbScale;
      } else if (modelMode === "ridge_diff") {
        margin = ridgeMargin.predictRow(diff);
        winProbF = sigmoid(margin / ridgeProbScale);
      } else {
        const pLog = logReg.predictProbaRow(diff);
        const mRidge = ridgeMargin.predictRow(diff);
        const pRidge = sigmoid(mRidge / ridgeProbScale);
        winProbF = 0.5 * pLog + 0.5 * pRidge;
        const mLog = logit(winProbF) * ridgeProbScale;
        margin = 0.5 * mLog + 0.5 * mRidge;
      }

      const predF = (totalPts + margin) / 2;
      const predU = (totalPts - margin) / 2;
      return { predF, predU, winProbF, wonF: winProbF >= 0.5 };
    };
  }

  const matchupCache = new Map();
  function predictMatchupCached(pfTeam, puTeam, pfSeed, puSeed) {
    const key = `${pfTeam}||${puTeam}||${pfSeed}||${puSeed}`;
    let cached = matchupCache.get(key);
    if (!cached) {
      const fStats = statsIndex.get(`${targetYear}||${pfTeam}`);
      const uStats = statsIndex.get(`${targetYear}||${puTeam}`);
      cached = predictMatchup(fStats, uStats, pfSeed, puSeed);
      matchupCache.set(key, cached);
    }
    return cached;
  }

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
    .sort((a, b) => a.Game - b.Game)
    .map((g) => ({
      Game: g.Game,
      Round: 1,
      Region: g.Region,
      PFSeed: g.AFSeed,
      PFTeam: g.AFTeam,
      PUSeed: g.AUSeed,
      PUTeam: g.AUTeam,
    }));

  if (round1.length === 0) {
    throw new Error(`No Round 1 tournament games found in FUHistory.csv for ${targetYear}.`);
  }

  return {
    modelMode,
    targetYear,
    trainYears: Array.from(trainYearsSet).sort((a, b) => a - b),
    trainGameCount: validTrain.length,
    effectiveTrainRows,
    featureCount: featureNames.length,
    alpha: Number(alpha),
    featureWeights,
    round1,
    actualByGame,
    actualChampion: actualByGame.get(63)?.winner || null,
    predictMatchupCached,
  };
}

/**
 * Simulate one full 6-round bracket from a trained model bundle.
 */
export function simulateBracketFromModel(
  trained,
  {
    variationMode = "none", // "none" | "score" | "prob"
    scoreSigma = 5.0,
    chaos = 1.0,
    progressive = false,
    seed = 42,
  } = {}
) {
  const rng = createRng(seed);
  let current = trained.round1;
  const bracket = [];
  const roundSummary = {};
  let upsetFlips = 0;

  for (let roundNo = 1; roundNo <= 6; roundNo += 1) {
    if (current.length === 0) break;

    const winners = [];
    let roundCorrect = 0;
    let roundPoints = 0;

    for (const matchup of current) {
      const base = trained.predictMatchupCached(
        matchup.PFTeam,
        matchup.PUTeam,
        matchup.PFSeed,
        matchup.PUSeed
      );

      const modelWinner = base.wonF ? matchup.PFTeam : matchup.PUTeam;
      let simF = base.predF;
      let simU = base.predU;
      let wonF = base.wonF;
      let effectiveProbF = base.winProbF;

      if (variationMode === "score" && scoreSigma > 0) {
        const sigmaRound = progressive ? scoreSigma + (roundNo - 1) * 1.5 : scoreSigma;
        simF = base.predF + sampleGaussian(rng) * sigmaRound;
        simU = base.predU + sampleGaussian(rng) * sigmaRound;
        wonF = Math.abs(simF - simU) < 1e-9 ? base.wonF : simF > simU;
      } else if (variationMode === "prob" && chaos > 0) {
        const temp = progressive ? chaos * (1 + 0.12 * (roundNo - 1)) : chaos;
        effectiveProbF = sigmoid(logit(base.winProbF) / temp);
        wonF = rng() < effectiveProbF;

        const total = base.predF + base.predU + sampleGaussian(rng) * 5.0;
        const baseMargin = base.predF - base.predU;
        let simMargin = baseMargin + sampleGaussian(rng) * (6.0 * temp);
        if (wonF && simMargin < 1) simMargin = 1 + Math.abs(sampleGaussian(rng)) * 4.0;
        if (!wonF && simMargin > -1) simMargin = -(1 + Math.abs(sampleGaussian(rng)) * 4.0);
        simF = (total + simMargin) / 2;
        simU = (total - simMargin) / 2;
      }

      const pwTeam = wonF ? matchup.PFTeam : matchup.PUTeam;
      const pwSeed = wonF ? matchup.PFSeed : matchup.PUSeed;
      const winProb = wonF ? effectiveProbF : 1 - effectiveProbF;
      const flipped = pwTeam !== modelWinner;
      if (flipped) upsetFlips += 1;

      const actual = trained.actualByGame.get(matchup.Game);
      const actualWinner = actual?.winner || null;
      const correct = Boolean(actualWinner) && actualWinner === pwTeam;
      const espnPoints = correct ? 10 * 2 ** (roundNo - 1) : 0;

      if (correct) roundCorrect += 1;
      roundPoints += espnPoints;

      bracket.push({
        Year: trained.targetYear,
        Round: roundNo,
        Region: matchup.Region,
        Game: matchup.Game,
        PFSeed: matchup.PFSeed,
        PFTeam: matchup.PFTeam,
        PFScore: Math.round(simF * 10) / 10,
        BasePFScore: Math.round(base.predF * 10) / 10,
        PUSeed: matchup.PUSeed,
        PUTeam: matchup.PUTeam,
        PUScore: Math.round(simU * 10) / 10,
        BasePUScore: Math.round(base.predU * 10) / 10,
        PWTeam: pwTeam,
        PWSeed: pwSeed,
        ModelWinner: modelWinner,
        Flipped: flipped,
        WinProb: Math.round(winProb * 1000) / 10,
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

  return {
    modelMode: trained.modelMode,
    targetYear: trained.targetYear,
    trainYears: trained.trainYears,
    trainGameCount: trained.trainGameCount,
    effectiveTrainRows: trained.effectiveTrainRows,
    featureCount: trained.featureCount,
    alpha: trained.alpha,
    seed,
    variationMode,
    upsetFlips,
    totalEspn,
    totalCorrect,
    totalGames: bracket.length,
    predictedChampion: finalGame ? { team: finalGame.PWTeam, seed: finalGame.PWSeed } : null,
    actualChampion: trained.actualChampion,
    roundSummary,
    bracket,
    featureWeights: trained.featureWeights,
  };
}

/**
 * Run N Monte Carlo bracket simulations and aggregate team advancement odds + ESPN score distribution.
 */
export function runMonteCarloSimulations(
  trained,
  {
    runs = 500,
    variationMode = "score",
    scoreSigma = 5.0,
    chaos = 1.0,
    progressive = false,
    baseSeed = 1000,
  } = {}
) {
  const n = Math.max(10, Math.min(2000, Number(runs) || 500));
  const teamStats = new Map();

  function touchTeam(team, seed) {
    let entry = teamStats.get(team);
    if (!entry) {
      entry = { team, seed, s16: 0, e8: 0, f4: 0, final: 0, champ: 0 };
      teamStats.set(team, entry);
    }
    return entry;
  }

  for (const g of trained.round1) {
    touchTeam(g.PFTeam, g.PFSeed);
    touchTeam(g.PUTeam, g.PUSeed);
  }

  const scores = [];
  let totalFlips = 0;
  let best = { espn: -1, seed: baseSeed, champion: null };
  let worst = { espn: Infinity, seed: baseSeed, champion: null };

  for (let i = 0; i < n; i += 1) {
    const simSeed = baseSeed + i;
    const sim = simulateBracketFromModel(trained, {
      variationMode,
      scoreSigma,
      chaos,
      progressive,
      seed: simSeed,
    });
    scores.push(sim.totalEspn);
    totalFlips += sim.upsetFlips;

    if (sim.totalEspn > best.espn) {
      best = { espn: sim.totalEspn, seed: simSeed, champion: sim.predictedChampion };
    }
    if (sim.totalEspn < worst.espn) {
      worst = { espn: sim.totalEspn, seed: simSeed, champion: sim.predictedChampion };
    }

    for (const g of sim.bracket) {
      if (g.Round === 2) {
        touchTeam(g.PWTeam, g.PWSeed).s16 += 1;
      } else if (g.Round === 3) {
        touchTeam(g.PWTeam, g.PWSeed).e8 += 1;
      } else if (g.Round === 4) {
        touchTeam(g.PWTeam, g.PWSeed).f4 += 1;
      } else if (g.Round === 5) {
        touchTeam(g.PWTeam, g.PWSeed).final += 1;
      } else if (g.Round === 6) {
        touchTeam(g.PWTeam, g.PWSeed).champ += 1;
      }
    }
  }

  const sortedScores = [...scores].sort((a, b) => a - b);
  const avgEspn = scores.reduce((a, b) => a + b, 0) / n;
  const medianEspn = sortedScores[Math.floor(n / 2)];
  const p90Espn = sortedScores[Math.floor(n * 0.9)];

  const teamOdds = Array.from(teamStats.values())
    .map((t) => ({
      ...t,
      s16Pct: (t.s16 / n) * 100,
      e8Pct: (t.e8 / n) * 100,
      f4Pct: (t.f4 / n) * 100,
      finalPct: (t.final / n) * 100,
      champPct: (t.champ / n) * 100,
    }))
    .filter((t) => t.s16 > 0)
    .sort(
      (a, b) =>
        b.champ - a.champ ||
        b.final - a.final ||
        b.f4 - a.f4 ||
        b.e8 - a.e8 ||
        b.s16 - a.s16
    );

  const uniqueChampions = teamOdds.filter((t) => t.champ > 0).length;

  return {
    runs: n,
    avgEspn: Math.round(avgEspn),
    medianEspn,
    p90Espn,
    best,
    worst,
    avgFlips: Math.round((totalFlips / n) * 10) / 10,
    uniqueChampions,
    teamOdds,
  };
}

/**
 * Convenience wrapper for deterministic prediction (used by PredictBracketPage).
 */
export function predictTournamentBracket(params) {
  const trained = trainBracketModel(params);
  return simulateBracketFromModel(trained, { variationMode: "none" });
}
