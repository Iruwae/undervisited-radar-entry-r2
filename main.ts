// Undervisited Radar r2 — OLS v4 + GBM rank-average ensemble.
// Reads one snapshot, writes {"ranked": [...]}. Stdlib only, no RNG,
// no time, no network: same input bytes -> same output bytes.
import * as fs from "node:fs";
import * as path from "node:path";

type Game = {
  id: string;
  name: string;
  creator: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

type Weights = {
  features: string[];
  mu: number[];
  sd: number[];
  weights: number[];
  intercept: number;
  sigma: number;
};

type Gbm = {
  base: number;
  lr: number;
  sigma_gbm: number;
  trees: any[];
};

function loadJson(p: string): any {
  return JSON.parse(fs.readFileSync(p, "utf8"));
}

function findDataFile(name: string): string {
  const botDir = process.env.MAKEFUN_BOT_DIR ?? "/bot";
  const inBot = path.join(botDir, name);
  if (fs.existsSync(inBot)) return inBot;
  return path.join(".", name);
}

// OLS slope of ln(v) against t, over the (t, v) pairs with v > 0 only.
function olsSlope(ts: number[], vals: number[]): number {
  let n = 0;
  let st = 0;
  let sl = 0;
  let stt = 0;
  let stl = 0;
  for (let i = 0; i < ts.length; i++) {
    const v = vals[i];
    if (v > 0) {
      const t = ts[i];
      const lv = Math.log(v);
      n++;
      st += t;
      sl += lv;
      stt += t * t;
      stl += t * lv;
    }
  }
  if (n < 2) return 0;
  const den = n * stt - st * st;
  if (den === 0) return 0;
  return (n * stl - st * sl) / den;
}

function range(n: number): number[] {
  const out: number[] = [];
  for (let i = 0; i < n; i++) out.push(i);
  return out;
}

// Week drift, computed once per snapshot (section 6.2).
function computeDrift(games: Game[]): number {
  let n = 0;
  for (const g of games) n = Math.max(n, g.daily_visits.length);
  if (n < 6) return 1.0;
  const days: number[] = new Array(n).fill(0);
  for (const g of games) {
    const d = g.daily_visits;
    for (let j = 0; j < d.length; j++) days[j] += d[j];
  }
  let first = 0;
  let last = 0;
  for (let j = 0; j < 3; j++) first += days[j];
  for (let j = n - 3; j < n; j++) last += days[j];
  return last / 3.0 / Math.max(first / 3.0, 1.0);
}

// The 27 features of section 6.4, in exact order.
function gameFeatures(g: Game, drift: number): number[] {
  const d = g.daily_visits;
  const L = d.length;
  const visits = g.visits;
  const last1 = d[L - 1];
  let last3sum = 0;
  for (let i = L - 3; i < L; i++) last3sum += d[i];
  const last3mean = last3sum / 3.0;
  let last7sum = 0;
  for (let i = Math.max(0, L - 7); i < L; i++) last7sum += d[i];
  const last7mean = last7sum / Math.min(7, L);
  let nz = 0;
  for (const v of d) if (v > 0) nz++;
  const favr = visits ? g.favorites / visits : 0;

  const slope14 = olsSlope(range(L), d);
  const slope7 = olsSlope(range(7), d.slice(-7));
  const nzVals = d.filter((v) => v > 0).sort((a, b) => a - b);
  const med = nzVals.length ? nzVals[Math.floor(nzVals.length / 2)] : 1;
  const cap = 3 * med;
  const dw = d.map((v) => Math.min(v, cap));
  const slopeW = olsSlope(range(L), dw);

  let mom3 = 0;
  let last3nz = 0;
  for (let i = L - 3; i < L; i++) if (d[i] > 0) last3nz++;
  if (last3nz >= 2 && d[L - 3] > 0) {
    mom3 = Math.log(Math.max(last1, 1) / Math.max(d[L - 3], 1)) / 2.0;
  }

  const seq = d.filter((v) => v > 0);
  let consist = 0.5;
  if (seq.length >= 3) {
    const a = seq.slice(Math.max(0, seq.length - 8), seq.length - 1);
    const b = seq.slice(Math.max(0, seq.length - 7), seq.length);
    let inc = 0;
    const m = Math.min(a.length, b.length);
    for (let i = 0; i < m; i++) if (b[i] > a[i]) inc++;
    consist = inc / Math.max(a.length, 1);
  }

  const shrink = nz / (nz + 3.0);
  const logLast3 = Math.log(1.0 + last3mean);
  const logVisits = Math.log(Math.max(visits, 1));
  const age = g.days_since_release;
  const runway = Math.max(0, 60 - age);
  const rw30 = Math.min(runway, 30);
  const newness = Math.max(0, 1.0 - nz / 7.0);
  const sess = g.avg_session_min;
  let dmax = 0;
  for (const v of d) if (v > dmax) dmax = v;

  return [
    logLast3,
    logVisits,
    slope14 * shrink,
    slope7 * shrink,
    last3mean / Math.max(last7mean, 1.0),
    favr,
    sess,
    age,
    dmax / Math.max(last3mean, 1.0),
    nz / 14.0,
    drift,
    logLast3 * slope14,
    Math.log(Math.max(100000 - visits, 1)),
    runway,
    (slope14 * rw30) / 30.0,
    logLast3 + slope14 * rw30,
    newness,
    logLast3 * newness,
    last3sum / Math.max(visits, 1),
    (logLast3 * rw30) / 30.0,
    sess * newness,
    favr * newness,
    Math.log(1.0 + last1) * newness,
    slopeW,
    slopeW * shrink,
    mom3,
    consist,
  ];
}

function isCandidate(g: Game): boolean {
  return g.visits < 25000 && g.days_since_release <= 60;
}

function kByDrift(drift: number): number {
  if (drift < 1.08) return 0;
  if (drift < 1.28) return 3;
  if (drift < 1.48) return 6;
  return 10;
}

// Predicted log visits after 30 days from the OLS model (section 6.5).
function olsPlo(w: Weights, feats: number[], visits: number): number {
  let pred = w.intercept;
  for (let i = 0; i < 27; i++) {
    const z = (feats[i] - w.mu[i]) / w.sd[i];
    pred += w.weights[i] * z;
  }
  return Math.log(Math.max(visits, 1)) + pred;
}

// One depth-2 tree: a leaf is [value]; an inner node is
// [feature, threshold, left, right]. Go left when value <= threshold.
function treePredict(tree: any, x: number[]): number {
  let node: any = tree;
  while (node.length > 1) {
    node = x[node[0]] <= node[1] ? node[2] : node[3];
  }
  return node[0];
}

// GBM prediction: base + lr * (sum of the 200 tree predictions).
function gbmPlo(m: Gbm, feats: number[], visits: number): number {
  let pred = m.base;
  for (const tree of m.trees) pred += m.lr * treePredict(tree, feats);
  return Math.log(Math.max(visits, 1)) + pred;
}

// 0-based rank of each row in an order by score desc, ties by id asc.
function ranks(scores: number[], ids: string[]): number[] {
  const order = scores
    .map((_, i) => i)
    .sort((a, b) => {
      if (scores[b] !== scores[a]) return scores[b] - scores[a];
      return ids[a] < ids[b] ? -1 : ids[a] > ids[b] ? 1 : 0;
    });
  const rank: number[] = new Array(ids.length);
  for (let pos = 0; pos < order.length; pos++) rank[order[pos]] = pos;
  return rank;
}

function main(): void {
  // Input discovery: argv[2] wins; else the single *.in in the input dir.
  let inputPath = process.argv[2] ?? "";
  let caseId = "";
  if (!inputPath) {
    const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
    const files = fs
      .readdirSync(inputDir)
      .filter((f) => f.endsWith(".in"))
      .sort();
    if (files.length === 0) throw new Error("no .in file in " + inputDir);
    inputPath = path.join(inputDir, files[0]);
    caseId = files[0].slice(0, -3);
  } else {
    caseId = path.basename(inputPath).replace(/\.in$/, "");
  }

  const snap = loadJson(inputPath) as { games: Game[] };
  const games = snap.games;
  const drift = computeDrift(games);
  const weights = loadJson(findDataFile("weights.json")) as Weights;
  const gbm = loadJson(findDataFile("gbm.json")) as Gbm;

  const cands: Game[] = [];
  const feats: number[][] = [];
  for (const g of games) {
    if (!isCandidate(g)) continue;
    cands.push(g);
    feats.push(gameFeatures(g, drift));
  }

  const k = kByDrift(drift);
  let ranked: string[] = [];
  if (k > 0 && cands.length > 0) {
    const ids = cands.map((g) => g.id);
    const ploO: number[] = [];
    const ploG: number[] = [];
    for (let i = 0; i < cands.length; i++) {
      ploO.push(olsPlo(weights, feats[i], cands[i].visits));
      ploG.push(gbmPlo(gbm, feats[i], cands[i].visits));
    }
    const ro = ranks(ploO, ids);
    const rg = ranks(ploG, ids);
    const order = ids
      .map((_, i) => i)
      .sort((a, b) => {
        const sa = ro[a] + rg[a];
        const sb = ro[b] + rg[b];
        if (sa !== sb) return sa - sb;
        return ids[a] < ids[b] ? -1 : ids[a] > ids[b] ? 1 : 0;
      });
    ranked = order.slice(0, k).map((i) => ids[i]);
  }

  // Output: write only the one file inside the output dir; never touch
  // the directory itself (it is root-owned in the grader).
  let outPath = process.argv[3] ?? "";
  if (!outPath) {
    const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
    outPath = path.join(outDir, caseId + ".out");
  }
  fs.writeFileSync(outPath, JSON.stringify({ ranked }) + "\n", {
    encoding: "utf8",
    mode: 0o644,
  });
}

main();
