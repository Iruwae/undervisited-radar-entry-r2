#!/usr/bin/env python3
"""Train the Undervisited Radar r2 ensemble: pooled OLS v4 + GBM.

Build-time tool only (not part of grading). Fits both models on the 12
practice snapshots (p01..p12), sanity-checks the OLS fit against the
spec table, writes weights.json + gbm.json, and runs the honest
leave-one-week-out verification before main.ts is written.
"""

import json
import math
import os
import sys

import numpy as np

KIT = "/home/hatch/workspace/makefun/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit"
HERE = os.path.dirname(os.path.abspath(__file__))

FEATURES = [
    "log_last3", "log_visits", "slope14_shrunk", "slope7_shrunk",
    "accel", "favr", "sess", "age", "spike", "nz_frac", "drift",
    "lvl_x_slope", "log_need", "runway", "slope_runway", "proj_log",
    "newness", "launch_lvl", "recent_share", "last3_x_runway",
    "sess_x_new", "favr_x_new", "lvl_x_new", "slope_w",
    "slope_w_shrunk", "mom3", "consist",
]

# Spec table (section 6.7): feature, weight, mean, sd. Used only to verify
# the pooled OLS fit; the fitted values are what gets written out.
SPEC_TABLE = [
    ("log_last3", 0.2190, 5.2776, 1.2207),
    ("log_visits", -0.2209, 7.8533, 1.3507),
    ("slope14_shrunk", -1.1287, 0.0109, 0.0781),
    ("slope7_shrunk", 0.0106, 0.0095, 0.1033),
    ("accel", -0.2437, 1.2722, 0.5377),
    ("favr", 0.0416, 0.0531, 0.0305),
    ("sess", 0.0496, 13.9038, 7.7994),
    ("age", 0.0062, 19.6005, 14.4177),
    ("spike", -0.0491, 2.0136, 2.1252),
    ("nz_frac", 0.1525, 0.7642, 0.3337),
    ("drift", 0.1044, 1.3566, 0.3478),
    ("lvl_x_slope", 0.0122, 0.0877, 0.6750),
    ("log_need", 0.0532, 11.4567, 0.0662),
    ("runway", -0.0062, 40.3995, 14.4177),
    ("slope_runway", -0.1817, 0.0094, 0.1152),
    ("proj_log", -0.0955, 5.5602, 3.7739),
    ("newness", 0.3947, 0.1374, 0.2595),
    ("launch_lvl", -1.2933, 0.7498, 1.4145),
    ("recent_share", 0.7775, 0.3623, 0.3286),
    ("last3_x_runway", 0.0349, 4.8666, 1.5406),
    ("sess_x_new", 0.1122, 1.8571, 4.2687),
    ("favr_x_new", 0.0838, 0.0072, 0.0167),
    ("lvl_x_new", 0.9284, 0.7968, 1.5292),
    ("slope_w", -0.0479, 0.0104, 0.1151),
    ("slope_w_shrunk", 1.7203, 0.0083, 0.0742),
    ("mom3", 0.0498, 0.0075, 0.2345),
    ("consist", 0.0854, 0.4011, 0.2466),
]
SPEC_INTERCEPT = 1.4377
SPEC_SIGMA = 0.564


def ols_slope(ts, vals):
    """OLS slope of ln(v) against t over the (t, v) pairs with v > 0."""
    pairs = [(t, math.log(v)) for t, v in zip(ts, vals) if v > 0]
    n = len(pairs)
    if n < 2:
        return 0.0
    st = sum(t for t, _ in pairs)
    sl = sum(l for _, l in pairs)
    stt = sum(t * t for t, _ in pairs)
    stl = sum(t * l for t, l in pairs)
    den = n * stt - st * st
    if den == 0:
        return 0.0
    return (n * stl - st * sl) / den


def compute_drift(games):
    """Week drift (section 6.2), computed once per snapshot."""
    n = max((len(g["daily_visits"]) for g in games), default=0)
    if n < 6:
        return 1.0
    days = [0] * n
    for g in games:
        d = g["daily_visits"]
        for j, v in enumerate(d):
            days[j] += v
    first = sum(days[0:3]) / 3.0
    last = sum(days[n - 3:n]) / 3.0
    return last / max(first, 1.0)


def game_features(g, drift):
    """The 27 features of section 6.4, in exact order."""
    d = g["daily_visits"]
    L = len(d)
    visits = g["visits"]
    last1 = d[L - 1]
    last3mean = sum(d[-3:]) / 3.0
    last7mean = sum(d[-7:]) / min(7, L)
    nz = sum(1 for v in d if v > 0)
    favr = g["favorites"] / visits if visits else 0.0

    slope14 = ols_slope(range(L), d)
    slope7 = ols_slope(range(7), d[-7:])
    nz_vals = sorted(v for v in d if v > 0)
    if nz_vals:
        med = nz_vals[len(nz_vals) // 2]
    else:
        med = 1
    cap = 3 * med
    dw = [min(v, cap) for v in d]
    slope_w = ols_slope(range(L), dw)

    if len([v for v in d[-3:] if v > 0]) >= 2 and d[L - 3] > 0:
        mom3 = math.log(max(last1, 1) / max(d[L - 3], 1)) / 2.0
    else:
        mom3 = 0.0

    seq = [v for v in d if v > 0]
    if len(seq) >= 3:
        a = seq[max(0, len(seq) - 8):len(seq) - 1]
        b = seq[max(0, len(seq) - 7):len(seq)]
        inc = sum(1 for x, y in zip(a, b) if y > x)
        consist = inc / max(len(a), 1)
    else:
        consist = 0.5

    shrink = nz / (nz + 3.0)
    log_last3 = math.log(1.0 + last3mean)
    log_visits = math.log(max(visits, 1))
    age = g["days_since_release"]
    runway = max(0, 60 - age)
    rw30 = min(runway, 30)
    newness = max(0.0, 1.0 - nz / 7.0)
    sess = g["avg_session_min"]

    return [
        log_last3,
        log_visits,
        slope14 * shrink,
        slope7 * shrink,
        last3mean / max(last7mean, 1.0),
        favr,
        sess,
        age,
        max(d) / max(last3mean, 1.0),
        nz / 14.0,
        drift,
        log_last3 * slope14,
        math.log(max(100000 - visits, 1)),
        runway,
        slope14 * rw30 / 30.0,
        log_last3 + slope14 * rw30,
        newness,
        log_last3 * newness,
        sum(d[-3:]) / max(visits, 1),
        log_last3 * rw30 / 30.0,
        sess * newness,
        favr * newness,
        math.log(1.0 + last1) * newness,
        slope_w,
        slope_w * shrink,
        mom3,
        consist,
    ]


def is_candidate(g):
    return g["visits"] < 25000 and g["days_since_release"] <= 60


def load_week(wid):
    """Load one practice week: snapshot + reference outcomes/breakouts."""
    with open(os.path.join(KIT, "examples", "input", wid + ".in")) as f:
        snap = json.load(f)
    with open(os.path.join(KIT, "examples", "reference", wid + ".out")) as f:
        ref = json.load(f)
    games = snap["games"]
    drift = compute_drift(games)
    rows = []
    for g in games:
        if not is_candidate(g):
            continue
        out = ref["outcomes"].get(g["id"])
        if out is None or out <= 0:
            continue
        y = math.log(out / g["visits"])
        rows.append((g["id"], game_features(g, drift), y, g["visits"]))
    return drift, rows, ref["breakouts"]


def k_by_drift(drift):
    if drift < 1.08:
        return 0
    if drift < 1.28:
        return 3
    if drift < 1.48:
        return 6
    return 10


def ndcg_score(picks, breakouts):
    """nDCG rule from the spec (section 8e)."""
    bset = set(breakouts)
    if not breakouts:
        return 1.0 if not picks else 0.0
    if not picks:
        return 0.0
    m = max(len(picks), min(len(breakouts), 10))
    denom = sum(1.0 / math.log2(i + 2) for i in range(m))
    gain = sum(1.0 / math.log2(i + 2)
               for i, p in enumerate(picks) if p in bset)
    return gain / denom

# ---------------------------------------------------------------- OLS ---

def fit_ols(X, y, ridge=3.0):
    """Pooled OLS: population standardisation, ridge l2 = 3.0."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)  # population std (divide by n)
    sd = np.where(sd == 0, 1.0, sd)
    Z = (X - mu) / sd
    yc = y - y.mean()
    A = Z.T @ Z + ridge * np.eye(X.shape[1])
    w = np.linalg.solve(A, Z.T @ yc)
    return {"mu": mu, "sd": sd, "weights": w,
            "intercept": float(y.mean())}


def check_ols(fit):
    """Sanity-check the pooled fit against the section 6.7 table."""
    worst = 0.0
    worst_name = ""
    for i, (name, w, mu, sd) in enumerate(SPEC_TABLE):
        for label, got, want in (("w", fit["weights"][i], w),
                                 ("mu", fit["mu"][i], mu),
                                 ("sd", fit["sd"][i], sd)):
            diff = abs(float(got) - want)
            if diff > worst:
                worst, worst_name = diff, "%s.%s" % (name, label)
    diff_i = abs(fit["intercept"] - SPEC_INTERCEPT)
    if diff_i > worst:
        worst, worst_name = diff_i, "intercept"
    print("OLS check vs spec table: max abs diff %.6f (%s)" % (worst, worst_name))
    if worst >= 0.001:
        print("FATAL: OLS fit differs from the spec table by >= 0.001.")
        print("Feature code differs from spec - stopping.")
        sys.exit(1)


# ---------------------------------------------------------------- GBM ---

MIN_LEAF = 20
MAX_POS = 32
GAIN_THRESH = 1e-12
N_ROUNDS = 200
LR = 0.05


def _fit_node(X, r, idx, depth):
    """Fit one depth-2 regression tree node (section 6.8)."""
    node_r = r[idx]
    leaf_val = float(node_r.mean())
    n = len(idx)
    if depth == 0 or n < 2 * MIN_LEAF:
        return [leaf_val]
    total = float(node_r.sum())
    total2 = float((node_r * node_r).sum())
    sse_tot = total2 - total * total / n
    best_gain = 0.0
    best = None  # (feature, threshold, left_idx, right_idx)
    for j in range(X.shape[1]):
        col = X[idx, j]
        order = np.argsort(col, kind="stable")
        vals = col[order]
        rr = node_r[order]
        change = np.where(vals[1:] != vals[:-1])[0] + 1  # rows going left
        if len(change) == 0:
            continue
        if len(change) > MAX_POS:
            sel = np.linspace(0, len(change) - 1, MAX_POS).astype(int)
            change = change[sel]
        valid = change[(change >= MIN_LEAF) & (change <= n - MIN_LEAF)]
        if len(valid) == 0:
            continue
        cs = np.cumsum(rr)
        cs2 = np.cumsum(rr * rr)
        sl = cs[valid - 1]
        sl2 = cs2[valid - 1]
        sr = total - sl
        sr2 = total2 - sl2
        sse_l = sl2 - sl * sl / valid
        sse_r = sr2 - sr * sr / (n - valid)
        gains = sse_tot - (sse_l + sse_r)
        k = int(np.argmax(gains))  # first max wins on an exact tie
        gain = float(gains[k])
        if gain > best_gain:  # strictly greater wins
            s = int(valid[k])
            best_gain = gain
            best = (j, (float(vals[s - 1]) + float(vals[s])) / 2.0,
                    idx[order[:s]], idx[order[s:]])
    if best is None or best_gain <= GAIN_THRESH:
        return [leaf_val]
    j, thr, left_idx, right_idx = best
    return [j, thr,
            _fit_node(X, r, left_idx, depth - 1),
            _fit_node(X, r, right_idx, depth - 1)]


def _tree_predict(tree, x):
    node = tree
    while len(node) > 1:
        node = node[2] if x[node[0]] <= node[1] else node[3]
    return node[0]


def fit_gbm(X, y, rounds=N_ROUNDS, lr=LR):
    """Gradient boosting per section 6.8 (squared loss, depth-2 trees)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    base = float(y.mean())
    pred = np.full(len(y), base)
    trees = []
    for _ in range(rounds):
        r = y - pred
        tree = _fit_node(X, r, np.arange(len(y)), 2)
        trees.append(tree)
        tp = np.array([_tree_predict(tree, X[i]) for i in range(len(y))])
        pred = pred + lr * tp
    resid = y - pred
    sigma = float(resid.std())  # population std
    return {"base": base, "lr": lr, "sigma_gbm": sigma, "trees": trees}


def gbm_predict(model, X):
    X = np.asarray(X, dtype=float)
    out = np.full(len(X), model["base"])
    for tree in model["trees"]:
        tp = np.array([_tree_predict(tree, X[i]) for i in range(len(X))])
        out = out + model["lr"] * tp
    return out


def _round6(x):
    """Round to 6 significant decimals for the compact model file."""
    if x == 0:
        return 0
    return float("%.6g" % x)


def _round_tree(tree):
    if len(tree) == 1:
        return [_round6(tree[0])]
    return [tree[0], _round6(tree[1]),
            _round_tree(tree[2]), _round_tree(tree[3])]


def write_gbm(model, path):
    data = {"base": _round6(model["base"]), "lr": model["lr"],
            "sigma_gbm": _round6(model["sigma_gbm"]),
            "trees": [_round_tree(t) for t in model["trees"]]}
    with open(path, "w") as f:
        json.dump(data, f, separators=(",", ":"))

# ------------------------------------------------------------- ranking ---

def ols_plo(fit, X, visits):
    X = np.asarray(X, dtype=float)
    Z = (X - fit["mu"]) / fit["sd"]
    pred = fit["intercept"] + Z @ fit["weights"]
    return np.log(np.maximum(np.asarray(visits, dtype=float), 1.0)) + pred


def rank_order(scores, ids):
    """Order indices by score desc, ties by id asc; returns rank per row."""
    order = sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))
    rank = [0] * len(ids)
    for pos, i in enumerate(order):
        rank[i] = pos
    return rank


def rank_average_picks(plo_o, plo_g, ids, k):
    if k == 0:
        return []
    ro = rank_order(plo_o, ids)
    rg = rank_order(plo_g, ids)
    order = sorted(range(len(ids)),
                   key=lambda i: (ro[i] + rg[i], ids[i]))
    return [ids[i] for i in order[:k]]


def topk_picks(plo, ids, k):
    if k == 0:
        return []
    order = sorted(range(len(ids)), key=lambda i: (-plo[i], ids[i]))
    return [ids[i] for i in order[:k]]


def loo_verify(weeks):
    """Honest leave-one-week-out verification (section 8e)."""
    print("\nLOO verification (pass bar 0.4, 8 pts per week):")
    print("week   OLS    GBM    ENS   | OLSpts GBMpts ENSpts")
    tot = {"ols": 0, "gbm": 0, "ens": 0}
    fails = {"ols": [], "gbm": [], "ens": []}
    for held in sorted(weeks):
        train_rows = [r for w, (d, rows, b) in weeks.items() if w != held
                      for r in rows]
        Xtr = [r[1] for r in train_rows]
        ytr = [r[2] for r in train_rows]
        drift_h, rows_h, breakouts_h = weeks[held]
        Xh = [r[1] for r in rows_h]
        yh = [r[2] for r in rows_h]
        ids_h = [r[0] for r in rows_h]
        vis_h = [r[3] for r in rows_h]
        k = k_by_drift(drift_h)
        ols = fit_ols(Xtr, ytr)
        gbm = fit_gbm(Xtr, ytr)
        plo_o = ols_plo(ols, Xh, vis_h)
        plo_g = (np.log(np.maximum(np.asarray(vis_h, dtype=float), 1.0))
                 + gbm_predict(gbm, Xh))
        s_o = ndcg_score(topk_picks(plo_o, ids_h, k), breakouts_h)
        s_g = ndcg_score(topk_picks(plo_g, ids_h, k), breakouts_h)
        s_e = ndcg_score(rank_average_picks(plo_o, plo_g, ids_h, k),
                         breakouts_h)
        pts = {}
        for key, s in (("ols", s_o), ("gbm", s_g), ("ens", s_e)):
            p = 8 if s >= 0.4 else 0
            pts[key] = p
            tot[key] += p
            if p == 0:
                fails[key].append(held)
        print("%s  %.3f  %.3f  %.3f  |   %d      %d      %d"
              % (held, s_o, s_g, s_e, pts["ols"], pts["gbm"], pts["ens"]))
    print("TOTAL: OLS %d/96 (fails %s)  GBM %d/96 (fails %s)  "
          "ENS %d/96 (fails %s)"
          % (tot["ols"], fails["ols"], tot["gbm"], fails["gbm"],
             tot["ens"], fails["ens"]))
    return tot, fails


def main():
    weeks = {}
    all_rows = []
    for i in range(1, 13):
        wid = "p%02d" % i
        drift, rows, breakouts = load_week(wid)
        weeks[wid] = (drift, rows, breakouts)
        all_rows.extend(rows)
        print("%s: drift %.4f, k=%d, %d candidates, %d breakouts"
              % (wid, drift, k_by_drift(drift), len(rows), len(breakouts)))
    X = [r[1] for r in all_rows]
    y = [r[2] for r in all_rows]
    print("pooled training rows: %d" % len(all_rows))

    ols = fit_ols(X, y)
    check_ols(ols)
    weights = {"features": FEATURES,
               "mu": [float(v) for v in ols["mu"]],
               "sd": [float(v) for v in ols["sd"]],
               "weights": [float(v) for v in ols["weights"]],
               "intercept": float(ols["intercept"]),
               "sigma": SPEC_SIGMA}
    with open(os.path.join(HERE, "weights.json"), "w") as f:
        json.dump(weights, f, separators=(",", ":"))
    print("wrote weights.json")

    gbm = fit_gbm(X, y)
    print("GBM pooled: base %.6f, sigma_gbm %.6f"
          % (gbm["base"], gbm["sigma_gbm"]))
    write_gbm(gbm, os.path.join(HERE, "gbm.json"))
    print("wrote gbm.json (%d bytes)"
          % os.path.getsize(os.path.join(HERE, "gbm.json")))

    tot, fails = loo_verify(weeks)
    if tot["ens"] != 96:
        print("FATAL: ensemble LOO is %d/96, not 96/96 - stopping "
              "before writing main.ts." % tot["ens"])
        sys.exit(1)
    print("LOO gate PASSED: ensemble 96/96.")


if __name__ == "__main__":
    main()
