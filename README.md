# Undervisited Radar — OLS+GBM Rank-Average Ensemble

[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Iruwae/undervisited-radar-entry-r2/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Iruwae/undervisited-radar-entry-r2/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) bounty on make.fun.

## How it works

`main.ts` (Node 22, stdlib only) reads one snapshot, computes the week
drift gate and 27 per-game features, then scores every eligible game
(`visits < 25000`, released within 60 days) with two models that both
predict the log multiplier `ln(outcome / visits)`:

- **OLS v4** — ridge-pooled fit (l2 = 3.0) on the 12 practice snapshots,
  weights in `weights.json`.
- **GBM** — 200 depth-2 trees, lr 0.05, min_leaf 20, same 27 raw
  features, model in compact `gbm.json`.

The final ranking is the rank-average of the two models' predicted
log-visits, and the list length follows the drift buckets (k = 0 / 3 / 6
/ 10 at drift 1.08 / 1.28 / 1.48).

Honest leave-one-week-out verification on the 12 practice weeks:
OLS alone 88/96, GBM alone 88/96, rank-average ensemble 96/96.
`train.py` (python3 + numpy) refits both models, re-checks the OLS
weights against the spec table, and reproduces that LOO table.

Run locally: `mkdir -p out && MAKEFUN_BOT_DIR=. MAKEFUN_OUTPUT_DIR=out node main.ts`
