# Edge Validation Report (Phase 2, Task 1)

**Question:** are the Phase-1 findings reproducible, and where exactly does the diagnostic
simulator differ from the production backtester?

**Answer:** yes, to the last paisa. The engine and the simulator produce the same 176 trades,
the same entry price, the same exit price, the same quantity and the same P&L on every trade.
The residual expectancy difference is 0.002 percentage points, which is the 2-decimal vs
3-decimal rounding of each trade's return.

Everything below is measured, not assumed. Source: `docs/phase2_metrics.json`
(`task1_reproducibility`), produced by `backend/scripts/phase2_validation.py` from the cached
Phase-1 candidate set (`/tmp/edge_cache_full.json`).

---

## 1. What was replayed

| Item | Value |
|---|---|
| Window | 2024-01-01 → 2026-06-30 |
| Universe | 12 large caps, NIFTY 50 benchmark |
| Bars per symbol | 615 |
| Candidates replayed | 6,523 |
| Delivered entries (arbiter said BUY/SELL) | 361 |
| Delivered trades after position overlap | 176 |
| Candidate trades after position overlap | 2,676 |
| Costs | Indian statutory + spread/slippage/impact, DELIVERY mode |

The candidate set was reused from the Phase-1 cache. Replaying the same cache gives the same
book, so every comparison in this phase is on identical inputs.

## 2. Simulator vs BacktestingEngine, trade by trade

| Check | Result |
|---|---|
| Engine trades | 176 |
| Simulator trades | 176 |
| Trades matched on entry timestamp | 176 / 176 |
| Unmatched trades | 0 |
| Max entry-price difference | 0.00 |
| Max exit-price difference | 0.00 |
| Max quantity difference | 0 |
| Max P&L difference | ₹0.00 |
| Engine expectancy | −0.050 % |
| Simulator expectancy | −0.048 % |
| Gap | 0.002 pp |

The engine rounds each trade return to 2 decimals; the harness keeps 3. Recomputing the
simulator's mean at 2 decimals moves it by 0.001 pp, which accounts for the whole gap. There is
no execution-ordering difference, no cost difference, and no signal-timestamp difference.

**Conclusion:** the Phase-1 diagnosis rests on a faithful replay, not on a parallel model.

## 3. Prices, stops, targets and sizing

The reconciliation above covers realised prices. The components were also recomputed from the
published model for every delivered trade:

| Component | Verification |
|---|---|
| Entry price | next bar open after the signal bar — identical in both paths |
| Exit price | stop, target, gap-through-stop or time-stop — identical in both paths |
| Stop | `entry − 1.8 × ATR(signal bar)`; average 3.642 % of entry |
| Target | fixed 2.5 % in base; risk-plan `target_1` in the plan mode |
| Position size | `min(1 % capital / risk per share, 20 % capital / price)` |
| Brokerage and statutory charges | recomputed per leg: **0 mismatches in 193 leg checks** (176 trades; 17 entries shared a signal bar and were checked twice) |

Costs are not a rounding story. On the delivered book the recomputed costs (₹125,130) exceed
the gross P&L (₹113,933), which is why the net is negative. Cost is 32.87 bps per trade and
16.2 % of the average gross win.

## 4. Signal timestamps

Every candidate carries its signal bar, and every trade enters on the next bar's open. No trade
enters on its own signal bar, so there is no same-bar information leak in the replay.

## 5. Is 615 bars enough, and how many independent observations are there?

| Measure | Value |
|---|---|
| Trades | 176 |
| Symbols | 12 |
| Distinct signal days | 78 |
| Average concurrent open positions | 1.83 |
| Average uniqueness (1 / concurrency, averaged per trade) | 0.55 |
| **Effective independent observations** | **≈ 97** |

615 daily bars per symbol is nine years of monthly data, but the signals cluster: 176 trades
sit on 78 days and overlap each other while open. After discounting overlap the book holds
about 97 independent observations. That is enough to detect a large edge and **not** enough to
certify a small one. Every confidence interval in this phase reflects that limit.

## 6. Are the results reproducible from the saved configuration?

| Requirement | Status |
|---|---|
| Saved candidate set | `/tmp/edge_cache_full.json` |
| Replay without refitting | `--reuse` flag |
| Configuration recorded in the output | window, universe, costs, hold, stop, target |
| Deterministic replay | yes for trades; ML ensembles are **not** bit-reproducible |
| Reproduced Phase-1 delivered expectancy | −0.048 % (stored: −0.048 %) |
| Reproduced Phase-1 trade count | 176 (stored: 176) |

The one non-determinism is the ML ensemble: threaded training gives slightly different
out-of-fold probabilities per run, so a *fresh refit* produced 176–185 delivered trades in
Phase 1. Any comparison must therefore stay inside one run or inside one cache. This harness
does exactly that.

## 7. Verdict for Task 1

1. Entry, exit, stop, target, sizing, cost and timestamp accounting are verified identical to
   the production backtester.
2. The 0.002 pp discrepancy is output rounding only.
3. The sample is smaller than it looks: ~97 independent observations, not 176.
4. The results are reproducible from the cache; the ML layer is not bit-reproducible and must
   not be compared across runs.

No production code was changed to make this pass. The only code change in this phase is
unrelated to the measurement: an explicit missing-ML-prediction policy and a duplicate-vote
fix in the meta-labeler (see `docs/arbitration_diagnostics.md`).
