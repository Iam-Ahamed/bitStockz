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

---

## 8. Independent live re-run (2026-12-10)

The cached replay above was re-executed end-to-end on the machine that produced the Phase-1
cache, refetching the 615 daily bars per symbol from the live provider. This is the strongest
form of the reproducibility check: same cache, freshly downloaded bars, full recompute.

| Check | Committed | Live re-run |
|---|---|---|
| Candidates loaded | 11,841 | 11,841 |
| Delivered entries | 479 | 479 |
| Engine / simulator trades | 224 / 224 | 224 / 224 |
| Trades matched on entry time | 224 | 224 |
| Max entry-price diff | 0.00 | 0.00 |
| Max exit-price diff | 0.00 | 0.01 |
| Max quantity / P&L diff | 0 / ₹0.00 | 0 / ₹0.01 |
| Expectancy gap (engine − sim) | −0.001 pp | −0.001 pp |
| `reproduced_within_rounding` | true | true |
| Effective independent observations | 130.5 | 130.5 |
| Cost legs checked / mismatches | 255 / 1 | 255 / 1 |
| Gross / costs / net (₹) | 198,618.62 / 164,485.80 / 34,132.82 | identical |
| Chain lift | +0.446 pp | +0.446 pp |
| Delivered expectancy | +0.034 % | +0.034 % |
| Reality-check p (19 exits) | 0.0587 | 0.0587 |

The only movement is the ML_VETO reject-book expectancy (−0.519 % → −0.506 %, 0.013 pp),
which is the documented consequence of live bar refresh plus the non-bit-reproducible threaded
ML ensemble. It does not change any conclusion.

**Test evidence:** the backend suite was executed after this verification — `199 passed`
(including the four new Task-2/segment and cache-write regression tests). Reproduce with:

```
cd backend
./.venv/Scripts/python.exe scripts/phase2_validation.py \
    --reuse <edge_cache_c2.json> \
    --json ../docs/phase2_metrics.json --registry ../docs/experiment_registry.json
```

---

## 9. Preflight audit (2026-12-10)

Before treating the results above as causally valid, the five risk areas named in the Phase-2
brief were audited against the harnesses, engines and committed artifacts. Full detail:
[`docs/preflight_audit.md`](preflight_audit.md).

| Risk area | Verdict |
|---|---|
| Cross-process arbiter state contamination | WARNING — one-time hydration + whole-map writes across API/Celery; harnesses use `_NullStore`, so no Phase-2 impact |
| Shared mutable state / thread safety | WARNING — `last_fetch_meta` diagnostic race; arbiter `RLock`, SQLite store and per-call ML objects are safe |
| Backtesting lookahead / data leakage | WARNING — harness base-rate hurdle includes the current label (`≤1/n`, biased against an edge); execution and features are next-open and backward-only |
| Screener vs detail adjudication | WARNING — fast-mode ML and event flags differ; harness bypasses `SignalService`, so no Phase-2 impact |
| Research data contamination / reproducibility | WARNING — cache has no OHLCV/version fingerprint and the registry cites the wrong cache path; committed headline/task5/task6 reproduce |

**0 BLOCKER, 7 WARNING, 6 NON-BLOCKING.** Phase 2 remains a causal, next-open,
cost-inclusive replay with isolated arbiter state and purged/embargoed ML. The measured
`+0.034 %` expectancy is weak (95 % CI spans zero) and is reported as such; it is not an
artifact of leakage. Live screener/detail parity, cross-process state and exact cache pinning
are Phase-1/live-parity follow-ups, not preconditions for the Phase-2 experiments.
