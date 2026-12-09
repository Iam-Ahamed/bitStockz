# bitStockz — Phase 0 Baseline Metrics

**Purpose:** freeze the *current* signal stack's measured behaviour so every later phase (arbitration layer, meta-labelling, new strategies, tiered scanner) can be judged against a real number instead of an opinion.

**Rule for this document:** every number below was computed by `backend/scripts/baseline_metrics.py` on `docs/baseline_metrics.json`. Nothing here is estimated, copied from a dashboard, or carried over from `AUDIT.md`.

| Field | Value |
|---|---|
| Repo commit | `98f9b1e` ("Second with docker setup") |
| Generated (UTC) | 2026-12-08T07:19:43Z |
| Window | 2024-01-01 → 2026-06-30 |
| Bars per symbol | 615 trading days |
| Universe | RELIANCE, TCS, INFY, HDFCBANK, ICICIBANK, SBIN, LT, ITC, BHARTIARTL, AXISBANK, KOTAKBANK, MARUTI (12 fixed large caps) |
| Bar interval | 1d (daily), NSE, via `IndianStockDataEngine.fetch_ohlcv` + `MarketDataValidator` |
| Horizons | `short_term` and `general` (both replayable on daily bars) |
| Strategies replayed | 19 (10 registry "general" + 9 short-term; intraday/scalping/swing need intraday bars and are out of scope for this daily baseline) |
| Execution | **next bar open**, gap-through-stop fills at the open |
| Costs | full Indian statutory stack (STT, exchange, SEBI, stamp, GST, DP) + half-spread + slippage + √participation impact, `DELIVERY` mode |
| Risk geometry | 2.5 % target, 1.8 × ATR(14) stop, 7-bar time stop, 1 % capital risk per trade, ₹10,00,000 per sleeve |
| Seeds / randomness | none in the measurement path (deterministic engines) |

## Reproduce

```bash
cd backend
./.venv/Scripts/python.exe scripts/baseline_metrics.py --json ../docs/baseline_metrics.json
# faster, skips the ML calibration block:
./.venv/Scripts/python.exe scripts/baseline_metrics.py --no-ml
```

## 1. Headline baseline

| Metric | Baseline | Definition used here |
|---|---|---|
| Signals per trading day (symbol-level) | **21.27** | symbol-days where ≥1 strategy emitted ±1 ÷ 615 days |
| Signal bars per trading day (strategy-level) | **43.52** | all strategy signal bars ÷ 615 days |
| Trades simulated | **10,670** | one position per (symbol, strategy) sleeve at a time |
| Win rate | **52.54 %** | net-of-cost PnL > 0 |
| Expectancy after costs | **−0.378 %** per trade | `p_win·avg_win − (1−p_win)·avg_loss`, net returns |
| Average winner / loser | **+2.00 % / −3.01 %** | net returns; the payoff ratio is **0.66** |
| Profit factor | **0.73** | gross wins ÷ gross losses |
| Portfolio max drawdown | **3.44 %** | equal-capital 228-sleeve book, monthly equity |
| Per-sleeve max drawdown | mean **5.72 %**, worst **17.58 %** | worst single (symbol, strategy) run |
| Max consecutive losses | **28** | pooled, chronological |
| Total execution costs paid | **₹67,22,795** | ≈ **₹630 per trade**, ≈ 0.19 % of a ₹3.3 lakh notional |
| Contradictions | **1,851 symbol-bars** in **24/24** symbol-runs | same symbol+bar emitting both LONG and SHORT |
| ML Brier score (calibrated, pooled OOS) | **0.1968** | vs base-rate Brier **0.2011** → skill **+0.0214** |
| ML pooled accuracy | 72.28 % | base rate 27.89 % → majority-class baseline is 72.11 % |

**Reading of the headline:** the current stack produces plenty of signals (21 symbol-days/day) at a believable hit rate (52.5 %) and still loses money, because the average winner (+2.00 %) is smaller than the average loser (−3.01 %). Signals are *not* too few — they are mis-priced in risk terms. That is the exact problem the arbitration + meta-labelling phases are supposed to solve, and it means "more signals" must be bought with a higher payoff ratio, not with a lower bar.

## 2. Per-strategy baseline (all negative)

| Strategy | Trades | Win rate % | Expectancy % (net) | Profit factor | Net PnL % of 1M sleeve |
|---|---|---|---|---|---|
| `EMA_9_20_VWAP_RSI` | 1159 | 51.08 | -0.463 | 0.68 | -102.48 |
| `ST_SUPERTREND_EMA50` | 993 | 53.07 | -0.376 | 0.74 | -70.73 |
| `ST_DAILY_FVG_ORDER_BLOCK` | 917 | 51.69 | -0.411 | 0.71 | -71.53 |
| `ST_MULTI_TIMEFRAME_SMC` | 917 | 51.69 | -0.411 | 0.71 | -71.53 |
| `ADX_EMA50_HTF_STRUCTURE` | 769 | 54.23 | -0.344 | 0.77 | -49.24 |
| `ST_NR7_INSIDE_BAR_BREAKOUT` | 653 | 52.22 | -0.389 | 0.73 | -49.61 |
| `ANCHORED_VWAP_VP_ORDER_BLOCK` | 626 | 57.83 | -0.175 | 0.86 | -23.22 |
| `SUPERTREND_ADX_VOLUME` | 596 | 56.54 | -0.226 | 0.84 | -24.80 |
| `ST_EMA20_PULLBACK` | 566 | 51.24 | -0.355 | 0.74 | -38.96 |
| `ORB_VWAP_REL_VOLUME` | 539 | 51.95 | -0.417 | 0.71 | -43.79 |
| `ST_20D_HIGH_BREAKOUT` | 532 | 49.62 | -0.452 | 0.70 | -46.10 |
| `VWAP_RECLAIM_SWEEP_CHOCH` | 494 | 51.82 | -0.332 | 0.75 | -33.10 |
| `ST_RSI_DIVERGENCE` | 332 | 56.33 | -0.259 | 0.80 | -17.55 |
| `RSI_OBV_DIVERGENCE_SUPPORT` | 328 | 58.54 | -0.145 | 0.88 | -9.89 |
| `ST_VOLUME_EXPANSION_BREAKOUT` | 324 | 47.84 | -0.594 | 0.63 | -37.15 |
| `ATR_DONCHIAN_RS_NIFTY` | 304 | 50.99 | -0.412 | 0.72 | -24.60 |
| `ST_DAILY_BOS_RETEST` | 263 | 46.01 | -0.633 | 0.60 | -32.37 |
| `EMA20_PULLBACK_FVG_ENGULFING` | 194 | 47.94 | -0.651 | 0.58 | -24.67 |
| `BOLLINGER_SQUEEZE_MACD_VOLUME` | 164 | 54.27 | -0.214 | 0.83 | -7.02 |

**0 of 19 strategies has positive net expectancy.** The least-bad group (RSI/OBV divergence, anchored VWAP, Bollinger squeeze: PF 0.83–0.88) wins more often and loses less; the worst (`ST_DAILY_BOS_RETEST`, `EMA20_PULLBACK_FVG_ENGULFING`, `ST_VOLUME_EXPANSION_BREAKOUT`) is below a 1:1.6 payoff requirement.

Note the duplication already visible in this table: `ST_DAILY_FVG_ORDER_BLOCK` and `ST_MULTI_TIMEFRAME_SMC` are byte-identical in results (same 917 trades, same PnL) — two registry entries sharing one signal rule. The arbitration layer must collapse them, not double-count them.

## 3. Contradiction baseline

| Measure | Baseline |
|---|---|
| Symbol-bars with simultaneous LONG and SHORT strategies | **1,851** |
| Symbol-runs affected | **24 of 24** (every symbol, both horizons) |
| Contradiction rate | **1,851 / 14,760 symbol-bars = 12.5 %** |

Examples (verbatim from the run):

| Symbol | Date | LONG side | SHORT side |
|---|---|---|---|
| RELIANCE | 2024-01-17 | `ST_SUPERTREND_EMA50` | `ST_NR7_INSIDE_BAR_BREAKOUT` |
| TCS | 2024-02-07 | `ST_DAILY_FVG_ORDER_BLOCK`, `ST_MULTI_TIMEFRAME_SMC`, `ST_SUPERTREND_EMA50` | `ST_RSI_DIVERGENCE` |
| HDFCBANK | 2024-01-24 | `ST_RSI_DIVERGENCE` | `ST_DAILY_FVG_ORDER_BLOCK`, `ST_MULTI_TIMEFRAME_SMC`, `ST_SUPERTREND_EMA50` |

The production pipeline resolves these by weighted voting (`SignalGenerationEngine`, fixed 0.25/0.15/0.20/0.15/0.15/0.10 weights), which is why the DOMS case in `AUDIT.md` could print a BUY while the ML lean was 27 % bullish. The Phase 2 target is **0** of these per symbol+horizon, not "fewer".

## 4. ML calibration baseline

Measured by replaying the production feature builder (`FeatureEngineer.prepare_supervised_dataset`, triple-barrier `y_t1_sl`, 32 causal features) through the production tabular suite in purged/embargoed chronological CV, then scoring the *calibrated* OOF probabilities against realized barrier outcomes. 13,824 out-of-sample predictions.

| Metric | Baseline |
|---|---|
| Pooled calibrated Brier | **0.1968** |
| Base-rate Brier (always predict 27.89 %) | 0.2011 |
| Brier skill score vs base rate | **+2.14 %** |
| Pooled accuracy | 72.28 % (majority-class floor: 72.11 %) |
| Per-model Brier | XGBoost 0.1972 · LightGBM 0.1967 · Logistic 0.1964 |
| Per-symbol Brier range | 0.170 (ITC) – 0.221 (LT) |

**Two things this establishes:** (a) the deep/ensemble *sequence* models are not needed to beat boosting here — a plain logistic regression on the same 32 features is the best-calibrated model, which supports moving `torch` to an optional extra in Phase 1; (b) headline "accuracy" of ~72 % is the class-imbalance floor, not skill. Any future report claiming >70 % accuracy must be read as "predicted the majority class", which is exactly the leakage/fooling red flag the brief calls out.

## 5. Honest limitations of this baseline

1. **Uniform trade geometry, not strategy-native geometry.** The replay uses the production backtester's fixed 2.5 % / 1.8 × ATR / 7-bar plan for every strategy, because `BaseStrategy.evaluate()` only scores the *latest* bar — there is no historical replay of each strategy's own entry/stop/targets. So these numbers measure "the stack's signals under one consistent risk plan", not "each strategy's published levels". Making strategy-native geometry replayable is a Phase 1 deliverable; the baseline must be re-run with it and both numbers kept.
2. **Static universe (survivorship bias).** The 12 names are today's large caps. There is no point-in-time constituent history, so absolute returns are optimistic in sign-neutral ways. `StrategyValidationEngine` already flags `survivorship_bias_prevented: False`.
3. **12 symbols, daily bars, two horizons.** Absolute PnL is not a portfolio forecast; ratios (win rate, expectancy, PF) are the comparable quantities.
4. **No intraday coverage.** Scalping/intraday/swing-on-intraday strategies are excluded because 1m/5m history is not retained far enough back for a fixed 2.5-year window.
5. **Contradictions are measured at the strategy layer**, i.e. the most permissive definition. The user-visible contradiction (screener vs detail page) is not replayed here because it needs a live DB row-set; the Phase 1 test will assert equality of direction/score/levels directly.

## 6. What "better" must mean after each phase

Any later phase is only an improvement if the re-run of `scripts/baseline_metrics.py` shows, on the same window/universe:

| Gate | Baseline | Required |
|---|---|---|
| Contradictions (symbol-bars) | 1,851 | **0** |
| Live strategies with positive net expectancy | 0 / 19 | all that are published as live |
| Pooled expectancy after costs | −0.378 % | **> 0**, with ≥ 300 trades |
| Profit factor | 0.73 | **> 1.30** |
| Brier skill vs base rate | +0.0214 | **improved** and reliability error within tolerance |
| Signals per day | 21.27 symbol-days | **≥ baseline** without lowering expectancy |
| Portfolio max drawdown | 3.44 % | not worse by more than 25 % |

Reporting rule: a phase that raises signal count while expectancy stays negative is a regression, not progress, and must be reported as such.

---

## 7. Phase 1 re-measurement (foundation fixes)

Re-ran the identical harness after the Phase 1 changes (`docs/baseline_metrics_phase1.json`).
Phase 1 fixes correctness and ownership, not alpha, so trade statistics must be unchanged —
and they are, within data-refetch jitter of one trade:

| Metric | Phase 0 | Phase 1 | Verdict |
|---|---|---|---|
| Signals per day (symbol-level) | 21.27 | 21.26 | unchanged |
| Signal bars per day | 43.52 | 43.53 | unchanged |
| Trades | 10,670 | 10,671 | unchanged (±1 bar of refetched history) |
| Win rate | 52.54 % | 52.55 % | unchanged |
| Net expectancy | −0.378 % | −0.378 % | unchanged |
| Profit factor | 0.73 | 0.73 | unchanged |
| Portfolio max DD | 3.44 % | 3.44 % | unchanged |
| ML pooled Brier | 0.1968 | 0.1966 | unchanged |
| Strategy-layer contradictions | 1,851 | 1,855 | **expected** — unchanged until Phase 2 arbitration |

What did change, structurally (and is now enforced by tests):

1. **Screener and stock detail share one snapshot** — one lookback (`1y`), one scoring timeframe
   set (`1d` + resampled `1wk`), one feature pipeline, one liquidity number. The detail page's
   7-timeframe panel is diagnostic only and cannot move the score.
2. **One scheduler owner** — Celery beat runs scans; the in-process loop starts only with
   `SCHEDULER_MODE=inprocess`, and both read the same interval table.
3. **Shared state** — automation, alerts, MLOps, decision ledger, portfolio and recent signals
   read/write through one `StateStore` (Postgres `signal_state` table, JSON fallback).
4. **Hardening** — three heavy POST routes now require auth and per-user admission control,
   the limiter is a true sliding window, and mock detection is an injected capability, not
   bound-method identity sniffing.

Contradictions stay at ~1,855 because they are emitted *inside* the strategy layer: every
strategy still votes independently. Suppressing them is Phase 2's arbitration chain, and its
success criterion remains **0 symbol-bars with opposing LONG/SHORT per horizon**.

## 8. Phase 2 re-measurement (arbitration layer)

Re-ran the identical harness after Phase 2 (`docs/baseline_metrics_phase2.json`).

| Metric | Phase 1 | Phase 2 | Verdict |
|---|---|---|---|
| Signals per day (symbol-level) | 21.26 | 21.27 | unchanged |
| Signal bars per day | 43.53 | 43.53 | unchanged |
| Trades | 10,671 | 10,673 | unchanged (±2 bars of refetched history) |
| Win rate | 52.55 % | 52.59 % | unchanged |
| Net expectancy | −0.378 % | −0.376 % | unchanged |
| Profit factor | 0.73 | 0.74 | unchanged |
| Portfolio max DD | 3.44 % | 3.42 % | unchanged |
| ML pooled Brier | 0.1966 | 0.1964 | unchanged |
| Strategy-layer contradictions | 1,855 | 1,853 | **expected** — see below |

**This harness deliberately cannot see Phase 2.** Its own docstring states it imports the
engines and simulates them directly; it never calls `SignalService`, so the arbitration chain,
hysteresis and lifecycle are outside its measurement. Strategy-layer contradictions therefore
stay at ~1,853: every strategy still votes independently *before* arbitration. The acceptance
criterion (0 symbol-bars with opposing LONG/SHORT in the delivered signal set) is enforced by
`tests/test_phase2_arbitration.py::test_property_no_symbol_horizon_can_hold_two_opposing_signals`
and by the arbiter's single-commitment-per-key invariant, **not** by this harness.

What Phase 2 changed, structurally (test-enforced):

1. **One adjudicated signal per (symbol, horizon)** — `SignalArbiter` runs a fixed top-down
   chain (data quality → regime → HTF bias → setup → trigger → risk gate → ML veto → level
   ownership). The first failing stage blocks the trade and every stage below it is recorded as
   skipped, so a lower layer can never upgrade a decision made above it.
2. **Hysteresis** — a committed bias needs a minimum hold (30 min), a cooldown (60 min) and a
   +8 confidence margin to flip. A refused flip emits WAIT, never the opposite label.
3. **One strategy owns the levels** — entry, stop and targets must name the same strategy in
   the signal, the risk plan and the selected setup, otherwise `LEVEL_SOURCE` blocks.
4. **Lifecycle** — NEW → TRIGGERED → ACTIVE → TARGET_HIT | STOP_HIT | EXPIRED | INVALIDATED,
   with illegal transitions raising instead of asserting.
5. **Disclaimers everywhere** — `SignalOut` and `ScreenerItem` now always carry
   `disclaimer`, plus `reasons_pass[]`, `reasons_block[]` and `stage_trace[]`.

**Known gap (next task):** because the harness never enters the service layer, the effect of
arbitration on *delivered* signal count and expectancy is still unmeasured. Extending the
harness to replay through `SignalArbiter` (or recording stage-level blocks in the decision
ledger and aggregating them) is required before any Phase 2 alpha claim.

## 9. Phases 3–6 completion notes (2026-12-08)

Verified state before this pass: Phase 3 meta-labeling machinery (candidate-only triple-barrier
labels, sample-uniqueness weights, purged/embargoed CV, isotonic calibration, ECE, precision@k,
expectancy-by-bucket, leakage/lookahead tests) was already implemented and tested. Drift detection
(PSI + performance drift → retrain gating) exists in `mlops_service`; strategy-level auto-disable
exists via the decision ledger. This pass closed the remaining gaps:

1. **Phase 1/2 leftovers** — hysteresis constants are now settings
   (`HYSTERESIS_COOLDOWN_SECONDS`, `HYSTERESIS_MIN_HOLD_SECONDS`, `HYSTERESIS_FLIP_CONFIDENCE_MARGIN`);
   arbiter committed-direction + lifecycle memory persists through the shared `StateStore`
   (`arbiter_state` domain, `ARBITER_STATE_BACKEND=json|postgres|off`) so API and workers share
   one hysteresis view; frontend version unified to 0.2.0. Python 3.12 is pinned in `pyproject`
   (`>=3.12,<3.13`), the Dockerfile (`python:3.12-slim`) and now in CI (§10).
2. **Phase 4 strategies** — added `ST_RSI2_MEAN_REVERSION` (RSI(2) extremes, range/low-vol regimes
   only), `ST_DELIVERY_SPIKE` (delivery-% z-score ≥1.5 with confirming bar; abstains without
   bhavcopy delivery data), `ST_GAP_FILL` (≥1.2% overnight gap fade). All go through the same
   `_finalize` path: next-open-costed historical edge, Wilson-CI gating, MIN_STOP_ATR floor.
   Catalog is now 55 strategies (was 52).
3. **Phase 5 scanner** — `RiskAdjustedRankingEngine` now computes `expected_value_pct`
   (`p*reward − (1−p)*risk − 0.20% costs`, preferring the validated meta-label side probability)
   and blends it into the ranking score; `ScreenerItem`/`SignalOut` expose it. New
   `apply_portfolio_constraints` caps concurrent directional signals
   (`PORTFOLIO_MAX_CONCURRENT_SIGNALS`), per-sector count (`PORTFOLIO_MAX_PER_SECTOR`) and
   cumulative capital-at-risk (`PORTFOLIO_MAX_CAPITAL_AT_RISK_PCT` at `MAX_RISK_PER_TRADE_PCT`
   per signal). Six scanner presets (`INTRADAY_MOMENTUM`, `BREAKOUT_WATCH`, `PULLBACK_BUYS`,
   `MEAN_REVERSION`, `SWING_LEADERS`, `HIGH_PROBABILITY_ONLY`) resolve via `?preset=` on
   GET /screener and `preset` on POST /screener/scan; explicit filters always win. Correlation
   limits were approximated by the sector cap at this point; §10 replaces that with a real
   return-correlation guard.
4. **Phase 6 evidence & UI** — walk-forward reports now include `deflated_sharpe_ratio`
   (expected-max-null selection hurdle subtracted; documented approximation, not the full
   Bailey-LdP PSK/DSR) and `mc_drawdown_bands_pct` (500-draw bootstrap p5/p50/p95). Frontend
   `SignalDetailPanel` renders the full `stage_trace`, lifecycle badge and block reasons;
   `ScreenerItem` now carries `stage_trace` too. `frontend/Dockerfile` uses `npm ci` and the
   Next.js `standalone` output (`node server.js`).

**Not done / honest gaps:** F&O (OI/PCR) and cross-sectional momentum strategies remain absent
(no F&O data pipeline); the arbitration-aware re-measurement of delivered signal metrics flagged in
§8 is still open for *expectancy* (see §10 for what is now measured).

## 10. Remaining-gap closure (2026-12-09)

This pass closed three of the gaps listed in §9. No strategy rule, threshold or risk parameter
changed, so the §8 trade statistics still describe the stack.

1. **Delivered-signal measurement from the decision ledger.** Every ledger row now stores the
   arbitration audit (`reasons_pass`, `reasons_block`, `stage_trace`, `blocked_stage`,
   `lifecycle_state`, `disclaimer`). `SignalDecisionLedgerService.get_arbitration_summary()`
   aggregates it into delivered directional count, WAIT count, delivery rate, blocks per stage,
   block-reason counts and lifecycle counts, and `GET /api/v1/signals/ledger` returns it under
   `arbitration`. This is the "aggregate stage blocks from the decision ledger" path named in §8.
   It measures *recorded* decisions only; it does not invent a probability or a return.
   **Closed in §11:** expectancy of arbitrated signals over the 2024–2026 window, measured by
   replaying every bar through the real `SignalArbiter` with causal evidence.
2. **Bounded Optuna search with a stability gate.** `StrategyOptimizationEngine` now declares one
   `SEARCH_SPACE`, caps trials at `OPTUNA_MAX_TRIALS` and wall time at `OPTUNA_TIMEOUT_SECONDS`,
   and reports `parameter_stability` (coefficient of variation of each parameter across the top
   quartile of trials, `OPTUNA_STABILITY_CV_MAX`). `stability_passed` is False when the top trials
   disagree, which marks the "best" value as unidentified rather than deployable. The untouched
   30 % holdout is reported with `used_for_selection: False`.
3. **Real correlation limit in the scanner.** `apply_portfolio_constraints` accepts
   `closes_by_symbol` and drops a directional candidate whose daily-return |Pearson r| against an
   already-accepted signal exceeds `PORTFOLIO_MAX_CORRELATION` (lookback
   `PORTFOLIO_CORRELATION_LOOKBACK_BARS`). Both screener paths pass the same close series, including
   the cached bundle, so the cached and fresh responses apply the same limit. Without close series
   the guard is skipped, which keeps the previous behaviour for callers that only have ranked rows.
4. **CI.** `.github/workflows/ci.yml` pins Python 3.12 for `pytest` and Node 20 for
   `npx tsc --noEmit`, closing the "no CI workflow" note in §9.

Tests: `backend/tests/test_remaining_gaps.py` (5 tests) covers the ledger audit and aggregation,
blocked-stage selection, the trial cap, the stability report, the insufficient-data path, the
correlation block and the no-close-series fallback.

## 11. Arbitration-aware re-baseline (2026-12-09)

> **Correction (see §12).** The trade metrics below exit at a fixed 2.5 % target, which is not the
> exit rule the risk plan publishes. With the plan's own `target_1` the same signals give +0.43 % net
> expectancy instead of −0.02 %. The funnel and signal counts in this section are unchanged.

§8 and §10 both flagged the same open item: the harness replays strategy series directly and
never enters `SignalService`, so the expectancy of the signals the platform *delivers* was
unmeasured. `backend/scripts/arbitration_metrics.py` closes it. Every bar is pushed through the
real `SignalArbiter` (chain → hysteresis → lifecycle) and only the surviving directional signals
are backtested with the same engine, costs and next-open execution as §1.

Evidence is causal: regime from `MarketIntelligenceEngine` on a trailing 250-bar benchmark
window, HTF bias from the weekly item of `MultiTimeframeEngine` (the same `mtf_items[-1]` rule as
`build_analysis_snapshot`), ML probability from the purged + embargoed expanding-window OOF folds,
levels from `RiskManager.evaluate_risk_gate`. Regime and HTF bias refresh every 20 bars.

Window 2024-01-01 → 2026-06-30, same 12 large caps, benchmark NIFTY 50, 615 bars per symbol.

| Metric | Candidate signals (§1 basis) | Arbitrated (delivered) |
|---|---|---|
| Signal bars | 11,837 | 365 |
| Signals per day | 19.25 | 0.59 |
| Delivery rate | — | 3.08 % |
| Trades | 2,656 | 180 |
| Win rate | 52.15 % | **57.22 %** |
| Net expectancy | −0.411 % | **−0.020 %** |
| Profit factor | 0.72 | **0.99** |
| Max consecutive losses | 18 | 10 |
| Total costs | ₹16.23 L | ₹1.17 L |

Stage funnel over the same 11,837 candidates: `REGIME` 6,469 · `HTF_BIAS` 2,726 · `TRIGGER` 1,346
· `ML_VETO` 929 · `RISK_GATE` 2. Final actions: 270 BUY, 95 SELL, 11,472 WAIT.

**Reading.** Arbitration removes most of the negative edge: win rate +5.07 pp, expectancy
+0.39 pp, profit factor 0.72 → 0.99. It does **not** create positive edge — the delivered book is
still slightly negative after full Indian costs. The dominant filter is `REGIME` (55 % of
candidates), then `HTF_BIAS` (23 %). Only 3 % of candidates survive, which is the intended
"fewer, better" behaviour but also means the strategy layer, not the arbiter, is the binding
constraint on signal count.

### Two defects found by this measurement (both fixed)

1. **Lifecycle crash on an untriggered signal.** `LifecycleTracker.advance` judged stop and
   target on a `NEW` signal, which has no position yet. When the risk plan's entry sat above
   market for a BUY, price was already below the stop and the tracker raised
   `ValueError: Illegal signal lifecycle transition NEW -> STOP_HIT` on a legal market path. The
   exits are now gated on a live (`TRIGGERED`/`ACTIVE`) position; a `NEW` signal can only expire
   or be invalidated. Regression tests: `tests/test_lifecycle_new_state_guard.py`.
2. **Directionally biased ML veto.** The veto compared a calibrated probability against a fixed
   0.50 while the triple-barrier label base rate is 0.279. A calibrated model on that base rate
   almost never prints above 0.50, so the first full run delivered **464 SELL and 2 BUY** signals:
   the veto was biased by direction, not by edge. `ML_VETO` now uses the label base rate as the
   hurdle (`positive_rate` from the ML payload: BUY must beat `p`, SELL must beat `1 − p`), and
   falls back to the previous thresholds when no base rate is supplied. After the fix the same
   window delivers 270 BUY / 95 SELL and expectancy improves from −0.290 % to −0.020 %.
   Tests: `tests/test_ml_veto_base_rate.py`.

### Honest limitations of this measurement

* One candidate per bar: when several strategies fire, the first in registry order is used,
  because per-bar `selection_score` is only computed inside `SignalService`.
* `TRIGGER` uses a causal breakout/pullback mirror of `EntryQualityEvaluator`, not the full
  six-gate evaluator.
* Confidence is a constant, so hysteresis only exercises its cooldown and min-hold clocks.
* Regime and HTF bias refresh every 20 bars, not every bar.
* 180 delivered trades is a small sample; the +5 pp win-rate change is inside a wide interval and
  must not be read as proven alpha.

Reproduce: `cd backend && ./.venv/Scripts/python.exe scripts/arbitration_metrics.py --json ../docs/arbitration_metrics.json`
(~10 min, needs network). Output: `docs/arbitration_metrics.json`.

## 12. Exit-rule correction (2026-12-09, edge-discovery phase)

§11 measured the delivered book with a fixed 2.5 % target. The platform does not trade that rule:
`RiskManagementEngine` builds `target_1 = max(entry × (1 + t1_pct), entry + 1.5 × ATR-risk)`, capped
at the nearest resistance. With the average stop at 3.64 %, a 2.5 % target is only 0.74 R, which
requires a 58.4 % win rate to break even — the delivered book achieved 57.39 %. The harness was
measuring the wrong exit.

`run_signal_series_backtest` now accepts optional `target_prices` (default `None`, so every other
caller is unchanged), and `arbitration_metrics.py` builds a per-bar `target_1` series from the real
risk gate. Same window, universe, costs and candidates:

| Metric | Fixed 2.5 % target (§11) | Risk plan `target_1` (§12) |
|---|---|---|
| Delivered signals | 365 | 371 |
| Trades | 180 | 158 |
| Win rate | 57.22 % | 51.90 % |
| Average win / loss | 2.03 / 2.76 % | 3.19 / 2.54 % |
| Payoff ratio | 0.74 | 1.26 |
| Net expectancy | −0.020 % | **+0.429 %** |
| Profit factor | 0.99 | **1.34** |
| Net return | −0.38 % | **+13.10 %** |
| Max consecutive losses | 10 | 10 |

Candidate signals stay negative under the same rule (1,991 trades, 42.09 % win rate, −0.485 %
expectancy), so the change does not rescue the strategy layer. The delivered improvement is not
statistically significant: bootstrap 95 % CI on expectancy is [−0.099 %, +0.940 %], and the two
evaluable walk-forward folds disagree in sign (−0.50 % then +1.03 %). Do not read §12 as proof of
profitability.

The full diagnosis — segment tables, stage-by-stage counterfactual expectancy, ablation, walk-forward
folds, ML audit, cost sensitivity and the ranked root causes — is in `docs/edge_discovery_report.md`
with machine-readable output in `docs/edge_discovery_metrics.json`.

Tests: `backend/tests/test_edge_discovery.py` (23 tests).
