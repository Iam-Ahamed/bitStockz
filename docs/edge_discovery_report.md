# bitStockz — Edge Discovery Report (Phase 2)

Window 2024-01-01 → 2026-06-30 · 12 NSE large caps · 615 daily bars per symbol · NIFTY 50 benchmark
Harness: `backend/scripts/edge_discovery.py` → `docs/edge_discovery_metrics.json`
Cost model: `ExecutionCostConfig(mode="DELIVERY")` (brokerage, STT, exchange, SEBI, stamp, GST, DP,
half-spread + slippage + square-root impact). Execution: signal at bar close, fill at next bar open.

**Answer in one line:** the signal *selector* is the problem, not the exits. The candidate pool loses
money before any cost is applied. The delivered book is roughly flat because the arbitration chain
filters out the worst trades and because costs eat the small gross edge. With the exit rule the
platform actually specifies (the risk plan's `target_1`), the delivered book turns slightly positive
(+0.40 % per trade) but the 95 % interval still contains zero, so **profitability is not proven.**

---

## 1. Current baseline

Three views of the same 11,841 candidate bars. All figures are net of full Indian delivery costs.

| Population | Trades | Win rate | Net expectancy | Payoff | PF | Max DD | Sharpe |
|---|---|---|---|---|---|---|---|
| Candidate (every strategy signal) | 2,676 | 51.98 % | **−0.412 %** | 0.66 | 0.71 | 206.9 % | −3.24 |
| Delivered, fixed 2.5 % target (§11 basis) | 176 | 57.39 % | **−0.048 %** | 0.71 | 0.97 | 9.02 % | −0.30 |
| Delivered, risk-plan `target_1` | 149 | 54.36 % | **+0.403 %** | 1.26 | 1.36 | 6.99 % | — |

CIs (bootstrap, 2,000 draws): candidate −0.412 % [−0.517, −0.304] · delivered fixed −0.048 %
[−0.457, +0.331] · delivered plan **+0.403 % [−0.099, +0.940]**.

Signal frequency: 11,841 candidates → 361–371 delivered (3.05 %), 0.60 per symbol-day.
Stage funnel: `REGIME` 6,469 · `HTF_BIAS` 2,688 · `TRIGGER` 1,376 · `ML_VETO` 931 · `RISK_GATE` 3.

Run-to-run note: the ML ensembles are not bit-reproducible (threaded training), so the delivered
count moves between 176 and 185 across runs with the same code and data. All comparisons in this
report are made **within one run**, so the pairing is exact.

Simulator parity check: the diagnostic simulator and `BacktestingEngine.run_signal_series_backtest`
produce the identical trade list on the base configuration (176 = 176 trades; expectancy −0.048 %
versus −0.050 %). The simulator is only an instrument; it does not invent trades.

---

## 2. Root causes of negative expectancy, ranked by impact

### 2.1 The entry layer has no edge — dominant cause

The candidate pool returns **−0.412 %** per trade with a CI that excludes zero (2,676 trades), and it
still returns **−0.084 %** when every cost is set to zero. Costs make it worse; they are not the
origin. Nothing downstream repairs this: every exit variant on the candidate pool stays negative
(−0.41 % to −0.66 %), and the best of 19 strategies standalone is −0.145 %.

This is the finding that matters. A filter can only select from what the strategy layer offers, and
what it offers is a coin flip minus costs.

### 2.2 The exit target was closer than the stop — explains the flat delivered book

The delivered book had a payoff ratio of **0.713** while the risk plans claimed **1.53**. The reason:
the backtest exited at a fixed **2.5 %**, but the average ATR stop sits at **3.64 %**. A 2.5 % target
against a 3.64 % stop is **0.74 R**, so the strategy needs a **58.4 %** win rate to break even. It
achieved 57.39 %. The book therefore sat exactly on its break-even line, and 0.33 % of round-trip
cost decided the sign.

The production plan does not do this: `RiskManagementEngine` builds
`target_1 = max(entry × (1 + t1_pct), entry + 1.5 × risk)`, capped at the nearest resistance. The
backtest was measuring a rule the platform never trades. **This was a measurement defect, and it is
fixed** (see §9).

### 2.3 Costs are large relative to the gross edge

Round-trip cost is **32.9 bps** (0.329 %) per trade — 16.2 % of the average winning trade (2.03 %).
The delivered book's gross edge at zero cost is **+0.281 %**; the cost line is **−0.329 %**. The net
result is **−0.048 %**. Friction is larger than the entire gross edge.

### 2.4 The time stop destroys value

| Exit reason | Trades | Win rate | Expectancy | Avg MFE |
|---|---|---|---|---|
| TARGET_HIT | 92 | 100 % | +2.17 % | 3.59 % |
| STOP_LOSS | 40 | 0 % | −3.42 % | 0.50 % |
| TIME_STOP | 37 | 24.3 % | **−1.03 %** | 1.45 % |
| GAP_THROUGH_STOP | 7 | 0 % | −4.74 % | 0.89 % |

21 % of exits are the 7-bar clock, and they average **−1.03 %**. A trade that neither hits target
nor stop in 7 bars is not neutral — it is a losing position. Extending the clock alone does not fix
it (10 bars −0.09 %, 15 bars −0.07 %), because the *level* is what matters, not the time.

### 2.5 Losers go nowhere first; winners barely draw down

| Group | n | Avg MAE | Avg MFE |
|---|---|---|---|
| Winners | 101 | −0.95 % | — |
| Losers | 75 | **−3.34 %** | +0.83 % |

Winners almost never go against the position (−0.95 %). Losers go straight to the stop (−3.34 %) and
37.3 % of them did reach +1 % first. That is the signature of **bad entry timing**, not bad exits:
the trade is entered where the move has already spent its force, so the protective stop is hit
before the target distance is covered.

### 2.6 ML adds a weak ranker, not a gate

AUC 0.591, PR-AUC 0.353 against a 0.279 base rate, Brier skill **+2.4 %**, precision 13.4 %,
recall 1.1 %. Accuracy 72.35 % against 72.11 % for "always predict no" — the published 72 % is the
class imbalance, not skill. Details in §7.

### 2.7 Duplicate strategy

`ST_DAILY_FVG_ORDER_BLOCK` and `ST_MULTI_TIMEFRAME_SMC` emit **identical** signals (917 trades,
same win rate, same expectancy, same loss streak). They are one strategy registered twice, which
double-counts it in the candidate pool and in any equal-weight aggregation.

### 2.8 What the evidence does **not** support

* **Not** "the arbitration chain blocks good trades". Every stage rejects a worse-than-average set:

  | Blocked at | Counterfactual trades | Expectancy | 95 % CI |
  |---|---|---|---|
  | REGIME | 1,533 | −0.431 % | [−0.569, −0.290] |
  | HTF_BIAS | 815 | −0.516 % | [−0.710, −0.322] |
  | TRIGGER | 526 | −0.098 % | [−0.333, +0.117] |
  | ML_VETO | 425 | −0.437 % | [−0.683, −0.183] |
  | RISK_GATE | 1 | +2.16 % | n = 1 |
  | **DELIVERED** | **176** | **−0.048 %** | [−0.457, +0.331] |

  Each gate is simulated as its own independent book. The delivered set is the best of the six.
* **Not** "breakouts are worse than pullbacks": BREAKOUT +0.02 % (n = 53) versus PULLBACK −0.01 %
  (n = 127). Both are zero.
* **Not** "weekday timing works": Tuesday +0.52 % (n = 53) against Friday −0.73 % (n = 25) is what
  60 tested comparisons look like when nothing is there.
* **Not** "volatility regime matters here": LOW +0.05 %, MID −0.09 %, HIGH +0.04 %.
* **Not** "the regime label is wrong": the two regimes the engine produced separate cleanly —
  WEAK_BULLISH_TREND +0.19 % (n = 147) against WEAK_BEARISH_TREND −0.83 % (n = 33). The label has
  information; the entries inside it are weak.

---

## 3. Strategy performance ranking

Standalone per-strategy backtests from the Phase-0 harness (same window, universe, costs). **Every
one of the 19 daily strategies is negative.**

| Rank | Strategy | Trades | Win % | Expectancy | PF |
|---|---|---|---|---|---|
| 1 | RSI_OBV_DIVERGENCE_SUPPORT | 328 | 58.54 | −0.145 % | 0.88 |
| 2 | ANCHORED_VWAP_VP_ORDER_BLOCK | 626 | 57.83 | −0.175 % | 0.86 |
| 3 | BOLLINGER_SQUEEZE_MACD_VOLUME | 164 | 54.27 | −0.214 % | 0.83 |
| 4 | SUPERTREND_ADX_VOLUME | 596 | 56.54 | −0.226 % | 0.84 |
| 5 | ST_RSI_DIVERGENCE | 332 | 56.33 | −0.259 % | 0.80 |
| 6 | VWAP_RECLAIM_SWEEP_CHOCH | 494 | 51.82 | −0.332 % | 0.75 |
| 7 | ADX_EMA50_HTF_STRUCTURE | 769 | 54.23 | −0.344 % | 0.77 |
| 8 | ST_EMA20_PULLBACK | 566 | 51.24 | −0.355 % | 0.74 |
| 9 | ST_SUPERTREND_EMA50 | 993 | 53.07 | −0.376 % | 0.74 |
| 10 | ST_NR7_INSIDE_BAR_BREAKOUT | 653 | 52.22 | −0.389 % | 0.73 |
| 11 | ST_DAILY_FVG_ORDER_BLOCK | 917 | 51.69 | −0.411 % | 0.71 |
| 12 | ST_MULTI_TIMEFRAME_SMC *(duplicate of 11)* | 917 | 51.69 | −0.411 % | 0.71 |
| 13 | ATR_DONCHIAN_RS_NIFTY | 304 | 50.99 | −0.412 % | 0.72 |
| 14 | ORB_VWAP_REL_VOLUME | 539 | 51.95 | −0.417 % | 0.71 |
| 15 | ST_20D_HIGH_BREAKOUT | 532 | 49.62 | −0.452 % | 0.70 |
| 16 | EMA_9_20_VWAP_RSI | 1,159 | 51.08 | −0.463 % | 0.68 |
| 17 | ST_VOLUME_EXPANSION_BREAKOUT | 324 | 47.84 | −0.594 % | 0.63 |
| 18 | ST_DAILY_BOS_RETEST | 263 | 46.01 | −0.633 % | 0.60 |
| 19 | EMA20_PULLBACK_FVG_ENGULFING | 194 | 47.94 | −0.651 % | 0.58 |

Conclusions:

* **No strategy earns its costs.** The spread between best and worst (−0.145 % to −0.651 %) is one
  order of magnitude smaller than the gap to break-even.
* **Rank ordering is stable enough to act on the bottom.** 15–19 stay below −0.45 % with samples of
  194–1,159 trades. They should be **disabled**, not tuned.
* **1–3 are the only defensible keepers** if the strategy layer is rebuilt: they sit closest to zero.
* **Ablation of a single family is not possible from this data.** The "Smart Money", "order block"
  and "FVG" strategies are the same code path in several cases, and the trigger/confirmation
  families (RSI, MACD, VWAP, EMA, ATR) are combined inside each strategy rather than exposed as
  separate switches. Any per-indicator ablation would measure a different strategy, not the
  indicator. That test needs a feature-level design, not a strategy-level one.
* Ablation of **combinations** was done by the arbitration chain itself (§2.8): the conjunction of
  regime + HTF + trigger + ML improves the sample from −0.41 % to −0.05 %.

---

## 4. Symbol-wise performance (delivered book)

| Symbol | Trades | Win % | Expectancy | PF |
|---|---|---|---|---|
| LT | 18 | 83.33 | +1.350 % | 3.98 |
| ITC | 14 | 85.71 | +1.297 % | 30.33 |
| KOTAKBANK | 4 | 75.00 | +0.676 % | 1.96 |
| SBIN | 36 | 63.89 | +0.485 % | 1.60 |
| INFY | 6 | 66.67 | +0.320 % | 1.28 |
| MARUTI | 24 | 58.33 | −0.169 % | 0.90 |
| HDFCBANK | 9 | 44.44 | −0.277 % | 0.77 |
| TCS | 14 | 57.14 | −0.725 % | 0.61 |
| BHARTIARTL | 21 | 47.62 | −0.940 % | 0.52 |
| AXISBANK | 16 | 37.50 | −1.105 % | 0.42 |
| ICICIBANK | 10 | 20.00 | −1.238 % | 0.26 |
| RELIANCE | 4 | 0.00 | −1.624 % | 0.00 |

Only **SBIN** (36) clears the 30-trade bar, at +0.49 %. LT and ITC look excellent but have 18 and 14
trades; that is not evidence. **Do not drop symbols on this table** — 12 symbols × 2 horizons with
~15 trades each is far below the sample needed to separate skill from variance.

---

## 5. Regime, volatility, trend and horizon

| Segment | Trades | Win % | Expectancy | PF |
|---|---|---|---|---|
| WEAK_BULLISH_TREND | 147 | 61.22 | +0.189 % | 1.19 |
| WEAK_BEARISH_TREND | 33 | 45.45 | −0.833 % | 0.53 |
| UPTREND (EMA50 > EMA200) | 130 | 53.08 | −0.198 % | 0.85 |
| DOWNTREND (EMA50 < EMA200) | 50 | 72.00 | +0.520 % | 1.61 |
| Vol LOW / MID / HIGH | 61 / 60 / 59 | 57.4 / 55.0 / 62.7 | +0.05 / −0.09 / +0.04 % | 1.05 / 0.94 / 1.04 |
| Horizon general | 93 | 56.99 | −0.082 % | 0.94 |
| Horizon short_term | 87 | 59.77 | +0.090 % | 1.09 |
| Entry BREAKOUT | 53 | 58.49 | +0.021 % | 1.03 |
| Entry PULLBACK | 127 | 58.27 | −0.007 % | 1.00 |
| Hold LOW (1–3 bars) | 89 | 58.43 | −0.223 % | 0.85 |
| Hold MID (4–5 bars) | 36 | 72.22 | +0.529 % | 1.53 |
| Hold HIGH (6–7 bars) | 55 | 49.09 | +0.019 % | 1.02 |

Trend direction is the only segment with a large spread (−0.20 % up-trend versus +0.52 %
down-trend), and it is the wrong way round for a long-only product: the platform earns on **short**
signals in down-trends. See §11 for why that is not tradable in cash equity.

**Session timing is not measurable.** The harness runs on daily bars, so there is no intraday
session. Weekday is measured and is noise (§2.8).

---

## 6. BUY versus SELL

| Side | Trades | Win % | Expectancy | PF |
|---|---|---|---|---|
| BUY | 124 | 52.42 | −0.218 % | 0.84 |
| SELL | 56 | 71.43 | +0.487 % | 1.57 |

The whole positive tail of the delivered book comes from SELL signals. Two caveats:

1. The harness fills SELL as a **short**. NSE cash delivery cannot short; that requires F&O, which
   the platform does not model, size or margin.
2. The window contains a strong down-leg, so shorts were helped by the sample period.

Therefore the only side with measured positive expectancy is the side the platform cannot execute
in its stated delivery product. This is a real result and a real constraint at the same time.

---

## 7. ML performance

Pooled out-of-fold, 4,608 predictions, 12 symbols, purged + embargoed expanding-window CV.

| Metric | Value | Reference |
|---|---|---|
| Base rate (P target before stop) | 0.2789 | — |
| Brier | 0.1951 | base-rate Brier 0.1999 |
| Brier skill vs base rate | **+2.4 %** | 0 % = useless |
| Log loss | 0.5764 | ln(2) = 0.693 |
| ROC-AUC | **0.5913** | 0.5 = random |
| PR-AUC | **0.3534** | 0.279 = random |
| Accuracy @ 0.5 | 0.7235 | always-no = 0.7211 |
| Precision | 0.1339 | — |
| Recall | 0.0107 | — |

Calibration: every out-of-fold probability lands in the 0.2–0.4 bin, with mean prediction 0.323 and
actual 0.3229. The model is **calibrated but compressed** — it sorts trades weakly and never states
confidence. That is why the earlier fixed 0.50 hurdle vetoed 464 of 466 SELL/BUY signals: no
probability could reach it.

Feature importance (SBIN, mean over folds): `atr_pct` 38.0, `dist_support_20_pct` 36.5,
`ema_50_200_spread` 34.5, `adx_14` 33.0, `ema_20_50_spread` 24.0, `causal_ob_proximity` 23.5,
`ret_5` 22.5. Volatility and distance-to-structure dominate; the model is mostly a regime/volatility
detector.

Concept drift (PSI, first half versus second half): `atr_pct` **0.586**, `adx_14` 0.232. A PSI above
0.25 is usually treated as a material shift. Volatility state changed enough between halves that a
model trained on the first half is not calibrated for the second. This is consistent with the fold
split in §8 (F2 negative, F3 positive).

Verdict: the ML layer is a **weak ranker**, not a veto. It should gate nothing by itself. Its current
use (hurdle = base rate) is defensible because it removes the worst 425 trades (−0.437 %), but it
should be replaced by a ranked selection on the probability, and it must be re-fitted on a rolling
window if drift stays at this level.

---

## 8. Walk-forward results

Three chronological folds of the candidate stream. No parameter was tuned on any fold; the exit
experiments are reported per fold so a config that works in one period cannot hide.

| Population | F1 (2024-04 → 2025-01) | F2 (2025-01 → 2025-10) | F3 (2025-10 → 2026-06) |
|---|---|---|---|
| Candidate, base exits | 917 · −0.560 % | 842 · −0.527 % | 917 · −0.150 % |
| Delivered, fixed 2.5 % | **0 trades** | 73 · −0.541 % | 103 · +0.301 % |
| Delivered, plan `target_1` | **0 trades** | 61 · −0.497 % | 88 · +1.026 % |
| Delivered, trail 2.5×ATR | **0 trades** | 52 · **+0.267 %** | 53 · **+2.425 %** |

Two hard facts:

1. **F1 has no delivered trades at all.** The out-of-fold ML probability does not exist for the first
   ~200 bars (expanding-window CV needs training history), so `ML_VETO` blocks every candidate until
   the folds start producing predictions. The delivered history is therefore **two folds, not
   three**, and every delivered number in this report is a 2025–2026 measurement.
2. **The delivered edge flips sign between folds** under the base and plan exits (−0.54 % → +0.30 %,
   −0.50 % → +1.03 %). This is not a stable edge; it is a strategy that is right in one regime and
   wrong in the other. The candidate pool stays negative in all three folds, which is the more
   reliable statement.

Confidence intervals (bootstrap, per trade):

| Config | Trades | Expectancy | 95 % CI | Positive folds |
|---|---|---|---|---|
| Delivered, fixed 2.5 % | 176 | −0.048 % | [−0.457, +0.331] | 1 of 2 |
| Delivered, plan `target_1` | 149 | +0.403 % | [−0.099, +0.940] | 1 of 2 |
| Delivered, plan + hold 15 | 130 | +0.702 % | [−0.007, +1.423] | 1 of 2 |
| Delivered, trail 2.5×ATR | 105 | **+1.356 %** | **[+0.267, +2.474]** | **2 of 2** |
| Delivered, trail 1.5×ATR | 112 | +1.000 % | [+0.142, +1.901] | 1 of 2 |
| Candidate, any config | 1,055–2,676 | −0.084 % to −0.656 % | all below 0 | 0 of 3 |

A trailing stop is the **only** rule that is positive in every fold it can be tested in, and the only
one whose interval excludes zero. It is still 105 trades over 15 months on 12 symbols.

---

## 9. Cost sensitivity

Same trades, cost line scaled. This separates friction from signal.

| Cost multiplier | Delivered expectancy | Delivered PF | Candidate expectancy | Candidate PF |
|---|---|---|---|---|
| 0.0× | **+0.281 %** | 1.27 | −0.084 % | 0.94 |
| 0.5× | +0.116 % | 1.11 | −0.248 % | 0.82 |
| 1.0× (actual) | −0.048 % | 0.97 | −0.412 % | 0.71 |
| 1.5× | −0.212 % | 0.84 | −0.576 % | 0.62 |
| 2.0× | −0.377 % | 0.72 | −0.740 % | 0.54 |

Break-even cost multiplier for the delivered book: **≈ 0.85×** of the modelled cost. In other words
the current gross edge is smaller than the real, unavoidable cost of a round trip. Slippage
sensitivity is steep: +0.16 pp of expectancy for every 0.5× change in the cost line.

Gap risk: 7 of 176 exits (4.0 %) gapped through the stop, at −4.74 % average, versus −3.42 % for a
normal stop. Gap risk is real but small in large caps; it is not the main leak.

---

## 10. Improvements implemented

Only two changes were made, and neither changes trading behaviour:

1. **`BacktestingEngine.run_signal_series_backtest(target_prices=...)`** — optional per-bar exit
   targets. When a trade carries its own target and the level is on the profitable side of the fill,
   the exit uses it; otherwise the fixed percentage applies. Default `None` keeps every existing
   caller identical. This lets a harness backtest the exit rule the risk plan actually publishes.
2. **Harnesses now exit where the plan says.** `backend/scripts/arbitration_metrics.py` builds a
   per-bar `target_1` series from `RiskManagementEngine.evaluate_risk_gate` and passes it to the
   engine. `backend/scripts/edge_discovery.py` does the same through its own simulator.

Not implemented, deliberately:

* **Trailing stop in production.** Evidence is the best in this study (+1.36 %, CI [0.27, 2.47],
  positive in both evaluable folds) but rests on 105 trades, two folds, and is *negative* on the
  candidate pool. That is not enough to change how the platform exits real signals. Recommended next
  step, with the exact test to run, in §12.
* **New strategies or indicators.** No evidence supports adding any; the existing ones are
  collectively unprofitable before costs.
* **Disabling strategies.** The bottom five have 194–1,159 trades each and all sit below −0.45 %.
  Disabling them is justified by evidence, but it is a product decision (fewer signals, less choice)
  and was not taken without approval.

---

## 11. Before-and-after comparison

Identical data, identical entries, identical costs. The only difference is the exit level.

| | Fixed 2.5 % target (old) | Risk plan `target_1` (new) | Change |
|---|---|---|---|
| Trades | 176 | 149 | −27 |
| Win rate | 57.39 % | 54.36 % | −3.0 pp |
| Average win | 2.03 % | 3.19 %* | +1.16 pp |
| Average loss | 2.84 % | 2.54 %* | −0.30 pp |
| Payoff ratio | 0.713 | 1.26* | **+0.55** |
| Break-even win rate | 58.4 % | 44.3 % | −14.1 pp |
| Net expectancy | −0.048 % | **+0.403 %** | **+0.451 pp** |
| Profit factor | 0.97 | 1.36 | +0.39 |
| Max drawdown | 9.02 % | 6.99 % | −2.0 pp |

\* from the confirmatory `arbitration_metrics.py` run (158 trades, net +13.1 %), same rule and window.

Win rate falls and payoff rises: the plan's resistance-capped targets are further away, so fewer
trades reach them, but each winner pays for more than one loser. That is the correct trade-off and it
moves the break-even bar below the achieved win rate for the first time.

**This is not proof of profitability.** The interval is [−0.099, +0.940] and the two evaluable folds
disagree in sign.

---

## 12. Statistical confidence and what would change the conclusion

| Claim | Evidence | Confidence |
|---|---|---|
| Candidate pool has negative expectancy | 2,676 trades, CI [−0.517, −0.304] | **High** |
| Costs are not the origin of the candidate loss | −0.084 % at zero cost | **High** |
| Every arbitration stage rejects worse trades than it delivers | 5 independent books, 4 CIs below zero | **High** |
| Fixed 2.5 % target understated the delivered book | paired comparison, same entries | **High** |
| Delivered book has positive expectancy at plan targets | 149 trades, CI [−0.099, +0.940] | **Low** |
| Trailing stop improves the delivered book | 105 trades, CI [0.267, 2.474], 2/2 folds | **Low–moderate** |
| ML adds incremental value | AUC 0.591, skill +2.4 % | **Low** |
| The platform is profitable | no fold set, no portfolio test | **Not supported** |

To raise the trailing-stop claim from "low–moderate" to "actionable", three things are needed:

1. **Widen the universe** from 12 to at least 40–50 liquid names, so 105 trades becomes 400+.
2. **Fill the F1 hole**: replace the hard ML veto for bars without an out-of-fold probability with a
   neutral pass, or start the delivered record after the first OOF fold and say so. Either way, get
   three evaluable folds.
3. **Test the trailing stop out of sample** on a window that ended after this study (for example
   2023-01 → 2023-12), not on a fold taken from the same 2024–2026 data.

Only then should `trail_atr_mult` become a production setting.

---

## 13. Remaining weaknesses

* **Sample size.** 176 delivered trades, 149 at plan targets. Every delivered conclusion is fragile.
* **One fold of delivered history is missing** because the ML veto blocks bars without an OOF
  prediction (§8). This is a structural gap, not a bug, but it removes a third of the window.
* **12 large caps that still trade today.** Survivorship bias is small but non-zero.
* **Daily bars only.** No intraday session, no order-flow, no true breakout quality (intrabar
  structure), no F&O (OI, PCR), no delivery-percentage data.
* **One candidate per bar.** When several strategies fire, the first in registry order is used,
  because per-bar `selection_score` exists only inside `SignalService`.
* **The trigger stage is a causal mirror** of the breakout/pullback rule, not the full six-gate
  `EntryQualityEvaluator`.
* **Confidence is constant** in the harness, so hysteresis only exercises its clocks.
* **No portfolio layer.** Positions are sized per (symbol, horizon) sleeve at 1 % risk with a 20 %
  notional cap. Correlation limits, sector caps and simultaneous exposure are not simulated.
* **SELL expectancy is not executable** in cash delivery. A correct measurement needs an F&O model
  with margins, lot sizes and expiry.
* **ML runs are not bit-reproducible** (threaded training), so delivered counts vary by ~5 trades
  between runs.
* **Partial exits, dynamic R:R and volatility-scaled sizing** were not tested. Each needs its own
  paired experiment and its own sample.
* **No strategy-level ablation of individual indicators** was possible; the strategies are
  conjunctive code paths, not switchable features.

---

## 14. Reproduce

```bash
cd backend
./.venv/Scripts/python.exe scripts/edge_discovery.py --json ../docs/edge_discovery_metrics.json \
    --cache /tmp/edge_cache_full.json          # ~25 min, needs network
./.venv/Scripts/python.exe scripts/edge_discovery.py --reuse /tmp/edge_cache_full.json \
    --json ../docs/edge_discovery_metrics.json # analysis only, ~1 min
./.venv/Scripts/python.exe scripts/arbitration_metrics.py --json ../docs/arbitration_metrics.json
```

Tests: `backend/tests/test_edge_discovery.py` (23 tests) covers the simulator's causality
(next-open fill, no overlapping positions, gap-through-stop, time stop, trailing and break-even
ratchets, MFE/MAE signs, plan-level exits), its parity with `BacktestingEngine`, the per-trade target
support, the cost scaling, and the statistics (Wilson interval, bootstrap CI, terciles, chronological
folds, PSI).
