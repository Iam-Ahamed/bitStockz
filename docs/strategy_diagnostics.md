# Strategy Diagnostics (Phase 2, Tasks 2–3)

**Question:** why do the raw signals lose money, and which strategies deserve to survive?

**Answer:** the raw pool loses because the entry rule finds no directional edge at all — every
stock, every sector, every regime, every entry type, every stop width is negative. Two specific
structural problems are measurable: a second pair of duplicate strategies was found, and the risk
plan's minimum R:R of 1.5 combined with a 3.6 % average stop means the target sits at 0.74 R, which
needs a 58 % win rate. The pool delivers 52 %.

Source: `docs/phase2_metrics.json` (`task2_segments`, `task2_failure_patterns`,
`task3_strategy`). Candidate book = 2,676 trades, all costs included. The per-stock,
ML-probability-bucket and higher-timeframe-confirmation cuts were added to the harness on
2026-12-10 and replay the same 2,676-trade book.

---

## 1. The candidate book in one line

| Metric | Value |
|---|---|
| Trades | 2,676 |
| Win rate | 51.98 % |
| Expectancy | **−0.412 %** (CI −0.517 … −0.304) |
| Profit factor | 0.71 |
| Average win / loss | +2.008 % / −3.032 % |
| Average cost | 32.77 bps |
| Expectancy at zero cost | −0.084 % |

Costs deepen the loss but do not cause it. The entry layer is negative before any charge.

## 2. Segment results (only buckets with ≥ 30 trades)

### By sector

| Sector | Trades | Expectancy | Win rate |
|---|---|---|---|
| Auto | 228 | −0.143 % | 57.5 % |
| FMCG | 208 | −0.267 % | 51.9 % |
| Telecom | 225 | −0.365 % | 54.2 % |
| IT | 462 | −0.376 % | 55.2 % |
| Financials | 1,108 | −0.387 % | 50.9 % |
| Energy | 220 | −0.537 % | 49.1 % |
| Industrials | 225 | −0.941 % | 45.8 % |

No sector is positive. Industrials is the worst by a wide margin; Auto and FMCG are least bad.
A sector filter would only choose between losses.

### By stock

| Symbol | Trades | Expectancy | Win rate | CI 95 % |
|---|---|---|---|---|
| SBIN | 232 | −0.129 % | 56.5 % | −0.491 … +0.219 |
| MARUTI | 228 | −0.143 % | 57.5 % | −0.508 … +0.204 |
| HDFCBANK | 200 | −0.196 % | 48.0 % | −0.539 … +0.126 |
| ITC | 208 | −0.267 % | 51.9 % | −0.625 … +0.071 |
| TCS | 229 | −0.294 % | 55.9 % | −0.667 … +0.066 |
| BHARTIARTL | 225 | −0.365 % | 54.2 % | −0.748 … −0.005 |
| ICICIBANK | 215 | −0.427 % | 47.9 % | −0.769 … −0.081 |
| INFY | 233 | −0.456 % | 54.5 % | −0.830 … −0.050 |
| AXISBANK | 243 | −0.502 % | 53.5 % | −0.858 … −0.146 |
| RELIANCE | 220 | −0.537 % | 49.1 % | −0.885 … −0.173 |
| KOTAKBANK | 218 | −0.670 % | 47.7 % | −1.040 … −0.302 |
| LT | 225 | −0.941 % | 45.8 % | −1.356 … −0.524 |

All twelve names are negative. Seven of twelve have a CI that excludes zero; the other five have a
negative point estimate but a CI that spans zero — none is reliably positive. The loss is a property
of the entry rule across the whole universe, not one broken symbol; a per-symbol filter would again
just rank losses. This is exactly the Industrial-sector effect (LT) seen in the sector cut.

### By volatility, trend and volume

| Dimension | Bucket | Trades | Expectancy | Win rate |
|---|---|---|---|---|
| ATR % | HIGH | 890 | −0.258 % | 58.9 % |
| ATR % | MID | 894 | −0.511 % | 50.9 % |
| ATR % | LOW | 892 | −0.467 % | 46.2 % |
| ADX | ≥ 30 | 630 | −0.293 % | 55.1 % |
| ADX | 20–30 | 970 | −0.384 % | 53.2 % |
| ADX | < 20 (chop) | 1,076 | −0.507 % | 49.1 % |
| RSI | < 30 | 232 | −0.224 % | 61.2 % |
| RSI | 30–55 | 1,374 | −0.390 % | 52.6 % |
| RSI | ≥ 55 | 1,070 | −0.481 % | 49.2 % |
| Relative volume | ≥ 2.0× | 362 | −0.287 % | 55.3 % |
| Relative volume | 1.3–2.0× | 691 | −0.338 % | 54.4 % |
| Relative volume | < 0.7× | 381 | −0.417 % | 51.2 % |
| Trend | SIDEWAYS / LONG | 37 | **+0.215 %** | 59.5 % |

Direction is consistent: higher volatility, higher ADX, more relative volume and oversold RSI
are all **less bad**. Nothing crosses zero except a 37-trade sideway-long bucket, which is a
sample artefact and must not be traded.

Liquidity could not be segmented: all 12 names trade above ₹200 crore per day, so the whole
book sits in one bucket. Liquidity is not a discriminator in this universe.

### By ML probability bucket (out-of-fold only)

| ML tercile | Trades | Expectancy | Win rate | PF |
|---|---|---|---|---|
| LOW | 758 | −0.258 % | 53.7 % | 0.80 |
| MID | 758 | −0.463 % | 51.3 % | 0.69 |
| HIGH | 757 | −0.321 % | 54.2 % | 0.77 |
| UNKNOWN (no OOF prob) | 403 | **−0.776 %** | 45.9 % | 0.53 |

The ML score does **not** rank outcomes: HIGH is not better than LOW, and MID is the worst scored
tercile. The only strong separation is the **UNKNOWN** bucket — candidates for which no out-of-fold
probability existed are the worst of all. That is the fold-1 missing-prediction defect described in
`docs/arbitration_diagnostics.md`, not evidence that the model works. A model filter is not
supported by this cut.

### By higher-timeframe confirmation (MTF engine)

| HTF bias vs side | Trades | Expectancy | Win rate | PF | CI 95 % |
|---|---|---|---|---|---|
| ALIGNED | 1,337 | −0.360 % | 52.6 % | 0.74 | −0.505 … −0.214 |
| CONFLICT | 949 | −0.354 % | 53.2 % | 0.76 | −0.525 … −0.178 |
| NEUTRAL (no bias) | 390 | **−0.730 %** | 46.9 % | 0.55 | −1.006 … −0.447 |

Higher-timeframe conflict does **not** explain losses: conflicted trades lose the same 0.35 % as
aligned ones (0.006 pp difference, well inside the CI). The brief's hypothesis that trading against
the higher timeframe is a failure mode is **rejected**. The only telling split is NEUTRAL — when the
MTF engine had no directional view at all, the trade is twice as bad. That points at *absence of
conviction*, not disagreement, and is a hypothesis for the roadmap, not a validated filter.

### By entry, stop and R:R

| Dimension | Bucket | Trades | Expectancy |
|---|---|---|---|
| Entry type | WATCH | 1,135 | −0.358 % |
| Entry type | BREAKOUT | 549 | −0.433 % |
| Entry type | PULLBACK | 992 | −0.462 % |
| Planned R:R | 1.5–2.5 | 2,676 | −0.412 % |
| Stop width | WIDE (> 3.5 %) | 1,907 | −0.430 % |
| Stop width | MID | 765 | −0.372 % |

Every candidate carries *exactly* the same planned R:R bucket. The risk manager pins
`target_1` so tightly that R:R stops being a variable: the average stop is 3.642 % of entry and
the target is 2.5 %, i.e. **0.74 R**. At a 0.71 payoff ratio the break-even win rate is 58.4 %;
the book wins 52 %. That single arithmetic fact explains most of the loss.

### By holding period — the strongest single split

| Holding bars | Trades | Expectancy | Win rate | PF |
|---|---|---|---|---|
| 1–2 | 1,008 | **+0.172 %** | 67.2 % | 1.12 |
| 3–5 | 708 | −0.669 % | 54.8 % | 0.64 |
| 6+ | 960 | −0.835 % | 34.0 % | 0.38 |

Trades that resolve in one or two bars make money. Trades that are still open after five bars
lose heavily. This is not an entry edge; it is a statement about exits and about the trade
quality that survives the first two bars. It is the basis of the exit experiments.

## 3. Failure-pattern tests

Each pattern was tested as a predicate on the candidate book and compared with the rest.

| Pattern | Trades | Share | Expectancy | Rest | Verdict |
|---|---|---|---|---|---|
| Never in profit (MFE ≤ 0) | 68 | 2.5 % | −3.827 % | −0.323 % | Real, but a consequence of the exit |
| No consensus (1 strategy) | 744 | 27.8 % | −0.525 % | −0.369 % | Real |
| Low ADX (< 20, chop) | 1,076 | 40.2 % | −0.507 % | −0.348 % | Real |
| Wide stop (> 3.5 %) | 1,905 | 71.2 % | −0.431 % | −0.365 % | Weak |
| Volume surge (> 2×) | 353 | 13.2 % | −0.295 % | −0.430 % | The pattern helps |
| High ADX (> 30) | 623 | 23.3 % | −0.313 % | −0.442 % | The pattern helps |
| Extended > 2 % from EMA20 | 1,508 | 56.4 % | −0.367 % | −0.470 % | The pattern helps |
| Late entry, gap > 0.5 % | 465 | 17.4 % | −0.183 % | −0.460 % | **Hypothesis rejected** |
| Higher-timeframe conflict | 949 | 35.5 % | −0.354 % | −0.360 % | **Hypothesis rejected** |

Four hypotheses from the brief are **not** supported by the data:

1. **Late entries are not the problem.** Gap-up entries are 0.28 pp *better* than the rest.
2. **Wide stops are not the problem.** They are 0.07 pp worse — inside the noise.
3. **False breakouts are not separable from breakouts.** BREAKOUT, PULLBACK and WATCH are all
   negative and within 0.1 pp of each other.
4. **HTF conflict is not the problem.** Trades taken against the MTF bias lose 0.006 pp *less* than
   aligned trades; neither bucket is distinguishable. (See the NEUTRAL finding above: missing bias,
   not opposing bias, is the weak signal.)

The supported failure patterns are chop (low ADX), no consensus, and never getting into profit.
The first two are entry filters; the third is an exit problem.

## 4. Strategy audit

Twenty strategies produced trades in the candidate book.

### Duplicates and overlap

| Pair | Runs compared | Relation |
|---|---|---|
| `ST_DAILY_FVG_ORDER_BLOCK` ↔ `ST_MULTI_TIMEFRAME_SMC` | 12 / 12 | identical signal series |
| `ST_DELIVERY_SPIKE` ↔ `ST_RELATIVE_STRENGTH_BREAKOUT` | 12 / 12 | identical signal series |

The first pair was known from Phase 1. **The second pair is new.** Two independent-looking
strategies emit exactly the same ±1 series on every symbol and horizon, so any majority vote or
"number of agreeing indicators" count is inflated. The meta-labeler now collapses identical
series before voting (see `docs/arbitration_diagnostics.md` §6).

### Standalone ranking (pooled, all folds)

| Strategy | Trades | Expectancy | PF | Positive folds |
|---|---|---|---|---|
| `SUPERTREND_ADX_VOLUME` | 193 | **+0.083 %** | 1.08 | 2 / 3 |
| `ST_20D_HIGH_BREAKOUT` | 128 | **+0.069 %** | 1.04 | 2 / 3 |
| `ANCHORED_VWAP_VP_ORDER_BLOCK` | 59 | −0.005 % | 0.98 | 2 / 3 |
| `ST_EMA20_PULLBACK` | 246 | −0.414 % | 0.71 | 0 / 3 |
| `ST_SUPERTREND_EMA50` | 276 | −0.474 % | 0.69 | 0 / 3 |
| `EMA_9_20_VWAP_RSI` | 860 | −0.488 % | 0.67 | 0 / 3 |
| `ST_DAILY_FVG_ORDER_BLOCK` | 467 | −0.495 % | 0.67 | 0 / 3 |
| `ST_DAILY_BOS_RETEST` | 61 | −0.496 % | 0.64 | 1 / 3 |
| `ADX_EMA50_HTF_STRUCTURE` | 44 | −1.087 % | 0.40 | 0 / 3 |
| `ATR_DONCHIAN_RS_NIFTY` | 19 | −1.125 % | 0.42 | 0 / 3 |

Three strategies are non-negative and positive in two of three folds. All three are **negative
in fold 1**, and fold 1 is the period where no delivered trades exist because the ML gate had
no out-of-fold probability. With 59–193 trades each and fold 1 negative, none of these is
proven. The credible reading: the least bad strategies are trend-continuation breakouts with
volume or ADX confirmation, and the worst clusters are Mean-reversion and pattern-only SMC
setups.

Four strategies have fewer than 30 trades (`ST_GAP_FILL` 10, `ORB_VWAP_REL_VOLUME` 6,
`EMA20_PULLBACK_FVG_ENGULFING` 5, plus the 14-trade `RSI_OBV_DIVERGENCE_SUPPORT`). Their numbers
are not usable for decisions.

### Does "more agreeing strategies" mean more confirmation?

| Same-direction strategies firing | Trades | Expectancy |
|---|---|---|
| 1 | 744 | −0.525 % |
| 2 | 903 | −0.383 % |
| 3 | 520 | −0.722 % |
| 4+ | 509 | **+0.018 %** |

The relationship is not monotone, and the 3-agreement bucket is the worst in the book. Two of
the seven strategies are duplicates, so much of this "agreement" is one rule counted twice. The
4+ bucket is the only non-negative one, but it is a post-hoc cut on 509 trades and must be
treated as a hypothesis, not a filter.

## 5. What this means

1. The problem is the entry layer, not the cost model and not one bad strategy. It is uniform
   across all twelve stocks (all negative; seven of twelve CIs exclude zero) and across every
   sector.
2. The R:R geometry is structurally unprofitable: 0.74 R needs a 58.4 % win rate.
3. Fast resolution is where the money is; slow trades destroy the book.
4. Two duplicate pairs inflate any consensus measure. One is newly discovered.
5. Higher-timeframe conflict is a **non-factor**; the weak signal is *no* HTF bias (NEUTRAL,
   −0.730 %). The ML probability buckets are non-monotone and do not rank outcomes; the worst
   bucket is the missing-prediction (UNKNOWN) one.
6. Three strategies are "least bad" but none is proven, and all fail in fold 1.

No strategy was removed, disabled or reweighted. That is a product decision for the roadmap.
