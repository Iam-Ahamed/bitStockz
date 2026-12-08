# bitStockz Quantitative Signal Pipeline — Phase 0 Audit (`DOMS` Case & Architecture Review)

**Date:** 2026-12-07  
**Scope:** Full read-only audit of signal decisioning, strategy selection, trade level construction, MTF confirmation, ML ensemble & calibration, risk gating, explanation generation, empirical validation/backtesting, and duplicate computations across backend and frontend.  
**Rule:** Zero code changes made in Phase 0. All file paths, symbols, and line numbers below are verified directly against the current repository.

---

## 1. End-to-End Pipeline Trace (Where Each Output Is Produced)

### 1.1 Final Action (`BUY` / `SELL` / `WAIT`) & `"Avoid / high risk"`
- **Core decision (`BUY` / `SELL` / `WAIT`)**: `SignalGenerationEngine.generate()` in [`backend/app/engines/signals/generator.py`](file:///d:/bitStockz/backend/app/engines/signals/generator.py#L27-L143):
  - Combines weighted engine scores (`technical: 0.25`, `price_action: 0.15`, `smc: 0.20`, `ict: 0.15`, `mtf: 0.15`, `ml: 0.10`) plus `+4.0` / `-4.0` if `best_setup["confirmed"]` (`L44-L61`).
  - Applies regime threshold (`28.0` for `HIGH_VOLATILITY_MARKET` / `UNUSUAL_MARKET_CONDITIONS`, `20.0` otherwise, `L63-L71`).
  - Only downgrades to `WAIT` if `risk_plan.approved == False` (`L89-L91`).
  - **Gap**: Does **not** check ML direction or probability veto (in DOMS, `ML = -46.0` with `27%` bullish / `73%` bearish contributed `-4.6`, which was overwhelmed by `Technical +95`, `PA +73`, `MTF +69.7` to emit `BUY`), does **not** check SMC `PREMIUM` zone, does **not** check `RSI` overextension, does **not** run institutional risk controls, and does **not** check `quality_level == "Avoid / high risk"`.
- **Stale-data hard block**: `SignalService._analyze_stock_sync()` in [`backend/app/services/signal_service.py`](file:///d:/bitStockz/backend/app/services/signal_service.py#L309-L318) resets `signal.action = SignalAction.WAIT` if `not primary_rep.allow_signal_generation or primary_rep.is_stale`.
- **Quality label (`"Avoid / high risk"` vs `"High-quality setup"`)**: Computed **separately** in `RiskAdjustedRankingEngine.score()` ([`backend/app/engines/screener/ranking.py`](file:///d:/bitStockz/backend/app/engines/screener/ranking.py#L124-L138)):
  - Sets `quality_level = "Avoid / high risk"` whenever `regime == "UNUSUAL_MARKET_CONDITIONS" or atr_pct >= 5.0` (`L126-L127`), **without changing `signal.action` or `risk_plan.approved`**.
  - Rendered below the `BUY` pill in [`SignalsTable.tsx`](file:///d:/bitStockz/frontend/src/components/terminal/SignalsTable.tsx#L749-L754).
- **UI label `"BUY"` vs `"ML VALIDATED"`**:
  - `SignalDetailPanel.tsx` renders `signal.action` (`BUY`) at [`L150-L152`](file:///d:/bitStockz/frontend/src/components/terminal/SignalDetailPanel.tsx#L150-L152) and renders `"ML VALIDATED"` solely from `mlPrediction?.production_ready` at [`L162-L169`](file:///d:/bitStockz/frontend/src/components/terminal/SignalDetailPanel.tsx#L162-L169) without checking predicted direction (`bullProb >= 0.5`).

### 1.2 Strategy Evaluation & Selection
- **Strategy evaluation**: `StrategyRegistry.evaluate_all()` in [`backend/app/engines/strategies/registry.py`](file:///d:/bitStockz/backend/app/engines/strategies/registry.py#L80-L113) loops across `COMBINATION_STRATEGIES + horizon_strategies`:
  - `combinations.py` strategies (`EMA_9_20_VWAP_RSI` at [`combinations.py:L28-L56`](file:///d:/bitStockz/backend/app/engines/strategies/combinations.py#L28-L56), `SUPERTREND_ADX_VOLUME` at `L70-L101`, `ATR_DONCHIAN_RS_NIFTY` at [`L315-L340`](file:///d:/bitStockz/backend/app/engines/strategies/combinations.py#L315-L340)) hardcode `confirmed=True` (or only check volume/HTF, ignoring historical PF/expectancy/sample size).
  - `_BaseShortTermStrategy._finalize()` ([`short_term.py:L141`](file:///d:/bitStockz/backend/app/engines/strategies/short_term.py#L141)) checks `ShortTermOpportunityEvaluator.evaluate()` which checks `R:R >= 1.5`, `liquidity`, `adverse_regime` (`UNUSUAL_MARKET_CONDITIONS` blocks `short_term` strategies, but NOT `"general"` combination strategies!), and `prob_target >= 0.42`, still without requiring `trades >= 30`, `PF >= 1.3`, or positive expectancy.
- **Dynamic ranking**: `DynamicStrategySelector.score_and_select()` in [`backend/app/engines/strategies/selector.py`](file:///d:/bitStockz/backend/app/engines/strategies/selector.py#L40-L119):
  - Computes `selection_score`. For `historical_performance`, `trades >= 3` gives only up to a `-5.0` penalty when `PF < 1.0` (`L88-L90`), so negative-expectancy strategies (`PF 0.39–0.74`) remain `CONFIRMED` and win `SELECTED BEST`.
- **Root cause of DOMS strategy mismatch (`EMA_9_20_VWAP_RSI` vs `ATR_DONCHIAN_RS_NIFTY`)**:
  1. **Screener vs Stock Detail lookback & MTF mismatch**:
     - `_run_screener_sync` ([`signal_service.py:L699-L706`](file:///d:/bitStockz/backend/app/services/signal_service.py#L699-L706)) runs on `period="1y"` (~250 bars) and single timeframe `{tf: df}`. On `1y` data, `ATR_DONCHIAN_RS_NIFTY` won (`PF` / `OOS win=60% across 5 trades` on `1y` slice), and `DuplicateController` / DB persisted it (`HISTORICAL SIGNALS (DOMS)` -> `ATR_DONCHIAN_RS_NIFTY`, Entry `₹2,349.50`, Stop `₹2,289.41`).
     - `_analyze_stock_sync` ([`signal_service.py:L159-L203`](file:///d:/bitStockz/backend/app/services/signal_service.py#L159-L203)) fetches `730d` (494 bars) and 7 timeframes. On `2y` data, `EMA_9_20_VWAP_RSI` (`PF=0.74`, 79 trades) outscored `ATR_DONCHIAN_RS_NIFTY` (`PF=0.64`, 14 trades), so `AI Analysis Summary` and `SELECTED BEST` displayed `EMA_9_20_VWAP_RSI`.
  2. **Signal levels completely decouple from selected strategy**:
     - `SignalGenerationEngine.generate()` (`L73-L84`) receives `best_setup`, uses only `best_setup["confirmed"]` / `direction` (`+4.0` bonus), and discards `best_setup["entry_price"]`, `stop_loss_reference`, `target_reference`, and `target_2_reference`, calling `RiskManagementEngine.build_risk_plan()` from scratch (`Entry ₹2,349.50`, `Stop ₹2,289.41`, `T1 ₹2,439.63`).
     - Thus **three** different level sets coexist on one screen: `selected_strategy` (`EMA_9_20_VWAP_RSI`: `SL ₹2,336.52, T1 ₹2,372.86`), `Trade Setup & Risk Plan` (`SL ₹2,289.41, T1 ₹2,439.63`), and `HISTORICAL SIGNALS` (`ATR_DONCHIAN_RS_NIFTY`, `SL ₹2,289.41`).

### 1.3 Trade Levels (`entry`, `stop`, `targets`, `R:R`)
- **`BaseStrategy._build_levels()`** ([`base.py:L121-L150`](file:///d:/bitStockz/backend/app/engines/strategies/base.py#L121-L150)):
  - Sets `raw_sl = entry - 1.6 * atr_safe`, then computes `sl = max(raw_sl, support * 0.996)`.
  - **Bug**: No minimum ATR floor! Because `EMA_9_20_VWAP_RSI` passed `nearest_support` (`~₹2,345.90`?), `support * 0.996 = ₹2,336.52` was only `0.55%` below entry (`₹2,349.50`) despite `3.20%` ATR (`₹75.18`) — 6x tighter than 1 ATR! Conversely `ATR_DONCHIAN_RS_NIFTY` omitted `support`, yielding `₹2,229.32` (`1.6 * ATR`).
- **`RiskManagementEngine.build_risk_plan()`** ([`manager.py:L289-L398`](file:///d:/bitStockz/backend/app/engines/risk/manager.py#L289-L398)):
  - For `BUY`, computes `stop_loss = max(raw_stop, min(support * 0.996, entry - 0.8 * atr_14))` (`L318`).
  - Notice DOMS had `2349.50 - 0.8 * 75.18 ≈ ₹2,289.41` — it clamped the stop down to **`0.8 * ATR`**, below a `1.2 * ATR` noise floor!
  - `target_1` is capped by `nearest_resistance` only if `nearest_resistance > entry * (1 + 0.8 * t1_pct)` (`L325-L326`), otherwise `nearest_resistance` is ignored; `R:R >= 1.5` uses `MIN_RISK_REWARD_RATIO = 1.5`.

### 1.4 MTF Score & Alignment Label
- **Single source definition**: `MultiTimeframeEngine.evaluate()` in [`backend/app/engines/mtf/analyzer.py`](file:///d:/bitStockz/backend/app/engines/mtf/analyzer.py#L43-L115):
  - `STRONG_CONFLUENCE`: `len(biases) >= 2 and len(set(biases)) == 1` (`L101-L102`).
  - `MODERATE_CONFLUENCE`: `else abs(mtf_score) >= 20.0` (`L103-L104`).
- **Root cause of `+87.3 MODERATE` vs `+69.7 STRONG` contradiction**:
  - `_run_screener_sync` calls `mtf_engine.evaluate({tf: df})` with **only 1 timeframe (`1d`)**. Because `len(biases) == 1 < 2`, `len(biases) >= 2` is **False**, so a `1d` score of `+87.3` is classified as **`MODERATE_CONFLUENCE (+87.3)`** in the Screener (`SignalsTable.tsx:L874`) and Why-Selected text!
  - `_analyze_stock_sync` evaluates **all 7 timeframes**, filters to `short_term` (`15m, 1h, 1d, 1wk`, all 4 bullish -> `len(biases) == 4 >= 2`), computes a weighted average (`+69.7`), and classifies **`STRONG_CONFLUENCE (69.7)`**, ignoring that `5m` (`-17`, BEARISH) and `1m` (`-30`, BEARISH) displayed right next to it in `MultiTimeframeMatrix.tsx` are bearish!

### 1.5 ML Ensemble, Features, Labels & Regime
- **Features & Labels**: `FeatureEngineer` in [`backend/app/engines/ml/features.py`](file:///d:/bitStockz/backend/app/engines/ml/features.py#L9-L283):
  - `y_dir = 1.0 if fwd_r >= target_ret * 0.5 else 0.0` (`+1.0%` forward close over 5 bars for `short_term`, `L255`) — **not** aligned with the trade's ATR stop/target.
  - `y_t1_sl` triple barrier uses fixed `target_ret = 2.0%` vs `1.5 * ATR` stop over `5` bars (`L258-L268`), which does not match `RiskManagementEngine` (`0.8–1.8 * ATR` stop, `2.2–3.5%` target) or `1.5x ATR / 1.2x ATR` triple barrier.
- **Training, Calibration & Inference**: `MLPredictionEngine.predict_next()` ([`predictor.py:L138-L413`](file:///d:/bitStockz/backend/app/engines/ml/predictor.py#L138-L413)) + `TabularModelSuite` ([`models_tabular.py:L36-L179`](file:///d:/bitStockz/backend/app/engines/ml/models_tabular.py#L36-L179)):
  - Platt scaling via `LogisticRegression` is fit on OOF predictions; reliability curve bins are not returned.
  - **Zero hard ML direction gate** in `SignalGenerationEngine`.
- **Regime Definition (`UNUSUAL_MARKET_CONDITIONS`)**: [`regime_models.py:L306-L309`](file:///d:/bitStockz/backend/app/engines/market_intelligence/regime_models.py#L306-L309):
  - Triggered when `recent_changepoint_bars_ago <= 3` (CUSUM energy breakpoint on squared NIFTY returns) OR `|kalman_innovation_z| >= 3.2` (or `< 25` bars at `L268`).
  - **Inconsistency**: `BacktestingEngine._classify_bar_regime()` ([`backtesting/engine.py:L132-L149`](file:///d:/bitStockz/backend/app/engines/backtesting/engine.py#L132-L149)) and `FeatureEngineer.build_features()` (`L195-L201`) never compute `UNUSUAL_MARKET_CONDITIONS` historically, using simple `ATR%/ADX` or `realized_vol_20 > 28` rules instead!

### 1.6 Risk Gate & Institutional Checks
- **Signal generation** calls ONLY `RiskManagementEngine.build_risk_plan()` ([`manager.py:L289-L398`](file:///d:/bitStockz/backend/app/engines/risk/manager.py#L289-L398)), checking only `R:R >= 1.5` and `qty > 0`.
- **`evaluate_institutional_risk_checks()`** ([`manager.py:L179-L287`](file:///d:/bitStockz/backend/app/engines/risk/manager.py#L179-L287)) is **never called** by `SignalGenerationEngine` or `SignalService` — only manually via UI button *"Audit Sizing, Costs & 14 Risk Controls"* (`SignalDetailPanel.tsx:L359`).
- Neither function blocks/sizes down for `UNUSUAL_MARKET_CONDITIONS` or conflicts with `RiskAdjustedRankingEngine` (`"Avoid / high risk"`).

### 1.7 Explanation Text (`Why selected` / `Reasons Behind Prediction`)
- Built in `AIExplanationEngine.build_why_selected()` ([`explainer.py:L13-L94`](file:///d:/bitStockz/backend/app/engines/signals/explainer.py#L13-L94)) and assigned to `signal.rationale` (`signal_service.py:L380`, overwriting `SignalGenerationEngine.generate()`'s own `rationale`!).
- **Defects**:
  - `L66-L74`: Prints `"ML Ensemble (0/3 bullish; ...) is validated (OOF AUC=...)"` as a bullet inside *"Reasons Behind Prediction"* for a `BUY` signal even when `0/3` or `0/5` models are bullish!
  - `L78-L82`: Quotes `selected_strategy.historical_performance` regardless of `< 30` trades (`e.g. 5 trades`, `60%`), PF `< 1.0`, or negative expectancy, without confidence intervals.
  - `L85-L88`: Reads `risk_plan.approved` independently of `quality_level = "Avoid / high risk"`.

### 1.8 Backtesting & Strategy Stats Lookahead / Contradictions
- `BacktestingEngine.run_signal_series_backtest()` ([`backtesting/engine.py:L151-L250`](file:///d:/bitStockz/backend/app/engines/backtesting/engine.py#L151-L250)) defaults to `execute_next_open=True` (next-bar open + full India taxes/slippage).
- **However**, `BaseStrategy.evaluate_historical_performance()` ([`base.py:L78-L118`](file:///d:/bitStockz/backend/app/engines/strategies/base.py#L78-L118)) used by ALL strategy cards and `DynamicStrategySelector`:
  - **Enters at signal-bar close `closes[i]`** (same-bar close lookahead!)
  - Exits at fixed `closes[i + 5]` (no stops, no targets)
  - Charges **zero** Indian brokerage, STT, stamp duty, GST, or slippage!
- Meanwhile, `Empirical Strategy Validation` ([`MultiTimeframeMatrix.tsx:L90-L149`](file:///d:/bitStockz/frontend/src/components/terminal/MultiTimeframeMatrix.tsx#L90-L149)) displays `BacktestingEngine.run_ema_momentum_backtest()` ([`backtesting/engine.py:L49-L129`](file:///d:/bitStockz/backend/app/engines/backtesting/engine.py#L49-L129)), which backtests a hardcoded generic `EMA9/21` rule rather than the `selected_strategy` (`EMA_9_20_VWAP_RSI`), creating a completely unrelated stats panel (`-6.33%`, `35` trades, `PF=0.46`).

---

## 2. Complete Inventory of Duplicate Computations

| Quantity | Places Computed | Why They Diverge / Conflict |
|---|---|---|
| **Final Action / Risk Status** | 1. `SignalGenerationEngine.generate()` (`BUY`/`SELL`/`WAIT`)<br>2. `RiskAdjustedRankingEngine.score()` (`"Avoid / high risk"`)<br>3. `SignalDetailPanel.tsx` (`RISK APPROVED` / `CAPITAL PRESERVED`) | DOMS renders `BUY` + `RISK APPROVED` simultaneously with `"Avoid / high risk"`. |
| **Trade Levels (`entry`, `stop`, `T1`, `T2`, `R:R`)** | 1. `BaseStrategy._build_levels()` (`strategies/base.py:L121`)<br>2. `_BaseShortTermStrategy._finalize()` (`short_term.py:L113`)<br>3. `SupertrendAdxVolumeStrategy.evaluate()` (`combinations.py:L78`)<br>4. `RiskManagementEngine.build_risk_plan()` (`manager.py:L289`)<br>5. `BacktestingEngine.run_signal_series_backtest()` (`engine.py:L222`) | AI Summary names `EMA_9_20_VWAP_RSI` (`SL ₹2,336.52`), Trade Setup renders `build_risk_plan` (`SL ₹2,289.41`), Historical Signals logs `ATR_DONCHIAN` (`SL ₹2,229.32` vs risk stop `₹2,289.41`). |
| **MTF Score & Alignment Label** | 1. `MultiTimeframeEngine.evaluate()` (`analyzer.py:L98`)<br>2. `SignalService._analyze_stock_sync()` (`signal_service.py:L209`)<br>3. `_run_screener_sync()` single-TF `evaluate({tf: df})` (`L744`) | Single-TF `+87.3` -> `MODERATE_CONFLUENCE`; 4-TF subset `+69.7` -> `STRONG_CONFLUENCE`; 7-TF panel shows `5m`/`1m` bearish. |
| **Historical Strategy Edge / Stats** | 1. `BaseStrategy.evaluate_historical_performance()` (`250` bars in screener vs `494` bars in detail; 0-cost close-to-close)<br>2. `BacktestingEngine.run_ema_momentum_backtest()` (hardcoded EMA9/21 + Indian costs)<br>3. `StrategyValidationEngine.validate_strategy()` (purged CV) | Screener cites `60% win / 5 trades` (`ATR_DONCHIAN` on 1y), Strategy panel shows `35.71% / 14 trades` (on 2y), Empirical Validation shows `48.6% / 35 trades / PF=0.46` (`EMA_Momentum`). |
| **Market Regime Classification** | 1. `QuantitativeRegimeDetector.detect()` (`regime_models.py:L266`)<br>2. `BacktestingEngine._classify_bar_regime()` (`engine.py:L132`)<br>3. `FeatureEngineer.build_features()` causal proxy (`features.py:L195`) | Only #1 can produce `UNUSUAL_MARKET_CONDITIONS`; #2/#3 cannot evaluate per-regime performance consistently across `UNUSUAL_MARKET_CONDITIONS`. |
| **Risk Gate & Institutional Checks** | 1. `RiskManagementEngine.build_risk_plan()` (`R:R` & `qty > 0` only)<br>2. `RiskManagementEngine.evaluate_institutional_risk_checks()` (`11` controls, unused by signals)<br>3. `ShortTermOpportunityEvaluator.evaluate()` (`short_term.py:L21`) | Signals bypass 11 institutional controls (`gap risk`, `correlation`, `liquidity`, `event risk`, `regime`). |
| **Position Sizing & Max Loss** | 1. `RiskManagementEngine.calculate_position_size()` (server, Indian costs + turnover cap)<br>2. `SignalDetailPanel.tsx:L94-L98` (client integer division, ignores costs & caps) | UI shows cost-free client quantity until manual Audit button click. |
| **Explanation / Rationale Text** | 1. `SignalGenerationEngine.generate()` (`generator.py:L94`, overwritten)<br>2. `AIExplanationEngine.build_why_selected()` (`explainer.py:L13`)<br>3. `DynamicStrategySelector.score_and_select()` (`selector.py:L105`) | Independent reason builders emit contradictory/non-directional bullets (`0/3 bullish` under `BUY`). |
| **OHLCV Bar Window Depth** | 1. `_run_screener_sync` (`period="1y"`, 1 TF)<br>2. `_analyze_stock_sync` (`730d`, 7 TFs) | Causes same stock on same timestamp to select different strategies (`ATR_DONCHIAN` vs `EMA_9_20_VWAP_RSI`). |
| **SMC Structural Signals** | 1. `SmartMoneyConceptsEngine.analyze()` (non-causal 80-bar window)<br>2. `FeatureEngineer._compute_causal_smc_features()` (causal rolling ML features) | ML features vs signal SMC context come from different detectors (intentional for zero-leakage ML, should be clearly documented). |

---

## 3. Proposed Phase 1–4 Refactoring Plan

All numeric thresholds will be centralized in a typed Pydantic config model (`SignalPolicySettings` in `app/core/config.py`) rather than hard-coded.

### Phase 1 — Eliminate Logical Contradictions & Enforce Unitary Decision Objects
1. **Single Selected Strategy Object (`UnifiedTradePlan`)**: Derive trade levels (`entry`, `stop`, `T1`, `T2`, `T3`, `R:R`, `invalidation`) from the **single selected strategy** passed through `RiskManagementEngine` validation so AI Summary, Trade Setup, Historical Signals, and Strategy Suite reference identical `strategy_id` and levels (with a runtime consistency assertion + test). Standardize Screener & Stock Detail lookbacks.
2. **ML Calibration & Direction Veto**: Require calibrated `bullish_probability >= min_ml_bull_prob` (config default `0.55`, or `>= 0.50` warning-free floor; `bearish_probability >= min_ml_bear_prob` for `SELL`). Below threshold → hard veto downgrading `BUY`/`SELL` to `WATCH` (`WAIT`). Show `"ML VALIDATED (BULLISH)"` / `"ML VALIDATED (BEARISH)"` / `"ML BEARISH CONFLICT"` accurately; never mark bearish ML as a bullish reason.
3. **Single MTF Evaluation & Threshold Table**: Compute `mtf_result` once per horizon + full 7-TF diagnostics from one config-driven threshold table in `MultiTimeframeEngine`, removing the duplicated copy in `signal_service.py` and flagging lower-TF bearish warnings when `1m`/`5m` oppose daily.
4. **Single Unified Risk Gate**: Consolidate `build_risk_plan` + `evaluate_institutional_risk_checks` + regime adjustments (`UNUSUAL_MARKET_CONDITIONS` cuts position size multiplier `0.5x` and raises min score / tightens approval) into one `evaluate_risk_gate(...) -> {approved, reasons[], warnings[], position_size_multiplier, plan}` used everywhere, eliminating `"RISK APPROVED"` + `"Avoid / high risk"` co-existence.
5. **Statistical Edge Confirmation Gate (`N >= 30`, `PF >= 1.3`, Wilson CI)**: Replace `BaseStrategy.evaluate_historical_performance` with causal next-open + India-cost evaluation (`N >= 30` min trades, `PF >= 1.3`, positive expectancy, 95% Wilson lower bound win rate above breakeven win rate `1 / (1 + avg_win/avg_loss)`). Failing setups move to `Unconfirmed Watch` and cannot trigger `BUY`/`SELL`.
6. **Single Metrics Source & Sample Disclosure**: Unify strategy/validation metrics on one cost-aware OOS evaluator; include `[N trades, Wilson 95% CI]` and suppress/hide edge claims where `trades < 30`.
7. **ATR Stop Floor (`>= 1.2 * ATR(14)`)**: Enforce configurable `MIN_STOP_ATR_MULT = 1.2` across both `BaseStrategy` and `RiskManagementEngine`; recompute position size from that floor and reject if structural stop risk exceeds max risk limits.
8. **Decision-Derived Explainer**: Refactor `AIExplanationEngine.build_why_selected()` to read strictly from the finalized `SignalDecision` & `RiskGateResult` + `EntryQualityResult`, with an automated contradiction-linter test verifying no reason conflicts with `action`, `ml_direction`, or `approved`.

### Phase 2 — Configurable Entry-Quality Gates
Add a clean `EntryQualityEvaluator` producing logged pass/fail reasons for each config-driven gate (any fail downgrades `BUY` → `WATCH` / `WAIT`):
1. **SMC Premium/Discount Gate**: Block long `BUY` in ICT/SMC `PREMIUM` zone unless confirmed daily breakout (`close > range_high` & `RelVol >= 1.5`).
2. **Multi-TF Overextension Gate**: Downgrade when `(close - ema20) / atr > 2.0` OR when `RSI(14) > 68` across `1h`, `30m`, and `1d`.
3. **Supply / Resistance Proximity Gate**: Measure R:R strictly to nearest HTF resistance / unmitigated supply zone; require `R:R >= 2.0` and cap `T1` at that resistance.
4. **Higher-Timeframe Structure Gate**: Require daily `EMA20 > EMA50` with upward-sloping `EMA50`, OR confirmed daily `BOS` above last swing high (bounces in larger downtrends stay `WATCH`).
5. **Market-Beta-Adjusted Relative Strength**: When market breadth `> 75%` advancing, compute rolling OLS beta vs NIFTY50 and require positive beta-adjusted alpha (`stock_ret - beta * nifty_ret > threshold`).
6. **Explicit Entry Type**: Classify every valid long into `BREAKOUT` (trigger above level) or `PULLBACK` (limit at FVG / EMA9 / VWAP confluence) — never emit an immediate market buy inside an active supply zone.

### Phase 3 — Out-of-Sample Accuracy & Empirical Report
1. **Strict Zero-Lookahead Execution**: Enforce `execute_next_open=True` across every backtester, strategy evaluator, and validator; flag stale/delayed signals explicitly.
2. **Purged & Embargoed Walk-Forward**: Enforce `embargo_bars >= max_holding_bars` across all ML and strategy CV evaluations (no random K-fold).
3. **Liquidity-Scaled India Costs**: Wire `ExecutionCostCalculator` (`DELIVERY`/`INTRADAY` statutory fees + square-root turnover-scaled slippage) into all per-strategy OOS tests.
4. **Probability Calibration & Reliability Curve**: Evaluate Platt vs Isotonic calibration cleanly out-of-sample, store Brier score + reliability curve bins, and drive decisions with calibrated probability.
5. **Regime-Specific Reporting & Unified Regime Classifier**: Standardize `UNUSUAL_MARKET_CONDITIONS` cleanly across live detector & historical backtester; train/report metrics grouped by regime.
6. **Aligned Triple-Barrier Labels**: Match ML `prepare_supervised_dataset` target/stop barriers (`1.5x ATR` profit / `1.2x ATR` stop / `holding_bars` time barrier) directly to the proposed trade geometry.
7. **SHAP Stability Pruning + Corporate-Action / Earnings Guard**: Audit cross-fold SHAP stability cleanly; add configurable earnings/results calendar exclusion window (`±3` trading days) & split/bonus check.
8. **Hard-Veto Ensemble Rule**: Combine calibrated ML + structural score, enforcing hard downgrades whenever any single gate (`ML veto`, `Risk Gate`, `Structure`, `Entry Quality`) fails, surfacing `blocking_reasons[]`.
9. **Before vs After Walk-Forward Report**: Produce honest comparative OOS report (Precision, Expectancy, Profit Factor, Max DD, Sharpe, Signal Count) across held-out Indian equities for Old vs New pipeline; report honestly if any filter hurts/doesn't improve OOS expectancy.

### Phase 4 — Regression Tests, Decision Ledger & Daily Auto-Disable
1. **DOMS Regression Suite**: Reproduce DOMS (`ML 27% bull`, `PREMIUM` zone, strategy mismatch, `0.5%` stop on `3.2%` ATR, `PF < 1`) and assert final decision is `WATCH`/`WAIT` (`approved=False`), never `BUY`, with zero panel contradictions.
2. **Full Signal Decision Ledger**: Persist `strategy_id`, gate pass/fail map, risk gate audit, data timestamp, and realized outcome for live tracking.
3. **Daily Rolling 30-Trade Auto-Disable Job**: Update scheduled monitoring (`automation_service` / `mlops_service`) to compute rolling 30-trade live PF & expectancy per strategy and auto-disable any strategy with rolling `PF < 1.0`.

---

**Ready for your review.** Once you approve this `AUDIT.md` and plan, I will execute **Phase 1** first and stop for your review before starting Phase 2.
