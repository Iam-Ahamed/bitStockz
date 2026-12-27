# Phase 3A — Pre-Registered Swing Strategy Experiment Protocol

**Date Frozen:** `2026-12-26` (before any validation or final test-period evaluation)  
**Branch:** `research/strategy-validation`  
**Universe:** `408`+ active Nifty 500 NSE equities from `backend/data/historical_5y_ohlcv.sqlite` with `quality_status == 'PASS'` and `observations >= 1150` (excluding `TRENT` due to the Phase-1-identified vendor split discrepancy).  
**Execution Mode:** Long-only NSE cash equity `DELIVERY` (short selling is excluded as NSE cash delivery cannot short).

---

## 1. Chronological Splits & Embargo

- **Full Window:** `2021-12-17` to `2026-12-24` (~1,240 trading days per instrument)
- **Training Split (earliest 60%):** `2021-12-17` → `2024-12-20` (~744 trading days) — parameter screening only.
- **Validation Split (next 20%):** `2024-12-23` → `2025-12-24` (~248 trading days; 20-trading-day embargo/gap at boundary for open trades).
- **Final Untouched Test Split (latest 20%):** `2025-12-26` → `2026-12-24` (~248 trading days; 20-trading-day embargo/gap at boundary). **Frozen until rules & parameters are locked.**

---

## 2. Portfolio, Sizing, Execution & Cost Assumptions

- **Initial Capital:** `₹1,000,000`
- **Position Sizing:** `min(1.0% risk / risk_per_share, 10.0% capital / entry_price)` per position, capped at `max_concurrent_positions = 10` (max 100% portfolio deployed).
- **Liquidity Cap:** `max_volume_participation = 5.0%` of prior-bar daily volume; `volume == 0` halts skip entry/defer exit.
- **Execution:** Signal evaluated on bar `t` close enters at bar `t+1` open (`execute_next_open=True`, `use_executable_prices=True` with corporate-action split handling).
- **Transaction Costs (`DELIVERY`):** `₹0` brokerage, `0.10%` STT (buy & sell), `0.015%` stamp duty (buy), `0.00297%` NSE txn, `0.0001%` SEBI, `18%` GST (on exchange + SEBI), `₹15.93` DP sell fee, `2 bps` half-spread, `3 bps` base slippage, `12 * sqrt(participation)` bps market impact.
- **Benchmark:** `NIFTY500` (`^CRSLDX`) buy-and-hold over the exact same split dates.

---

## 3. Pre-Registered Strategies & Permitted Variants (12 Total)

### Strategy 1: Relative Strength vs Nifty 500
- **Core Rule:** Outperforming `NIFTY500` (`rs_vs_nifty_roc_20 > rs_20_min` and `rs_vs_nifty_roc_10 > 0`), trend confirmation (`close > ema_50` and `ema_20 > ema_50`), momentum (`rsi_14` in `[50, 72]`), and optional volume confirmation (`relative_volume >= rel_vol_min`).
- **Exit:** ATR stop (`atr_stop_mult * ATR(14)`), target (`target_pct`), or `max_holding_bars`.
- **Pre-Registered Variants (4):**
  - `RS_CORE_V1`: `rs_20_min=2.0, rel_vol_min=1.0, atr_stop_mult=2.0, target_pct=0.08, max_hold=20`
  - `RS_MOM_V2`: `rs_20_min=4.0, rel_vol_min=1.2, atr_stop_mult=2.0, target_pct=0.10, max_hold=25`
  - `RS_VOL_V3`: `rs_20_min=3.0, rel_vol_min=1.5, atr_stop_mult=2.2, target_pct=0.09, max_hold=20`
  - `RS_TREND_V4`: `rs_20_min=2.0, rel_vol_min=1.2, atr_stop_mult=2.5, target_pct=0.12, max_hold=30` (requires `close > sma_200`)

### Strategy 2: 50 DMA Pullback
- **Core Rule:** Established uptrend (`close > sma_200` and `sma_50 > sma_200` and `sma_50_slope_pct > 0`), pullback towards 50 DMA (`low.rolling(3).min() <= sma_50 * (1 + band_pct)` and `close.shift(1) <= sma_50 * (1 + band_pct * 1.5)`), bullish rejection/confirmation candle (`close > open` and `close > sma_50` and `close > high.shift(1)` or `close > close.shift(1)`), and volume confirmation (`relative_volume >= rel_vol_min`).
- **Exit:** ATR stop (`atr_stop_mult * ATR(14)`), target (`target_pct`), or `max_holding_bars`.
- **Pre-Registered Variants (4):**
  - `DMA50_PB_V1`: `band_pct=0.015, rel_vol_min=1.0, atr_stop_mult=1.8, target_pct=0.07, max_hold=20`
  - `DMA50_PB_V2`: `band_pct=0.020, rel_vol_min=1.2, atr_stop_mult=2.0, target_pct=0.08, max_hold=20`
  - `DMA50_PB_V3`: `band_pct=0.010, rel_vol_min=1.3, atr_stop_mult=2.0, target_pct=0.09, max_hold=25`
  - `DMA50_PB_V4`: `band_pct=0.020, rel_vol_min=1.0, atr_stop_mult=2.2, target_pct=0.10, max_hold=25`

### Strategy 3: Donchian Breakout (20-day & 55-day Variants)
- **Core Rule:** Strictly prior-bar channel (`donchian_upper_{N}.shift(1)` — current candle **never** included), `close > prev_donchian_upper`, long-term trend filter (`close > sma_200`), volume confirmation (`relative_volume >= rel_vol_min`).
- **Exit:** ATR stop (`atr_stop_mult * ATR(14)`), target (`target_pct`), or `max_holding_bars`.
- **Pre-Registered Variants (4 — 2x 20-day, 2x 55-day):**
  - `DONCHIAN_20_V1`: `lookback=20, rel_vol_min=1.2, atr_stop_mult=2.0, target_pct=0.08, max_hold=20`
  - `DONCHIAN_20_VOL_V2`: `lookback=20, rel_vol_min=1.5, atr_stop_mult=2.2, target_pct=0.10, max_hold=25`
  - `DONCHIAN_55_V1`: `lookback=55, rel_vol_min=1.2, atr_stop_mult=2.2, target_pct=0.10, max_hold=30`
  - `DONCHIAN_55_VOL_V2`: `lookback=55, rel_vol_min=1.5, atr_stop_mult=2.5, target_pct=0.12, max_hold=30`

---

## 4. Phase 3B Acceptance Criteria (Locked Before Testing)

A strategy variant is eligible as a research candidate **only if** it satisfies ALL of:
1. Net expectancy `> 0.0%` after costs (Train, Validation, AND Final Test).
2. Profit factor `> 1.30` (overall & out-of-sample).
3. Completed portfolio trades `>= 100`.
4. Portfolio max drawdown `<= 20.0%`.
5. Positive bootstrap 95% CI lower bound on expectancy (or clearly reported if CI spans zero).
6. Not dominated by top 2 outlier trades or 1–2 instruments.
7. Parameter robustness demonstrated across neighboring variants of the same family.
