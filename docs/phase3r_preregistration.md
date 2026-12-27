# Phase 3R — Pre-Registered Regime-Filtered & Trailing-Exit Swing Protocol

**Date Frozen:** `2026-12-26` (before any validation or test evaluation)  
**Branch:** `research/strategy-validation`  
**Universe:** `403` `PASS` Nifty 500 equities (`>= 1,150` bars, excluding `TRENT`).  
**Execution:** Long-only NSE cash `DELIVERY`, next-bar open (`execute_next_open=True`), split-unadjusted executable prices (`use_executable_prices=True`), `5%` max volume participation, Indian statutory + friction costs.

---

## 1. Splits & Acceptance Criteria (Unchanged from Phase 3)

- **Train (60%):** `2021-12-17 → 2024-12-20`
- **Validation (20%, 20d embargo):** `2025-01-20 → 2025-12-24`
- **Untouched Test (20%, 20d embargo):** `2026-01-26 → 2026-12-24`
- **Acceptance Gates (all required):** Net expectancy `> 0%` in Train, Validation, Final Test, and OOS Combined; OOS PF `> 1.30`; OOS trades `>= 100`; OOS max DD `<= 20.0%`; 95% bootstrap CI lower bound `> 0%`.

---

## 2. Pre-Registered Phase 3R Variants (8 Total)

### Family A: Regime-Filtered Trailing Donchian Breakout (4 variants)
- **Entry:** Causal benchmark `NIFTY500 > SMA(200)` (or `SMA(50) > SMA(200)`) AND `close > donchian_upper_{N}.shift(1)` AND `close > sma_200` AND `relative_volume >= rel_vol_min`.
- **Exit:** Uncapped ATR trailing stop (`highest_high - trail_atr_mult * ATR(14)`), initial hard stop `2.5 * ATR(14)`, no fixed target cap (`max_hold = 90` bars).
- **Variants:**
  - `R_DONCHIAN_20_TRAIL_3`: `N=20, rel_vol=1.2, trail_atr=3.0, bench="SMA200"`
  - `R_DONCHIAN_55_TRAIL_3`: `N=55, rel_vol=1.2, trail_atr=3.0, bench="SMA200"`
  - `R_DONCHIAN_55_TRAIL_35`: `N=55, rel_vol=1.3, trail_atr=3.5, bench="SMA200"`
  - `R_DONCHIAN_55_TRAIL_4`: `N=55, rel_vol=1.2, trail_atr=4.0, bench="SMA50>200"`

### Family B: Regime-Filtered Cross-Sectional Top-10 Relative Strength (4 variants)
- **Entry / Rebalance:** Every `rebalance_days` (`10` or `21` trading days), if `NIFTY500 > SMA(200)` (else hold cash), rank all eligible equities (`close > sma_200` and `close > sma_50`) by `lookback`-day risk-adjusted return (`ret / vol_20`), and allocate equal 10% slots to the **Top 10** at next-bar open.
- **Exit:** Next rebalance if rank drops below `exit_rank`, or `close < sma_50`, or `NIFTY500 < SMA(200)` (when `exit_on_bear=True`).
- **Variants:**
  - `R_XSEC_RS_BIWEEKLY_V1`: `rebalance=10, top_n=10, exit_rank=20, lookback=63, exit_on_bear=True`
  - `R_XSEC_RS_MONTHLY_V2`: `rebalance=21, top_n=10, exit_rank=20, lookback=63, exit_on_bear=True`
  - `R_XSEC_RS_MONTHLY_V3`: `rebalance=21, top_n=10, exit_rank=15, lookback=126, exit_on_bear=True`
  - `R_XSEC_RS_MONTHLY_CONT_V4`: `rebalance=21, top_n=10, exit_rank=20, lookback=126, exit_on_bear=False`
