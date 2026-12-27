# Phase 1 — Historical Data Quality, Coverage & Reliability Report

- **Generated:** `2026-12-27T14:02:55.833236+05:30`
- **Universe:** `NIFTY500` (496 equities + 3 benchmarks)
- **Target Window:** `2021-12-19` to `2026-12-28` (5 years)
- **Storage:** `backend/data/historical_5y_ohlcv.sqlite`

## 1. Data Coverage Summary

| Metric | Value |
|---|---|
| Total Instruments Attempted | 499 |
| Quality `PASS` | 483 |
| Quality `WARN` | 8 |
| Quality `FAIL` | 8 |
| Instruments with >= 1,150 daily bars (~5y) | 414 |
| Corporate Actions Recorded (Splits + Dividends) | 2989 |
| Duplicate Candles Removed | 0 |
| Invalid OHLC Rows Dropped | 0 |
| Abnormal Volume Bars (>12x 20-bar median) | 4225 |

### Benchmark Coverage

| Symbol | First Date | Last Date | Observations | Missing Sessions | Status |
|---|---|---|---|---|---|
| INDIAVIX | 2021-12-20 | 2026-12-24 | 1233 | 6 | WARN |
| NIFTY50 | 2021-12-20 | 2026-12-24 | 1239 | 0 | PASS |
| NIFTY500 | 2021-12-20 | 2026-12-24 | 1233 | 6 | PASS |

## 2. Corporate-Action Validation & Executable vs Adjusted Price Separation

- **Analysis Prices (`open, high, low, close`)**: Split- and dividend-adjusted (`yfinance` `auto_adjust=True`) so indicator and return calculations are free of artificial ex-date drops.
- **Executable Prices (`exec_open, exec_high, exec_low, exec_close`)**: Split-unadjusted prices reconstructed from `Stock Splits` so historical share-count sizing, stamp duty, and DP charges reflect actual historical rupee prices.

### Cross-Check vs Official NSE UDiFF Bhavcopy (`nse_bhavcopy.sqlite`)

- **Overlap Window:** `2025-06-25 to 2026-12-24`
- **Symbol-Date Pairs Checked:** `179310`
- **Median Abs Diff (`exec_close` vs Bhavcopy `close`):** `0.0%`
- **95th Percentile Abs Diff:** `0.0%`
- **Pairs Within 1.0%:** `99.71%`
- **Pairs > 2.5% Diff:** `505` (typically recent demergers, symbol changes, or unrecorded corporate actions)

## 3. Missing Data, Warnings & Failures

- **WARN instruments (8 total, showing up to 25):**

| Symbol | Obs | Missing | Zero-Vol | Jumps (>=38%) | Notes |
|---|---|---|---|---|---|
| CGCL | 1240 | 0 | 2 | 1 | Detected 39 abnormal volume spike bar(s) (>12x 20-bar median).; 2 zero-volume bar(s) (possible suspension/illiquidity);  |
| FORCEMOT | 1199 | 40 | 35 | 0 | Detected 11 abnormal volume spike bar(s) (>12x 20-bar median).; 35 zero-volume bar(s) (possible suspension/illiquidity) |
| GPIL | 1240 | 0 | 2 | 1 | Detected 4 abnormal volume spike bar(s) (>12x 20-bar median).; 2 zero-volume bar(s) (possible suspension/illiquidity); 1 |
| HEGAM | 1240 | 0 | 2 | 1 | Detected 31 abnormal volume spike bar(s) (>12x 20-bar median).; 2 zero-volume bar(s) (possible suspension/illiquidity);  |
| INDIAVIX | 1233 | 6 | 1233 | 2 | 2 >= 38% jump(s): ['2024-08-05', '2025-04-07'] |
| MOTILALOFS | 1240 | 0 | 2 | 1 | Detected 6 abnormal volume spike bar(s) (>12x 20-bar median).; 2 zero-volume bar(s) (possible suspension/illiquidity); 1 |
| TMPV | 1240 | 0 | 2 | 1 | 2 zero-volume bar(s) (possible suspension/illiquidity); 1 >= 38% jump(s): ['2025-10-14'] |
| VEDL | 1240 | 0 | 2 | 1 | Detected 3 abnormal volume spike bar(s) (>12x 20-bar median).; 2 zero-volume bar(s) (possible suspension/illiquidity); 1 |

- **FAIL instruments (8 total, showing up to 25):**

| Symbol | Obs | Notes |
|---|---|---|
| BHARATCOAL | 230 | Insufficient validated bars: 230 < 250 required. |
| CLEANMAX | 201 | Insufficient validated bars: 201 < 250 required. |
| CMPDI | 183 | Insufficient validated bars: 183 < 250 required. |
| FRACTAL | 211 | Insufficient validated bars: 211 < 250 required. |
| VAML | 133 | Insufficient validated bars: 133 < 250 required. |
| VEDPOWER | 133 | Insufficient validated bars: 133 < 250 required. |
| VISL | 133 | Insufficient validated bars: 133 < 250 required. |
| VOGL | 133 | Insufficient validated bars: 133 < 250 required. |

## 4. Historical Universe Coverage & Explicit Provider Limitations

1. **Survivorship Bias (Critical Limitation):** The universe is constructed from the current active `NSE` Nifty 500 snapshot (`nse_top1300.json`). Free data providers (`yfinance`, NSE UDiFF Bhavcopy post-2024) do **not** supply delisted Indian equity histories or point-in-time historical Nifty 500 constituent membership lists for the full 5-year window. No synthetic or fabricated records were created. Any positive backtest result in Phase 3 must be interpreted with an explicit survivorship-bias haircut.
2. **Symbol Changes / Mergers / Demergers:** Tickers that underwent symbol renames or recent IPOs have truncated histories (`< 1,150` bars) and are flagged explicitly in `data_quality_report`.
3. **Rights Issues & Special Adjustments:** `yfinance` adjusts for splits and cash dividends; complex rights issues or demergers may still appear as price discontinuities and are flagged under `unadjusted_jump_flags`.
4. **NSE Bhavcopy Depth:** Local `nse_bhavcopy.sqlite` covers only `2025-06-25` to `2026-12-24` (373 trading days, unadjusted). Multi-year 5y+ history relies on Yahoo Finance daily feeds.

## 5. Reproducibility

```bash
backend/.venv/bin/python backend/scripts/prepare_historical_data.py --universe NIFTY500 --years 5
```
