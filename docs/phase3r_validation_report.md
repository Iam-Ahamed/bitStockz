# Phase 3R — Regime-Filtered & Trailing-Exit Validation Report

- **Generated:** `2026-12-27T18:55:24.520903+05:30`
- **Universe:** `403` `PASS` Nifty 500 equities (`>= 1,150` bars; active-survivor universe, long-only NSE delivery)
- **Benchmark (`NIFTY500`):** Train `+52.11%` | Val `+9.36%` | Test `+3.70%` | OOS Combined `+8.51%`

| Variant | Family | Train Exp% | Val Exp% | Test Exp% | OOS Trades | OOS Win% | OOS PF | OOS Exp% (95% CI) | OOS Net% | OOS DD% | Sharpe | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R_DONCHIAN_20_TRAIL_3 | Trailing_Donchian_Regime | +0.61% | +1.45% | -2.95% | 182 | 30.2% | 0.67 | -1.11% [-2.32, +0.16] | -15.33% | 24.52% | -1.79 | FAIL |
| R_DONCHIAN_55_TRAIL_3 | Trailing_Donchian_Regime | +0.06% | +1.20% | -1.42% | 166 | 39.8% | 1.10 | +0.43% [-0.90, +2.07] | +3.62% | 10.42% | 0.55 | FAIL |
| R_DONCHIAN_55_TRAIL_35 | Trailing_Donchian_Regime | +1.17% | -0.86% | -0.25% | 134 | 35.8% | 0.86 | -0.29% [-1.88, +1.49] | -4.64% | 7.77% | -0.33 | FAIL |
| R_DONCHIAN_55_TRAIL_4 | Trailing_Donchian_Regime | -0.18% | -0.09% | -3.42% | 81 | 33.3% | 0.94 | -0.01% [-2.53, +2.78] | -1.34% | 11.04% | -0.00 | FAIL |
| R_XSEC_RS_BIWEEKLY_V1 | Cross_Sectional_RS | +2.38% | +2.80% | +0.33% | 134 | 42.5% | 1.44 | +1.50% [-0.95, +4.75] | +19.88% | 8.22% | 1.08 | FAIL |
| R_XSEC_RS_MONTHLY_V2 | Cross_Sectional_RS | +2.89% | +5.11% | -2.56% | 109 | 54.1% | 2.09 | +3.52% [+0.49, +7.27] | +41.56% | 7.03% | 2.16 | FAIL |
| R_XSEC_RS_MONTHLY_V3 | Cross_Sectional_RS | +6.93% | +6.17% | +0.85% | 105 | 50.5% | 2.61 | +5.09% [+1.47, +9.56] | +63.60% | 5.34% | 2.40 | PASS |
| R_XSEC_RS_MONTHLY_CONT_V4 | Cross_Sectional_RS | +8.22% | +5.31% | +5.73% | 96 | 38.5% | 2.59 | +7.02% [+0.81, +14.45] | +75.10% | 10.93% | 1.93 | FAIL |

## Acceptance Verdict

**Passed Phase 3R:** R_XSEC_RS_MONTHLY_V3

## Failure Reasons

- **R_DONCHIAN_20_TRAIL_3** (`FAIL`): OOS PF 0.67 <= 1.30; OOS expectancy -1.1146% <= 0; Final Test expectancy -2.9529% <= 0; OOS max DD 24.52% > 20%; 95% CI lower bound -2.3208% <= 0
- **R_DONCHIAN_55_TRAIL_3** (`FAIL`): OOS PF 1.10 <= 1.30; Final Test expectancy -1.4204% <= 0; 95% CI lower bound -0.8972% <= 0
- **R_DONCHIAN_55_TRAIL_35** (`FAIL`): OOS PF 0.86 <= 1.30; OOS expectancy -0.2915% <= 0; Validation expectancy -0.8597% <= 0; Final Test expectancy -0.2547% <= 0; 95% CI lower bound -1.8766% <= 0
- **R_DONCHIAN_55_TRAIL_4** (`FAIL`): OOS trades 81 < 100; OOS PF 0.94 <= 1.30; OOS expectancy -0.0056% <= 0; Train expectancy -0.1774% <= 0; Validation expectancy -0.0885% <= 0; Final Test expectancy -3.4234% <= 0; 95% CI lower bound -2.5320% <= 0
- **R_XSEC_RS_BIWEEKLY_V1** (`FAIL`): 95% CI lower bound -0.9491% <= 0
- **R_XSEC_RS_MONTHLY_V2** (`FAIL`): Final Test expectancy -2.5648% <= 0
- **R_XSEC_RS_MONTHLY_V3** (`PASS`): All gates passed.
- **R_XSEC_RS_MONTHLY_CONT_V4** (`FAIL`): OOS trades 96 < 100
