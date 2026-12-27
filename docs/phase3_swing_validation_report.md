# Phase 3 — Swing Strategy Validation Report (3 Strategies, 12 Variants)

- **Generated:** `2026-12-27T14:04:15.766901+05:30`
- **Universe:** `403` `PASS` Nifty 500 equities (`>= 1,150` bars; active-survivor universe, long-only NSE delivery)
- **Splits:** Train `2021-12-17 → 2024-12-20` | Validation `2025-01-20 → 2025-12-24` | Untouched Test `2026-01-26 → 2026-12-24`
- **Benchmark (`NIFTY500`):** Train `+52.11%` (DD `17.94%`) | Validation `+9.36%` (DD `8.84%`) | Test `+3.70%` (DD `13.69%`) | OOS Combined `+8.51%`

## 1. All 12 Pre-Registered Variants (OOS Combined = Validation + Untouched Test)

| Variant | Family | Train Exp% | Val Exp% | Test Exp% | OOS Trades | OOS Win% | OOS PF | OOS Exp% (95% CI) | OOS Net% | OOS DD% | Sharpe | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RS_CORE_V1 | Relative_Strength | -0.12% | +0.16% | +0.14% | 545 | 48.4% | 0.96 | +0.01% [-0.55, +0.60] | -5.15% | 14.47% | 0.03 | FAIL |
| RS_MOM_V2 | Relative_Strength | +0.19% | +0.37% | -0.38% | 469 | 42.4% | 0.94 | -0.11% [-0.85, +0.61] | -8.15% | 20.44% | -0.26 | FAIL |
| RS_VOL_V3 | Relative_Strength | +0.36% | +0.54% | -0.38% | 465 | 49.0% | 0.99 | -0.06% [-0.71, +0.67] | -1.32% | 18.71% | -0.12 | FAIL |
| RS_TREND_V4 | Relative_Strength | +0.27% | -0.15% | +0.57% | 318 | 45.3% | 0.98 | -0.13% [-1.18, +0.95] | -2.05% | 9.10% | -0.22 | FAIL |
| DMA50_PB_V1 | 50DMA_Pullback | +0.34% | -0.53% | -0.82% | 544 | 40.6% | 0.72 | -0.86% [-1.40, -0.35] | -43.43% | 48.40% | -2.22 | FAIL |
| DMA50_PB_V2 | 50DMA_Pullback | +0.73% | -0.57% | -0.04% | 440 | 42.7% | 0.82 | -0.48% [-1.05, +0.14] | -20.22% | 21.98% | -1.15 | FAIL |
| DMA50_PB_V3 | 50DMA_Pullback | +1.08% | -1.56% | -0.24% | 362 | 38.7% | 0.73 | -0.90% [-1.63, -0.13] | -28.76% | 33.68% | -1.98 | FAIL |
| DMA50_PB_V4 | 50DMA_Pullback | +0.95% | -0.68% | -0.70% | 360 | 40.0% | 0.75 | -0.87% [-1.67, -0.03] | -25.51% | 30.83% | -1.79 | FAIL |
| DONCHIAN_20_V1 | Donchian_Breakout | -0.58% | +0.10% | -0.80% | 520 | 44.4% | 0.85 | -0.52% [-1.10, +0.05] | -20.20% | 26.28% | -1.21 | FAIL |
| DONCHIAN_20_VOL_V2 | Donchian_Breakout | -0.69% | +0.30% | -0.70% | 418 | 42.6% | 0.88 | -0.42% [-1.20, +0.38] | -13.52% | 21.66% | -0.84 | FAIL |
| DONCHIAN_55_V1 | Donchian_Breakout | -0.59% | +0.36% | -0.77% | 368 | 42.9% | 0.91 | -0.32% [-1.09, +0.48] | -9.51% | 16.76% | -0.63 | FAIL |
| DONCHIAN_55_VOL_V2 | Donchian_Breakout | +0.32% | +0.71% | -1.16% | 309 | 44.0% | 0.93 | -0.27% [-1.31, +0.82] | -5.56% | 13.29% | -0.46 | FAIL |

## 2. Phase 3B Acceptance Verdict

- **No strategy variant passed all Phase 3B acceptance criteria.**

## 3. Failure Reasons & Cost Sensitivity

- **RS_CORE_V1** (`FAIL`): OOS PF 0.96 <= 1.30; Train expectancy -0.1246% <= 0; 95% CI lower bound -0.5522% <= 0 — *Cost sensitivity:* 0.5x: +0.18% (PF 1.02) | 1.0x: +0.01% (PF 0.96) | 1.5x: -0.15% (PF 0.91) | 2.0x: -0.32% (PF 0.86)
- **RS_MOM_V2** (`FAIL`): OOS PF 0.94 <= 1.30; OOS expectancy -0.1089% <= 0; Final Test expectancy -0.3831% <= 0; OOS max DD 20.44% > 20%; 95% CI lower bound -0.8453% <= 0 — *Cost sensitivity:* 0.5x: +0.04% (PF 0.98) | 1.0x: -0.13% (PF 0.94) | 1.5x: -0.30% (PF 0.90) | 2.0x: -0.46% (PF 0.85)
- **RS_VOL_V3** (`FAIL`): OOS PF 0.99 <= 1.30; OOS expectancy -0.0603% <= 0; Final Test expectancy -0.3760% <= 0; 95% CI lower bound -0.7080% <= 0 — *Cost sensitivity:* 0.5x: +0.11% (PF 1.04) | 1.0x: -0.06% (PF 0.99) | 1.5x: -0.23% (PF 0.94) | 2.0x: -0.40% (PF 0.90)
- **RS_TREND_V4** (`FAIL`): OOS PF 0.98 <= 1.30; OOS expectancy -0.1333% <= 0; Validation expectancy -0.1514% <= 0; 95% CI lower bound -1.1808% <= 0 — *Cost sensitivity:* 0.5x: +0.04% (PF 1.02) | 1.0x: -0.13% (PF 0.98) | 1.5x: -0.30% (PF 0.94) | 2.0x: -0.47% (PF 0.90)
- **DMA50_PB_V1** (`FAIL`): OOS PF 0.72 <= 1.30; OOS expectancy -0.8588% <= 0; Validation expectancy -0.5310% <= 0; Final Test expectancy -0.8249% <= 0; OOS max DD 48.40% > 20%; 95% CI lower bound -1.4046% <= 0 — *Cost sensitivity:* 0.5x: -0.69% (PF 0.76) | 1.0x: -0.86% (PF 0.72) | 1.5x: -1.03% (PF 0.68) | 2.0x: -1.19% (PF 0.64)
- **DMA50_PB_V2** (`FAIL`): OOS PF 0.82 <= 1.30; OOS expectancy -0.4789% <= 0; Validation expectancy -0.5655% <= 0; Final Test expectancy -0.0350% <= 0; OOS max DD 21.98% > 20%; 95% CI lower bound -1.0514% <= 0 — *Cost sensitivity:* 0.5x: -0.31% (PF 0.87) | 1.0x: -0.48% (PF 0.82) | 1.5x: -0.65% (PF 0.78) | 2.0x: -0.81% (PF 0.74)
- **DMA50_PB_V3** (`FAIL`): OOS PF 0.73 <= 1.30; OOS expectancy -0.9021% <= 0; Validation expectancy -1.5590% <= 0; Final Test expectancy -0.2448% <= 0; OOS max DD 33.68% > 20%; 95% CI lower bound -1.6332% <= 0 — *Cost sensitivity:* 0.5x: -0.73% (PF 0.77) | 1.0x: -0.90% (PF 0.73) | 1.5x: -1.07% (PF 0.69) | 2.0x: -1.24% (PF 0.66)
- **DMA50_PB_V4** (`FAIL`): OOS PF 0.75 <= 1.30; OOS expectancy -0.8692% <= 0; Validation expectancy -0.6784% <= 0; Final Test expectancy -0.6964% <= 0; OOS max DD 30.83% > 20%; 95% CI lower bound -1.6657% <= 0 — *Cost sensitivity:* 0.5x: -0.70% (PF 0.79) | 1.0x: -0.87% (PF 0.75) | 1.5x: -1.04% (PF 0.72) | 2.0x: -1.21% (PF 0.68)
- **DONCHIAN_20_V1** (`FAIL`): OOS PF 0.85 <= 1.30; OOS expectancy -0.5187% <= 0; Train expectancy -0.5812% <= 0; Final Test expectancy -0.7987% <= 0; OOS max DD 26.28% > 20%; 95% CI lower bound -1.1041% <= 0 — *Cost sensitivity:* 0.5x: -0.35% (PF 0.90) | 1.0x: -0.52% (PF 0.85) | 1.5x: -0.69% (PF 0.81) | 2.0x: -0.85% (PF 0.76)
- **DONCHIAN_20_VOL_V2** (`FAIL`): OOS PF 0.88 <= 1.30; OOS expectancy -0.4233% <= 0; Train expectancy -0.6893% <= 0; Final Test expectancy -0.7044% <= 0; OOS max DD 21.66% > 20%; 95% CI lower bound -1.1964% <= 0 — *Cost sensitivity:* 0.5x: -0.26% (PF 0.93) | 1.0x: -0.42% (PF 0.88) | 1.5x: -0.59% (PF 0.84) | 2.0x: -0.76% (PF 0.80)
- **DONCHIAN_55_V1** (`FAIL`): OOS PF 0.91 <= 1.30; OOS expectancy -0.3222% <= 0; Train expectancy -0.5880% <= 0; Final Test expectancy -0.7747% <= 0; 95% CI lower bound -1.0911% <= 0 — *Cost sensitivity:* 0.5x: -0.15% (PF 0.95) | 1.0x: -0.32% (PF 0.91) | 1.5x: -0.49% (PF 0.87) | 2.0x: -0.66% (PF 0.83)
- **DONCHIAN_55_VOL_V2** (`FAIL`): OOS PF 0.93 <= 1.30; OOS expectancy -0.2693% <= 0; Final Test expectancy -1.1563% <= 0; 95% CI lower bound -1.3072% <= 0 — *Cost sensitivity:* 0.5x: -0.10% (PF 0.97) | 1.0x: -0.27% (PF 0.93) | 1.5x: -0.44% (PF 0.90) | 2.0x: -0.61% (PF 0.86)
