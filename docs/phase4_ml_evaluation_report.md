# Phase 4 — ML Integration Evaluation Report (`R_XSEC_RS_MONTHLY_V3`)

- **Generated:** `2026-12-27T14:05:30.252344+05:30`
- **Samples:** Train `610` | Validation `157` | Untouched Test `125`
- **Untouched Test ML Metrics:** ROC-AUC `0.5368` | Precision `0.000` | Recall `0.000` | Brier `0.2416` (Skill `-0.65%`) | LogLoss `0.6762` | ECE `0.0460`

## 1. Four-Way Strategy Comparison (Untouched Test: `2026-01-26 → 2026-12-24`)

| Variant | Trades | Win% | PF | Net Exp% | Net Return% | Max DD% |
|---|---|---|---|---|---|---|
| 1_deterministic_baseline | 35 | 37.1% | 0.88 | -0.85% | -3.00% | 12.66% |
| 2_rule_filter_atr_rsi | 33 | 45.5% | 0.95 | -0.22% | -0.90% | 8.90% |
| 3_ml_filtered_p50 | 0 | 0.0% | 0.00 | +0.00% | +0.00% | 0.00% |
| 4_ml_prob_ranked | 36 | 44.4% | 0.66 | -1.53% | -5.71% | 11.58% |

## 2. Four-Way Comparison (Combined OOS: `2025–2026`)

| Variant | Trades | Win% | PF | Net Exp% | Net Return% | Max DD% |
|---|---|---|---|---|---|---|
| 1_deterministic_baseline | 66 | 40.9% | 0.81 | -1.13% | -7.49% | 19.36% |
| 2_rule_filter_atr_rsi | 63 | 46.0% | 0.94 | -0.25% | -1.69% | 12.10% |
| 3_ml_filtered_p50 | 0 | 0.0% | 0.00 | +0.00% | +0.00% | 0.00% |
| 4_ml_prob_ranked | 68 | 45.6% | 0.81 | -0.74% | -5.24% | 14.56% |

## 3. Verdict & Probability Policy

- **ML Improves Deterministic Baseline:** `False`
- **Probability Reliable:** `False`
- **Displayed Probability Policy:** `NULL (return None — insufficient discrimination/calibration)`
