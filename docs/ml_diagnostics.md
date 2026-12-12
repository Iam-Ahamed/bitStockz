# ML Diagnostics (Phase 2, Task 4)

**Question:** the ML layer reports AUC 0.591 and 72 % accuracy. Is it predicting a useful trading
outcome?

**Answer:** no. It is not distinguishable from a model trained on shuffled labels, its
probabilities occupy a single narrow band, and at any usable threshold it produces no trades. Its
72 % accuracy is exactly the base rate of the label.

Sources: `docs/edge_discovery_metrics.json` `ml.pooled` (all 12 symbols, 4,608 out-of-fold rows)
and `docs/phase2_metrics.json` `task4_ml` (3-symbol ablation and control, 1,152 out-of-fold
rows). The probe subset is smaller on purpose — it exists to test *hypotheses*, not to re-rank.

> **Update after C2 (out-of-fold coverage fix).** The pooled numbers below were measured with a
> 2-fold walk-forward that left the first third of each symbol unscored. With 6 folds, coverage
> rises to 80.68 % (5,712 out-of-fold rows) and the same metrics read: AUC **0.5546**, PR-AUC
> 0.3382, Brier skill **+1.21 %**, precision 0.250, recall 0.003, base rate 0.2824. The model is
> weaker, not stronger — see `docs/c2_out_of_fold_coverage.md`. Every qualitative conclusion in
> this document still holds; only the scores moved.

---

## 1. The headline control

Same symbols (`RELIANCE`, `TCS`, `HDFCBANK`), same features, same folds, same estimator. Only
the label changes.

| Model | ROC-AUC | PR-AUC | Brier skill | n |
|---|---|---|---|---|
| Real label | 0.5415 | 0.3003 | +0.70 % | 1,152 |
| Shuffled label — RELIANCE | 0.5345 | 0.3035 | — | 384 |
| Shuffled label — TCS | 0.5154 | 0.2699 | — | 384 |
| Shuffled label — HDFCBANK | 0.5764 | 0.3743 | — | 384 |

The shuffled models score **higher** than the real model on TCS-adjusted AUC in one case and
within 0.01–0.04 everywhere else. A model fitted to noise, evaluated out of fold, produces the
same apparent skill.

This means two things at once:

1. The published skill is not evidence of forecasting ability.
2. The evaluation itself is optimistic. Overlapping 5-bar labels plus many short folds let
   random patterns score above 0.5. Any real edge must clear that bar, not 0.5.

## 2. Label construction

| Item | Value |
|---|---|
| Horizon | 5 forward bars (`short_term`) |
| Label overlap | 5 bars — consecutive labels share 4 of 5 future bars |
| Positive rate | 0.2559 / 0.2542 / 0.2898 per symbol |
| Mean forward return when positive | +2.97 % / +2.94 % / +2.70 % |
| Mean forward return when negative | −1.06 % / −1.57 % / −0.89 % |

The label is coherent: when it fires, the forward move is roughly 3 %. But it fires on only
26 % of rows, and consecutive labels are almost the same observation. Effective sample size is a
fifth of the row count, which is why out-of-fold scores are noisy enough for shuffled labels to
look skilful.

## 3. Calibration

| Bin | Rows | Predicted | Actual |
|---|---|---|---|
| 0.2–0.4 | 1,142 | 0.2609 | 0.2618 |

Pooled probabilities never leave 0.20–0.40. The single bin is well calibrated (0.2609 vs
0.2618), which is exactly the problem: the model predicts the base rate for every row. A
calibrated constant is not a signal.

The candidate-book outcome agrees. Segmenting the 2,676-trade book by out-of-fold ML tercile gives
LOW −0.258 %, MID −0.463 %, HIGH −0.321 % — non-monotone, so the score does not rank winners. The
worst bucket is candidates with **no** out-of-fold probability (UNKNOWN, −0.776 %); that is the
fold-1 coverage defect, not model skill. See `docs/strategy_diagnostics.md` §2.

Consequences:

- At a 0.5 threshold, precision is 0 and recall is 0 — no row is ever classified positive.
- The 72 % "accuracy" is the share of negatives, i.e. always saying "no".
- The production hurdle is the label base rate (0.26–0.28), not 0.5, so the gate does pass and
  veto signals — but it does so on a number that barely moves.

## 4. Feature groups: ablation

Same rows, same folds; one group removed per run.

| Variant | ROC-AUC | PR-AUC | Brier skill |
|---|---|---|---|
| Full 32 features | 0.5415 | 0.3003 | +0.70 % |
| Drop the 5 causal SMC features | **0.5612** | **0.3158** | +1.09 % |
| Drop the 3 fabricated context features | 0.5501 | 0.3061 | +0.72 % |
| Drop `regime_code` | 0.5433 | 0.2998 | +0.69 % |
| Drop the 8 momentum features | 0.5349 | 0.2843 | +0.36 % |

- The **causal SMC features actively hurt**: removing them is the single largest improvement
  in this phase (+0.020 AUC, +0.016 PR-AUC). BOS/CHoCH/sweep/OB/FVG columns are computed from
  already-lagged price and add noise to five of 32 inputs.
- The **fabricated features also hurt slightly**. `india_vix_level` is the constant 15.0 for
  every row, `market_breadth_pct` is the constant 50.0, and `sector_momentum_pct` is an exact
  copy of `ret_10 × 100`. Three features carry zero or duplicate information
  (`backend/tests/test_phase2_validation.py::test_unavailable_context_features_are_constant_placeholders`).
- Momentum and regime carry the only real (small) signal.

Top imported features are stable across symbols: `ema_50_200_spread`, `ema_20_50_spread`,
`atr_pct`, `adx_14`, `causal_ob_proximity`. Note that one of the five most-used features is a
causal SMC column that the ablation says to remove — the model uses it, and it does not help.

## 5. Regime dependence

| Regime bucket | Rows | ROC-AUC | Base rate |
|---|---|---|---|
| Bullish regime codes | 375 | 0.5636 | 0.259 |
| Bearish regime codes | 748 | 0.5348 | 0.257 |

Skill is not concentrated in a regime. It is a few points above chance in both, which matches
the shuffled control.

## 6. Drift

Population stability index on the top features, first half vs second half of the window:

| Feature | PSI | Reading |
|---|---|---|
| `atr_pct` | 0.586 | large shift |
| `adx_14` | 0.232 | moderate shift |

PSI above 0.25 is conventionally "significant change". Volatility regime shifted materially
across the sample, which is one reason fold results differ so much. A model fitted on 2024
volatility is being asked about 2026 volatility.

## 7. Leakage audit

| Check | Result |
|---|---|
| Features use only bars ≤ signal bar | yes (rolling/shift only) |
| Label uses only bars > signal bar | yes (triple barrier over 5 future bars) |
| Out-of-fold probabilities only | yes, mask applied; no in-fold prediction is used |
| Voting duplicates collapse | fixed this phase |
| Shuffled-label control | fails to separate from real labels — see §1 |
| Feature/label timestamp overlap | none found |

No direct leakage was found. The problem is not leakage; it is that the target, the features and
the horizon do not contain a tradable edge, and the evaluation is noisy enough to hide that.

## 8. Is it predicting direction or profitability?

It is predicting "did price move ~3 % before hitting a 1.2×ATR stop within 5 bars", which is
close to a directional question with a stop. After 32.9 bps of cost and a 2.5 % target, the
answer is not the same as profitability: the label is positive on 26 % of rows while the trade
book wins 52 % and still loses money. The label is **not aligned with the thing we need to
predict** — net expectancy of the actual plan.

## 9. Conclusions

1. The ML layer is not distinguishable from a shuffled-label model. AUC 0.54–0.59 is inside the
   noise band produced by overlapping labels and short folds.
2. Calibration collapses to the base rate: one probability bin, no ranking.
3. Five causal SMC features and three fabricated features hurt. Removing them is a measured
   improvement, not an opinion.
4. The label measures a 5-bar directional event, not the plan's net expectancy. That is the
   deeper mismatch.
5. Drift in `atr_pct` is large enough to make cross-period ML conclusions weak.

No model, threshold or feature was changed in production. The measured fixes are roadmap items
(see `docs/phase_2_roadmap.md`), because each one changes what the platform trades.
