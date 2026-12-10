# Arbitration Diagnostics (Phase 2, Task 5)

**Question:** do the gates reject bad trades, or do they reject good ones? And why did one fold
deliver nothing?

**Answer:** every gate removes trades that are worse than the delivered book, so the chain adds
value on net (+0.364 pp). But two of the nine stages add essentially nothing (REGIME −0.019 pp,
ML_VETO −0.013 pp), and the TRIGGER gate removes trades that are *better* than the average
candidate (+0.314 pp). Fold 1 delivered nothing because 86 % of its candidates had no
out-of-fold ML probability.

Source: `docs/phase2_metrics.json` `task5_arbitration`. Each stage's rejects are simulated as
their **own** book, so a blocked trade can never displace a delivered trade.

> **Update after C2 (out-of-fold coverage fix).** Fold 1 now delivers: 46 entries, 24 trades.
> Candidates without a probability fell from 85.9 % to 29.1 % in fold 1. With 6 folds the funnel
> reads: REGIME 6,473 (−0.431 %), HTF_BIAS 2,688 (−0.531 %), TRIGGER 1,376 (−0.063 %), ML_VETO
> 822 (−0.519 %), DELIVERED 479 (+0.034 %). Chain lift rose 0.364 → 0.446 pp and the ML veto now
> removes measurably worse trades (−0.107 pp, previously −0.013 pp). The fold-1 diagnosis in §3
> is the historical record of the defect; see `docs/c2_out_of_fold_coverage.md` for the fix.

---

## 1. The funnel

| Stage (first blocker) | Candidates | Share | Simulated trades | Expectancy | CI (95 %) |
|---|---|---|---|---|---|
| REGIME | 6,473 | 54.7 % | 1,533 | −0.431 % | −0.569 … −0.290 |
| HTF_BIAS | 2,726 | 23.1 % | 815 | −0.516 % | −0.710 … −0.322 |
| TRIGGER | 1,346 | 11.4 % | 526 | −0.098 % | −0.333 … +0.117 |
| ML_VETO | 933 | 7.9 % | 427 | −0.425 % | −0.690 … −0.175 |
| RISK_GATE | 2 | 0.0 % | 1 | +2.161 % | n = 1 |
| **DELIVERED** | 361 | 3.1 % | 176 | **−0.048 %** | −0.457 … +0.331 |
| All candidates | 13,824 | 100 % | 2,676 | −0.412 % | −0.517 … −0.304 |

## 2. Incremental value per gate

Defined as the reject book's expectancy minus the whole-population expectancy (−0.412 %).
A negative number means the gate removes trades that were *no worse* than average; a positive
number means it removes worse trades.

| Stage | Reject book | Increment vs population | Reading |
|---|---|---|---|
| REGIME | −0.431 % | **−0.019 %** | No discrimination; blocks 55 % of candidates for nothing |
| HTF_BIAS | −0.516 % | −0.104 % | Real but small |
| ML_VETO | −0.425 % | −0.013 % | No discrimination |
| TRIGGER | −0.098 % | **+0.314 %** | Removes better-than-average trades |
| DELIVERED | −0.048 % | +0.364 % | The delivered book is the best bucket |
| RISK_GATE | +2.161 % | +2.573 % | n = 1; not measurable |

The chain as a whole works: delivered (−0.048 %) beats population (−0.412 %) by 0.364 pp. But
the work is done by the *combination*, not by REGIME or ML_VETO individually — both of those
remove trades whose expectancy is statistically indistinguishable from the average candidate.

TRIGGER is the interesting one. Blocking signals that never reached an actionable entry removes
a book at −0.098 %, which is **better** than what survives. It is still negative, so it is not
"rejecting profitable opportunities"; it is rejecting the least-bad ones. That is a real cost of
the stage, and it belongs in the roadmap.

## 3. The fold with zero delivered trades

| Fold | Window | Candidates | Delivered | No ML probability | ML_VETO blocks without probability |
|---|---|---|---|---|---|
| F1 | 2024-04-01 → 2025-01-02 | 3,969 | **0** | 3,408 (85.9 %) | 260 |
| F2 | 2025-01-03 → 2025-10-01 | 3,926 | 160 | 102 (2.6 %) | 0 |
| F3 | 2025-10-03 → 2026-06-29 | 3,946 | 201 | 87 (2.2 %) | 10 |

The cause is structural, not a market effect. The out-of-fold probabilities only exist after the
first training window, so the first third of the sample has no ML evidence. The chain treats a
missing probability as a failed veto, so nothing can be delivered in fold 1, even though most of
those candidates were already blocked higher up.

The 260 fold-1 candidates that reached the ML stage with no probability at all are the exact
case the brief calls out: **absence of a prediction was read as a negative prediction.** The
reporting consequence is serious — fold 1 was described as "no delivered trades" as if the
market had been quiet, when in fact the gate had no information.

## 4. What the missing-prediction policy would change

| Policy | Candidates affected | Expectancy of that book | Trades added |
|---|---|---|---|
| `veto` (current) | 270 (2.28 % of all candidates) | −0.333 % | 0 |
| `strict_rr` (R:R ≥ 2.25) | 270 → **0** | — | **0** |

Every candidate whose ML probability was missing had a planned R:R below 2.25, so the stricter
hurdle passes none of them. Two honest conclusions:

1. The missing-prediction policy cannot rescue fold 1 in *this* sample; the fold-1 gate failure
   is largely a training-window artefact, not a filtering decision that a stricter R:R would
   fix.
2. Turning the policy to `strict_rr` would not have changed a single trade in 2.5 years of
   history. That makes it safe to implement, but it also means it is not the fix for fold 1.

## 5. Code changes made (verified, with regression tests)

### 5.1 Missing ML probability is no longer reported as a veto

`backend/app/engines/arbitration/chain.py` + `backend/app/core/config.py`

- New settings: `ML_MISSING_POLICY` (`"veto"` default, or `"strict_rr"`) and
  `ML_MISSING_RR_BUFFER` (1.5).
- The block reason now reads "ML probability unavailable — blocked by the conservative
  missing-prediction policy (not a model bearish verdict)".
- Under `strict_rr` the stage passes only when the plan's R:R clears
  `MIN_RISK_REWARD_RATIO × 1.5` = 2.25.

**Default behaviour is unchanged** (`veto`). This is the least invasive resolution of the
conflict between the brief's "do not change production trading behaviour" and its "implement
explicit handling for unavailable predictions": the handling exists, is documented, and is one
setting away, but no signal is traded differently today.

Tests: `test_missing_ml_probability_is_reported_as_unavailable_not_as_a_bearish_verdict`,
`test_strict_rr_policy_lets_a_high_rr_signal_through_when_ml_is_unavailable`,
`test_present_ml_probability_still_uses_the_base_rate_hurdle`.

### 5.2 Duplicate strategies no longer double-vote

`backend/app/engines/ml/meta_labeling.py::build_candidate_series`

Identical signal columns are collapsed before the majority vote. Without this, the newly found
`ST_DELIVERY_SPIKE` ↔ `ST_RELATIVE_STRENGTH_BREAKOUT` pair could decide the candidate direction
by itself, and the same was already true of `ST_DAILY_FVG_ORDER_BLOCK` ↔
`ST_MULTI_TIMEFRAME_SMC`.

This affects the meta-label candidate set (research path), not the live arbitration chain.

Tests: `test_identical_strategies_do_not_count_as_two_votes`,
`test_distinct_strategies_keep_their_votes`.

## 6. Gate-by-gate verdict

| Gate | Blocks | Informativeness | Action |
|---|---|---|---|
| REGIME | 54.7 % of all candidates | nil (−0.019 pp) | Investigate whether the regime series is too coarse (see roadmap) |
| HTF_BIAS | 23.1 % | small (−0.104 pp) | Keep |
| TRIGGER | 11.4 % | negative (+0.314 pp) | Keep, but measure a wider entry definition |
| RISK_GATE | 2 candidates | not measurable | Keep — it is the safety gate |
| ML_VETO | 7.9 % | nil (−0.013 pp) | Depends on an ML layer that is not distinguishable from chance |
| — | | | |

The chain is not the reason the book loses money. It is, however, spending 55 % of its blocking
budget on a regime filter that cannot be shown to help.
