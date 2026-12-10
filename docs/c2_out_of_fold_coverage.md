# C2 — Out-of-Fold Coverage Fix and Re-measurement

**Item:** roadmap C2, "out-of-fold ML probabilities start only after the first training window".
**Status:** implemented and re-measured.
**Date:** 2026-12-10.

---

## 1. The defect

`purged_embargoed_splits` builds an expanding-window walk-forward. The first block of the sample
is held back as initial training data, so it never receives an out-of-fold prediction. The walk
then scores blocks 2..N only.

In fast mode the runner used `n_splits = 2`, and fold size is `n // (n_splits + 1)`, i.e. one
third of the sample. Result: **the first third of every symbol's history had no ML probability at
all.**

Because the arbitration chain treats a missing probability as a failed ML veto, nothing could be
delivered in that period. That is why fold 1 showed zero delivered trades. It was a measurement
gap, not a quiet market.

## 2. The change

| File | Change |
|---|---|
| `backend/app/engines/ml/models_tabular.py` | `fit_and_evaluate(..., n_splits=None)` — new optional override. Default unchanged. |
| `backend/scripts/edge_discovery.py` | New `ML_SPLITS = 6` constant, `--ml-splits` flag, `n_splits` passed into the fit, and OOF coverage recorded per symbol (`oof_splits`, `oof_coverage_pct`, `oof_first_date`, `oof_last_date`). |
| `backend/tests/test_phase2_validation.py` | 2 new tests: more folds score an earlier part of the sample; `fit_and_evaluate` accepts a wider request and returns full-length masks. |

Why 6 folds: coverage is `n_splits / (n_splits + 1)`. Two folds covers 67 %, six covers 86 %
of the rows that carry a label; the first scored date moves from about 2024-10 to 2024-06-13.
Eight folds would cover more, but each validation block then holds about 65 rows, which is too
noisy to trust.

**The live predictor is unchanged.** `app/engines/ml/predictor.py` builds its own walk-forward
with `n_splits=3` and was not touched. Only the research harness asks for the wider split, so
production signals are identical to before. This is deliberate: more folds make each model see
less data before its first prediction.

## 3. Coverage, before and after

| Measure | Before (2 folds) | After (6 folds) |
|---|---|---|
| OOF coverage of labeled rows | 66.7 % | **80.68 %** |
| First out-of-fold date | ≈ 2024-10 | **2024-06-13** |
| Out-of-fold rows pooled (12 symbols) | 4,608 | 5,712 |
| Fold 1 candidates with no probability | 3,408 (85.9 %) | **1,154 (29.1 %)** |
| Fold 1 candidates blocked at ML for no probability | 260 | **70** |
| Fold 1 delivered entries | 0 | **46** |
| Fold 1 delivered trades | 0 | **24** |

Fold 1 now delivers. It is still the weakest fold (−0.118 % on 24 trades), and the residual
1,154 missing probabilities are the honest limit: the first ~80 rows of each symbol cannot be
predicted out of fold by any expanding-window scheme. No amount of fold shuffling removes that;
the only honest options are to start the record later or to accept a smaller warm-up.

## 4. Re-measured delivered book

| Metric | Before | After |
|---|---|---|
| Delivered entries | 361 | 479 |
| Delivered trades | 176 | 224 |
| Win rate | 57.39 % | 58.93 % |
| Expectancy | −0.048 % | **+0.034 %** |
| Expectancy CI 95 % | −0.457 … +0.331 | −0.299 … +0.381 |
| Profit factor | 0.97 | 1.02 |
| Avg cost | 32.87 bps | 32.77 bps |
| Effective independent observations | 96.8 | 130.5 |
| Zero-cost expectancy | +0.281 % | +0.362 % |
| Break-even cost multiple | 0.85× | 1.08× |

The delivered book is now marginally positive and the effective sample grew by a third. The
confidence interval still spans zero, so this is **not** evidence of profitability — it is
evidence that the previous negative number was partly an artefact of missing data.

Fold by fold (delivered, base config):

| Fold | Window | Trades | Expectancy |
|---|---|---|---|
| F1 | 2024-04-01 → 2025-01-02 | 24 | −0.118 % |
| F2 | 2025-01-03 → 2025-10-01 | 82 | −0.241 % |
| F3 | 2025-10-03 → 2026-06-29 | 118 | +0.256 % |

Two of three folds are still negative.

## 5. What this did to the other findings

### Gates

| Stage | Reject book before | Reject book after | Increment after |
|---|---|---|---|
| REGIME | −0.431 % | −0.431 % | −0.019 % |
| HTF_BIAS | −0.516 % | −0.531 % | −0.119 % |
| TRIGGER | −0.098 % | −0.063 % | +0.349 % |
| ML_VETO | −0.425 % | −0.519 % | −0.107 % |
| DELIVERED | −0.048 % | +0.034 % | +0.446 % |

The chain's overall lift improved from 0.364 pp to 0.446 pp, and the ML veto now removes
measurably worse trades (−0.107 pp instead of −0.013 pp). REGIME is still indistinguishable
from the population.

### ML quality

| Metric | Before | After |
|---|---|---|
| Pooled ROC-AUC | 0.5913 | **0.5546** |
| PR-AUC | 0.3534 | 0.3382 |
| Brier skill vs base rate | +2.43 % | **+1.21 %** |
| Precision / recall at 0.5 | 0.134 / 0.011 | 0.250 / 0.003 |
| Base rate | 0.2789 | 0.2824 |

The model looks **weaker**, and that is the honest reading: the earlier folds were easy because
they came after a long training window in a single volatility regime. Adding the harder early
period removes most of the apparent skill. The shuffled-label control from Phase 2 still applies
— a model on random labels scored AUC 0.515–0.576 on the same three symbols — so a real 0.5546
is inside the noise band.

### Exits

| Configuration | Trades | Expectancy | DEV | VALID | TEST | Positive in all 3 |
|---|---|---|---|---|---|---|
| base | 224 | +0.034 % | −0.824 % | +0.387 % | +0.277 % | no |
| plan `target_1` | 197 | +0.432 % | −0.869 % | +0.431 % | +1.456 % | no |
| plan `target_1`, hold 15 | 164 | +0.715 % | −0.358 % | +0.189 % | +2.246 % | no |
| trail 2.5×ATR | 132 | +1.080 % | −0.678 % | +1.062 % | +3.305 % | **no** |
| trail 1.5×ATR | 153 | +1.141 % | −0.025 % | +0.520 % | +3.004 % | **no** |
| trail 1.5×ATR + 3R | 143 | +0.745 % | −0.462 % | +0.238 % | +2.903 % | no |
| hold 5 | 244 | −0.194 % | −0.920 % | +0.170 % | −0.062 % | no |

The Phase-2 claim that the trailing stop was "positive in all three periods" **no longer holds**.
With the DEV period now populated, every configuration loses money in DEV. The best DEV result
is trail 1.5×ATR at −0.025 %, and its VALID/TEST results (+0.52 %, +3.00 %) were not used for
selection.

Reality check over the 19 configurations: best observed +1.162 %, p = **0.0587** (was 0.05 with
the smaller book). On the candidate pool the best configuration is still −0.279 %. So the exit
work remains a hypothesis, and a weaker one than Phase 2 reported.

## 6. Verdict

1. **C2 is fixed for measurement.** Fold 1 delivers, coverage rose from 67 % to 81 %, and the
   delivered book is 33 % larger.
2. **The residual warm-up is structural.** The first ~80 bars per symbol cannot be scored out of
   fold. Reported, not hidden.
3. **Production was not changed.** The live predictor keeps its own split.
4. **The headline improved but did not clear significance.** +0.034 % with CI −0.299 … +0.381.
5. **Two earlier claims weakened:** the ML skill is lower (AUC 0.591 → 0.555), and the trailing
   stop is no longer positive in every period.
6. Profitability is still not proven. `auto_trading_enabled` stays `False`.

Re-run commands:

```
cd backend
./.venv/Scripts/python.exe scripts/edge_discovery.py \
    --json ../docs/edge_discovery_metrics.json \
    --cache /tmp/edge_cache_c2.json --ml-splits 6
./.venv/Scripts/python.exe scripts/phase2_validation.py \
    --reuse /tmp/edge_cache_c2.json --json ../docs/phase2_metrics.json \
    --registry ../docs/experiment_registry.json
```
