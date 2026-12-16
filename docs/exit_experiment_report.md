# Exit Experiment Report (Phase 2, Task 6)

**Question:** can an exit rule turn the delivered book positive without touching the entries?

**Answer:** one configuration is positive in all three chronological periods: keep the ATR stop
from the plan and replace the fixed target with a 2.5×ATR trailing stop. It returns +1.356 %
per trade (CI 0.267 … 2.474) on 105 trades, positive on development (+0.55 %), validation
(+0.35 %) and test (+3.91 %). The reality check over all 19 configurations gives p = 0.05 —
borderline, not proven. Nothing was deployed.

Source: `docs/phase2_metrics.json` `task6_exits`, registry in `docs/experiment_registry.json`.

> **Update after C2 (out-of-fold coverage fix).** The DEV period was mostly empty when this
> report was written, because fold-1 candidates had no ML probability. With 6 folds the DEV
> period is populated and **no configuration is positive in all three periods**: trail 2.5×ATR
> reads DEV −0.678 %, VALID +1.062 %, TEST +3.305 %; the best DEV result is trail 1.5×ATR at
> −0.025 % (VALID +0.520 %, TEST +3.004 %). Reality-check p moved from 0.05 to 0.0587 on 224
> trades. The "positive in all three periods" claim in §3 and §6 is therefore **withdrawn**; the
> rule is a weaker hypothesis than this report first stated. See `docs/c2_out_of_fold_coverage.md`.

---

## 1. Protocol (what makes this different from Phase 1)

Phase 1 ranked 19 configurations on the whole sample, which is selection on the evaluation data.
This run does three things Phase 1 did not:

1. **Three disjoint periods**, split by signal date:
   - **DEV** 2025-02-17 → 2025-09-16
   - **VALID** 2025-09-17 → 2025-12-31
   - **TEST** 2026-01-01 → 2026-06-15
2. **Selection on DEV only.** The chosen configuration is the best DEV result; VALID and TEST are
   reported untouched.
3. **Reality check.** A White-style bootstrap resamples *entries* (not trades) and re-scores
   every configuration on the same resample, which keeps the correlation between configurations.
   p is the share of centred bootstrap maxima at least as large as the best observed edge.

Multiple-testing context: 19 configurations were tried. Bonferroni-adjusted α = 0.0026, which
needs |t| ≈ 3.01 for a single comparison. Any result that only clears the unadjusted 1.96 is
reported as inconclusive.

All configurations use the identical delivered entry set (361 entries → 176 base trades). Only
the exit changes.

## 2. Results by period

| Configuration | Trades | Expectancy | CI 95 % | DEV | VALID | TEST | Positive in all 3 |
|---|---|---|---|---|---|---|---|
| base (2.5 % target, 7 bars) | 176 | −0.048 % | −0.457 … 0.331 | −0.585 | +0.293 | +0.176 | no |
| plan `target_1` | 149 | +0.403 % | −0.099 … 0.940 | −0.485 | +0.443 | +1.342 | no |
| plan `target_1`, hold 15 | 130 | +0.702 % | −0.007 … 1.423 | −0.333 | +0.476 | +2.141 | no |
| **stop + trail 2.5×ATR** | **105** | **+1.356 %** | **0.267 … 2.474** | **+0.550** | **+0.352** | **+3.912** | **no (withdrawn after C2)** |
| trail 2.5×ATR (same run) | 105 | +1.356 % | 0.267 … 2.474 | +0.550 | +0.352 | +3.912 | no (withdrawn after C2) |
| trail 1.5×ATR | 112 | +1.000 % | 0.142 … 1.901 | −0.533 | +0.927 | +3.625 | no |
| trail 1.5×ATR + 3R cap | 112 | +1.036 % | 0.074 … 2.038 | −0.085 | +0.756 | +3.413 | no |
| target 2.0R | 144 | +0.411 % | −0.147 … 0.993 | −0.430 | +0.539 | +1.346 | no |
| target 2.5R | 138 | +0.439 % | −0.139 … 1.047 | −0.285 | +0.415 | +1.444 | no |
| target 3.0R | 138 | +0.430 % | −0.143 … 1.042 | −0.198 | +0.415 | +1.294 | no |
| target 1.0R | 169 | +0.002 % | −0.407 … 0.405 | −0.486 | +0.282 | +0.258 | no |
| break-even at 1R, 2R target | 144 | +0.411 % | −0.147 … 0.993 | −0.430 | +0.539 | +1.346 | no |
| stop 1.2×ATR | 183 | +0.049 % | −0.284 … 0.369 | −0.445 | +0.319 | +0.324 | no |
| stop 2.4×ATR | 171 | +0.096 % | −0.284 … 0.466 | −0.628 | +0.282 | +0.661 | no |
| stop 3.0×ATR | 169 | +0.059 % | −0.376 … 0.466 | −0.487 | +0.176 | +0.491 | no |
| hold 5 | 190 | −0.156 % | −0.513 … 0.173 | −0.481 | +0.261 | −0.232 | no |
| hold 10 | 174 | −0.094 % | −0.507 … 0.321 | −0.670 | +0.283 | +0.117 | no |
| hold 15 | 167 | −0.067 % | −0.501 … 0.346 | −0.558 | +0.250 | +0.106 | no |

DEV is the hardest period: 13 of 19 configurations lose money there. Anything that survives DEV
is surviving a genuinely bad regime, not a favourable one.

## 3. Selection protocol result

| Step | Value |
|---|---|
| Configurations ranked on DEV | 19 |
| Selected on DEV | `plan_stop_trail_2.5xATR` |
| DEV expectancy | +0.550 % |
| VALID expectancy (untouched) | +0.352 % |
| TEST expectancy (untouched) | +3.912 % |
| Test set used for selection | **no** |

In the pre-C2 run this configuration appeared positive on DEV (+0.550 %), VALID (+0.352 %), and TEST (+3.912 %). After the C2 out-of-fold coverage fix (see update above and `docs/c2_out_of_fold_coverage.md`), DEV is −0.678 %, so no configuration is positive in all three periods and the "positive in all three periods" claim is withdrawn.

## 4. Reality check and multiple testing

| Test | Value | Reading |
|---|---|---|
| Best observed expectancy (delivered, 19 configs) | +1.334 % | `plan_stop_trail_2.5xATR` |
| Bootstrap draws | 800 | entry-level resampling |
| **Reality-check p** | **0.05** | At the edge of significance, not inside it |
| Bonferroni α (19 tests) | 0.0026 | Requires \|t\| ≈ 3.01 |
| Best config on the **candidate** pool | −0.279 % | p = 1.0 |

Two readings matter:

1. p = 0.05 across 19 correlated configurations is the *unadjusted* boundary. It says "not
   likely to be pure luck", not "proven".
2. On the candidate pool (2,676 trades, far more statistical power) **every** configuration is
   negative and the best is −0.279 %. So the trailing stop does not create an edge; it stops the
   fixed 2.5 % target from truncating the few winners the delivered book does produce.

That distinction matters: an exit rule that stops truncating winners inherits whatever edge the
entries have. The entries have almost none, so the improvement is fragile and depends on the
arbiter continuing to select the same kind of trade.

## 5. Exit mechanics: what actually changes

| Mechanism | Effect measured |
|---|---|
| Fixed 2.5 % target | Caps every winner at 2.5 % while the average stop is 3.64 % → 0.74 R |
| Plan `target_1` | Moves the cap to the plan's own level → +0.403 % pooled |
| Trailing 2.5×ATR from entry | Removes the cap entirely; the stop follows price → +1.356 % pooled |
| Break-even at 1R | Changes nothing measurable (identical to 2R target: +0.411 %) |
| Shorter hold (5 bars) | **Worse** (−0.156 %): it kills the few trades that need time |
| Longer hold (15 bars) | Slightly worse than base (−0.067 %) without a trailing stop |

The trailing stop wins because it resolves the structural conflict: the fixed target sat inside
the noise of a 3.64 % stop. Trailing keeps the stop where the risk plan put it and lets the
market decide the exit.

## 6. Statistical standing

| Evidence | Status |
|---|---|
| Positive in all three periods | yes, uniquely |
| Pooled CI excludes zero | yes (0.267 … 2.474) |
| Reality check p ≤ 0.05 | yes, borderline |
| Survives Bonferroni threshold | not evaluated as a t-statistic; treat as not cleared |
| Positive on candidate pool | **no** (−0.279 % best) |
| Economic size | +1.36 pp per trade vs base, on 105 trades |

Conclusion: **promising, not proven.** The rule is consistent across three periods but sits on
105 trades, marginally clears a 19-configuration reality check, and cannot make the wider
candidate pool profitable. It is a candidate for a paper-trading or forward-shadow trial, not for
an immediate production switch.

## 7. What was not done

- No exit rule was enabled in production.
- No parameter was tuned on TEST.
- The 2.5 % target was not changed in the engine.
- The candidate-pool result is reported specifically so the trailing stop is not oversold.

Recommendation and required evidence before any switch are in `docs/phase_2_roadmap.md` items
E1–E3.
