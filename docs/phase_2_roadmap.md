# Phase 2 Improvement Roadmap

Ordered by evidence strength and risk. Nothing here is implemented beyond the two correctness
fixes marked **done**. Each item lists why it is needed, the evidence, the files it touches, the
tests it needs, and its limits.

**Standing rule:** no item is promoted to production until it is positive out of sample on data
it was not selected on.

---

## 1. Critical correctness fixes

### C1 — Missing ML probability reported as a veto — **done**

- **Why:** absence of a prediction was reported as a negative prediction. Fold 1 delivered zero
  trades for this reason and was described as a quiet market.
- **Evidence:** 3,408 of 3,969 fold-1 candidates (85.9 %) had no out-of-fold probability; 260
  reached the ML stage and were blocked for having no number.
- **Change:** `ML_MISSING_POLICY` (`veto` default, `strict_rr` alternative) and
  `ML_MISSING_RR_BUFFER`; the block reason now says "unavailable", not "veto".
- **Files:** `app/engines/arbitration/chain.py`, `app/core/config.py`.
- **Tests:** 3 new in `tests/test_phase2_validation.py`. All pass.
- **Risk:** `strict_rr` passed 0 of 270 affected candidates in 2.5 years, so the alternative
  policy is safe but also not a fix for fold 1. The real fix is C2.

### C2 — Out-of-fold ML probabilities started only after the first training window — **done**

- **Why:** the first third of every evaluation had no ML evidence, so delivered statistics were
  computed on two thirds of the window. Fold 1 delivered nothing for this reason.
- **Evidence:** F1 delivered 0 trades while 85.9 % of its candidates had no probability.
- **Change:** `fit_and_evaluate(..., n_splits=...)` override (default unchanged) and
  `--ml-splits` in the harness, now 6 folds. Coverage 66.7 % → 80.68 %, first scored date
  2024-10 → 2024-06-13, fold 1 delivered 0 → 24 trades.
- **Result:** delivered book 176 → 224 trades, expectancy −0.048 % → +0.034 % (CI −0.299 …
  +0.381). ML AUC fell 0.591 → 0.555, so the earlier skill was partly an artefact of easy folds.
- **Files:** `app/engines/ml/models_tabular.py`, `scripts/edge_discovery.py`,
  `tests/test_phase2_validation.py`, `docs/c2_out_of_fold_coverage.md`.
- **Tests:** 2 added — more folds score an earlier block; `fit_and_evaluate` returns full-length
  masks for a wider request. Both pass.
- **Risk / limit:** the live predictor still uses its own 3-fold walk-forward, so production is
  unchanged by design. The first ~80 bars per symbol stay unscorable out of fold (29 % of fold 1
  candidates); this is structural, not a bug.

### C3 — Duplicate strategy voting — **done**

- **Why:** two byte-identical strategies counted as two votes in the meta-label majority vote.
- **Evidence:** `ST_DAILY_FVG_ORDER_BLOCK` ≡ `ST_MULTI_TIMEFRAME_SMC` and (new)
  `ST_DELIVERY_SPIKE` ≡ `ST_RELATIVE_STRENGTH_BREAKOUT`, identical on 12/12 runs.
- **Change:** `build_candidate_series` collapses identical columns before voting.
- **Files:** `app/engines/ml/meta_labeling.py`.
- **Tests:** 2 new. Pass.
- **Risk:** changes the meta-label candidate set. It does not touch the live arbitration chain.

### C4 — One candidate per bar (first strategy in registry order)

- **Why:** when several strategies fire on the same bar, only the first is adjudicated, so the
  delivered book depends on registry ordering rather than on setup quality.
- **Evidence:** 6,523 candidates produced one candidate per firing bar by construction;
  `selection_score` is only computed inside `SignalService`.
- **Proposal:** score all firing setups on the same evidence and adjudicate the best.
- **Files:** `app/engines/strategies/selector.py`, `scripts/edge_discovery.py` replay.
- **Tests:** parity test on a bar where two strategies fire with different scores.
- **Risk:** changes the candidate population; re-baseline required.

## 2. Data quality improvements

### D1 — Fabricated context features

- **Why:** three of 32 features carry no information.
- **Evidence:** `india_vix_level` is constant 15.0, `market_breadth_pct` is constant 50.0,
  `sector_momentum_pct` equals `ret_10 × 100` exactly. Dropping them raises AUC 0.5415 → 0.5501.
- **Proposal:** feed real history for India VIX, breadth and sector momentum; when unavailable,
  emit an explicit "unavailable" flag instead of a plausible-looking constant.
- **Files:** `app/engines/ml/features.py`, `app/services/signal_service.py` (live context).
- **Tests:** `test_unavailable_context_features_are_constant_placeholders` currently *pins* the
  defect — invert it when the fix lands.
- **Risk:** changes model inputs. Needs a fresh walk-forward before any expectation of gain.

### D2 — Sector and liquidity are not in the bar data

- **Why:** sector analysis had to use a static map, and all 12 symbols trade above ₹200 crore,
  so liquidity is untestable.
- **Evidence:** all 2,676 candidate trades fell in a single liquidity bucket.
- **Proposal:** widen the universe to 40–50 names across market caps before further segmentation.
- **Risk:** survivorship bias grows unless delisted/history-limited names are included.

## 3. Strategy logic improvements

### S1 — Remove the duplicate pairs from the registry

- **Why:** two pairs are the same rule twice; they inflate consensus counts and confuse
  attribution.
- **Evidence:** `docs/strategy_diagnostics.md` §4.
- **Proposal:** delete one of each pair (keep the better-documented name).
- **Files:** `app/engines/strategies/short_term.py`, `registry.py`.
- **Tests:** a registry test asserting no two strategies emit identical series on a fixed fixture.
- **Risk:** reduces the "19 strategies" headline. Measure after the vote fix (C3) is in place.

### S2 — Quarantine the bottom strategies behind a measurement flag

- **Why:** 17 of 20 strategies are negative standalone; `ADX_EMA50_HTF_STRUCTURE` (−1.087 %) and
  `ATR_DONCHIAN_RS_NIFTY` (−1.125 %) are the worst with usable samples.
- **Evidence:** `docs/strategy_diagnostics.md` table.
- **Proposal:** disable only after a portfolio-level test shows the delivered book improves out
  of sample. Do **not** disable to raise trade counts.
- **Risk:** product decision. Removing a strategy also removes its block/veto behaviour.

### S3 — Investigate why fast resolution wins

- **Why:** trades closing in 1–2 bars earn +0.172 % (n = 1,008, 67 % win) while 6+ bar trades
  lose 0.835 pp. That is the strongest split in the whole study.
- **Proposal:** test entry conditions that select for immediate follow-through (volume expansion
  plus ADX ≥ 30 plus breakout), measured on the same walk-forward.
- **Risk:** post-hoc selection on observed segments — must be confirmed on new data.

## 4. ML improvements

### M1 — Drop the causal SMC feature block

- **Why:** it is the only ablation that improves every metric.
- **Evidence:** AUC 0.5415 → 0.5612, PR-AUC 0.3003 → 0.3158, Brier skill +0.70 % → +1.09 %.
- **Files:** `app/engines/ml/features.py` (`FEATURE_COLUMNS`, `_compute_causal_smc_features`).
- **Tests:** ablation test that pins the improvement; schema test for the reduced feature set.
- **Risk:** `causal_ob_proximity` is a top-5 importance feature in two symbols despite the block
  hurting overall. Verify per-symbol before deleting wholesale.

### M2 — Re-centre the label on the plan's net expectancy

- **Why:** the label asks "did price move ~3 % before a stop", not "did this trade make money".
  Base rate 26 % vs a 52 % trade win rate is the mismatch.
- **Proposal:** label = net return of the exact risk plan (plan stop, plan target, time barrier,
  costs). Then the model learns the thing the gate needs.
- **Files:** `app/engines/ml/features.py::prepare_supervised_dataset`,
  `app/engines/ml/meta_labeling.py`.
- **Tests:** label unit tests for target-first, stop-first, and time-barrier exits net of costs.
- **Risk:** a smaller positive class; needs the uniqueness weights already in `meta_labeling.py`.

### M3 — Report the shuffled-label noise floor next to every score — **partially done**

- **Why:** labels overlap by 5 bars, so adjacent rows are near-duplicates. Shuffled labels score
  AUC 0.53–0.58 out of fold — that is the noise floor, and the real model (0.555 post-C2) is
  inside it.
- **Status:** the purged/embargoed split already exists —
  `models_tabular.purged_embargoed_splits(purge_gap=5, embargo_gap=ML_EMBARGO_BARS)` and
  `fit_and_evaluate` uses it (pinned by `test_more_folds_score_an_earlier_part_of_the_sample`).
  The shuffled-label control is implemented in the Phase-2 probe, but only on the three
  `--ml-symbols`.
- **Proposal:** compute the shuffled control on the full pooled universe and print it beside every
  reported AUC/PR-AUC.
- **Files:** `scripts/phase2_validation.py::ml_probe`, `app/engines/ml/models_tabular.py`.
- **Tests:** a synthetic dataset where the model must score ~0.5 (exists); a test asserting the
  noise-floor field is present in the pooled report.

## 5. Arbitration improvements

### A1 — Re-measure REGIME

- **Why:** it blocks 54.7 % of candidates and its rejects are only 0.019 pp worse than average —
  statistically nothing.
- **Proposal:** compare the causal regime series with a simpler volatility/trend split; only keep
  the version that removes measurably worse trades.
- **Risk:** the regime gate is also a safety control; removing it is not proposed.

### A2 — Re-examine the TRIGGER definition

- **Why:** it removes the least-bad candidates (reject book −0.098 % vs population −0.412 %).
- **Proposal:** widen `TRIGGER_ENTRY_TYPES` to include validated pullback/reclaim triggers and
  measure the delivered book out of sample.
- **Risk:** more trades, more exposure. Only with a positive out-of-sample result.

### A3 — Make ML_VETO report its own value

- **Why:** the gate's rejects are 0.013 pp from average, i.e. it is not filtering on skill.
- **Proposal:** once M2 lands, re-measure. Until then, treat the gate as a veto of convenience.

## 6. Exit and risk management improvements

### E1 — Forward-shadow a trailing stop (weaker hypothesis after C2)

- **Why:** before the C2 coverage fix the 2.5×ATR trailing stop looked positive in all three
  periods (+0.55 / +0.35 / +3.91) with a CI excluding zero. **That claim is withdrawn:** with
  the populated DEV period it reads DEV −0.678 %, VALID +1.062 %, TEST +3.305 %.
- **Evidence:** `docs/exit_experiment_report.md`; post-C2 reality-check p = 0.0587 on 224 trades
  over 19 configurations. The best DEV result is trail 1.5×ATR at −0.025 %.
- **Proposal:** still worth a forward-shadow trial (log what it would have done) for one quarter,
  but only as data collection. No expectation of edge until it is positive out of sample on its
  own DEV period.
- **Files:** `app/engines/backtesting/engine.py` (trailing support already prototyped in the
  simulator), `app/services/signal_service.py` (shadow record only).
- **Tests:** deterministic trailing-stop unit tests; a shadow-log test asserting no order is sent.
- **Risk:** candidate-pool evidence is negative (−0.279 %) and the rule now fails the DEV period.
  It inherits the entries' edge, which is near zero, so it is not deployable on current evidence.

### E2 — Stop capping winners inside the noise band

- **Why:** fixed 2.5 % target vs 3.64 % average stop = 0.74 R, requiring a 58.4 % win rate while
  the book wins 52 %.
- **Proposal:** require `target_1 ≥ 1.5 × ATR stop distance` in the risk manager, or widen the
  target percent per horizon.
- **Files:** `app/engines/risk/manager.py`.
- **Tests:** risk-plan test asserting target distance ≥ 1.5 × stop distance for accepted plans.
- **Risk:** fewer accepted plans. Measure the delivered count before and after.

### E3 — Keep the time stop, do not shorten it

- **Why:** hold 5 bars is worse (−0.156 %) than the 7-bar base (−0.048 %) and 15 bars without a
  trailing stop is also worse. Shortening the time stop kills trades that need time.
- **Proposal:** no change. Recorded so it is not "optimised" later without evidence.

## 7. Performance improvements

### P1 — Make the harness runs cheap and repeatable

- **Why:** a full candidate rebuild is ~25 minutes and needs the network.
- **Proposal:** keep `--cache`/`--reuse` on both harnesses, and add the exit sweep to the cached
  path so a full re-analysis is ~3 minutes.
- **Files:** `scripts/edge_discovery.py` (done), `scripts/phase2_validation.py` (done).
- **Risk:** none.

### P2 — Record the ML ensemble seed

- **Why:** ensembles are not bit-reproducible; delivered counts varied 176–185 across runs.
- **Proposal:** fix the thread count and seed, or store the delivered trade list with every
  metrics file.
- **Files:** `app/engines/ml/models_tabular.py`.
- **Risk:** fixing threads may slow training.

---

## Priority order

| Priority | Item | Reason |
|---|---|---|
| 1 | ~~C2~~ done | Coverage fixed and re-measured; see `docs/c2_out_of_fold_coverage.md` |
| 2 | M3, M1 | The ML layer must beat the shuffled-label noise floor before it is trusted |
| 3 | M2 | Align the label with the trade the platform actually places |
| 4 | E1 | Trailing stop now fails the DEV period; shadow evidence before any switch |
| 5 | E2 | Structural R:R defect with an arithmetic proof |
| 6 | D1, S1 | Cheap, measured, low risk |
| 7 | A1, A2 | Gate tuning — re-baseline first |
| 8 | S2, S3, D2 | Product decisions and new data |

## What must not happen

- No parameter is tuned on the TEST period.
- No strategy is disabled to increase trade frequency.
- No exit change is deployed on the strength of the delivered book alone.
- `auto_trading_enabled` stays `False` until an independent out-of-sample result exists.
