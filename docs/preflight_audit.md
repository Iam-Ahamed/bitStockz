# Preflight audit — Phase 2 causal-validity gate

**Date:** 2026-12-10
**Scope:** the five risk areas named in the Phase-2 brief, reviewed against the committed
Phase-2 artifacts (`docs/phase2_metrics.json`, `docs/experiment_registry.json` and the
reports) and the research harnesses (`backend/scripts/edge_discovery.py`,
`backend/scripts/phase2_validation.py`, `backend/scripts/arbitration_metrics.py`).

**Severity scale**

| Level | Meaning |
|---|---|
| **BLOCKER** | Would invalidate the Phase-2 causal claim or make the measured book unusable. |
| **WARNING** | A real defect or limitation that affects live behaviour, parity or exact reproducibility, but does not invalidate the Phase-2 estimand. |
| **NON-BLOCKING** | Minor/observational; no effect on results. |

**Verdict: 0 BLOCKER, 7 WARNING, 6 NON-BLOCKING.** Phase 2 remains causally valid within its
stated scope (12 large-cap NSE names, daily bars, 2024-01-01 → 2026-06-30, next-open execution,
Indian delivery costs). No production strategy, threshold, ranking rule or configuration was
changed by this audit.

---

## 1. Cross-process arbiter state contamination

| ID | Severity | Finding |
|---|---|---|
| P1 | **WARNING** | The default `ARBITER_STATE_BACKEND=json` store is hydrated once per process (`SignalArbiter._hydrate`, `_hydrated` latch) and every write persists the **whole** committed/lifecycle document (`_persist`). Two processes (API and Celery worker) therefore each keep their own snapshot: process A can overwrite keys last written by process B, and neither sees the other's later commits. `docs/baseline_metrics.md` §9 currently overstates this as a shared hysteresis view. |
| P2 | NON-BLOCKING | `get_shared_arbiter()` is exported but unused; `SignalService` constructs `SignalArbiter()` directly. This is harmless because `get_shared_signal_service()` returns one service per process, so the process still has a single arbiter, but the factory is misleading. |
| P3 | NON-BLOCKING | `get_shared_signal_service()` has no creation lock. Two concurrent first-touch calls could create two services; in practice both routers import it serially at start-up. |

**Phase-2 impact: none.** Both replay harnesses build a fresh arbiter with
`SignalArbiter(state_store=_NullStore())` and call `reset()`
(`edge_discovery.py:731-732`, `arbitration_metrics.py:359-360`). `_NullStore.read()` returns
`{}` and `write()` is a no-op, so no experiment can read live direction memory or write to
`data/arbiter_state.json`. `tests/test_arbitration_metrics.py:108-109` already asserts both
`SignalArbiter(state_store=_NullStore())` and the absence of `get_shared_arbiter` in the
harness. The Phase-1 remediation (versioned compare-and-swap / merge-on-write / TTL) is
deliberately **not** implemented here.

## 2. Shared mutable state and thread safety

The screener runs stage 1 and stage 2 in `ThreadPoolExecutor(6)` pools
(`signal_service.py:997,1201`), and both `analyze_stock` and `run_screener` are invoked through
`asyncio.to_thread`, so several requests can execute engine code concurrently in one process.

| ID | Severity | Finding |
|---|---|---|
| P4 | **WARNING** | `IndianStockDataEngine.fetch_batch_ohlcv` fetches symbols in a worker pool (`indian_stock_data.py:308`), while every `fetch_ohlcv` writes `self.last_fetch_meta` (`:137`, `:161`). Concurrent fetches race on that attribute, so the *diagnostic* provider/freshness metadata reported for one request may belong to another. Returned `ValidationReport`s and prices are per-call and unaffected. |
| P5 | NON-BLOCKING | `SignalService` caches (`_screener_scan_cache`, `_sector_mom_cache`, `_nifty_cache`, `_breadth_cache`) and `_recent_signals` are plain dict/list state with no lock (`signal_service.py:209-213`). Dict/list operations are GIL-atomic, so the worst cases are a duplicate fetch and a lost recent-signal insert during a concurrent rebind; screener results are deterministic per cache key. |

Verified safe: `SignalArbiter.arbitrate` holds an `RLock` for the whole
chain/hysteresis/lifecycle/persist transaction (`arbiter.py:72,195`); the bhavcopy store opens a
per-call SQLite connection with `check_same_thread=False` and guards writes with a lock
(`bhavcopy_sync.py:38-42`); ML training/inference objects are created per call and the saved
bundle is only read.

**Phase-2 impact:** none. The experiments run single-process, single-threaded replays.

## 3. Backtesting lookahead / data leakage

Verified causal:

* `BacktestingEngine.run_signal_series_backtest` refuses same-bar close entry when
  `execute_next_open=False` (`engine.py:194-195`); the simulator fills at the entry bar's
  **open** (`edge_discovery.py:371`) and every entry sets `entry_idx = signal_idx + 1`
  (`:803`). This invariant holds for all 11,841 cached candidates in all three cache copies.
* Exits start at the entry bar and use that bar's high/low after the open; gap-through stops
  fill at the next open; trailing/break-even stops are updated only at the end of a bar and
  apply from the next bar (`edge_discovery.py:430-468`).
* Signal series are vectorised with `shift(>=1)`/backward `rolling` only — no negative shifts,
  centring, `bfill` or full-sample scaling (grep over `app/engines/strategies` and
  `app/engines/ml/features.py`).
* ML labels use forward windows (`features.py:254-277`), but models are trained with
  **expanding, purged and embargoed** folds (`models_tabular.py:44-63,285-305`); `purge_gap=5`
  covers the 5-bar short-term label window, and the scaler lives inside each fold pipeline.
* HTF bias and regime slices use `df.index <= ts` and `searchsorted(ts, side="right")`
  (`arbitration_metrics.py:253-275`), so a bar cannot see a later weekly bar.

| ID | Severity | Finding |
|---|---|---|
| P6 | **WARNING** | The harness "causal base rate" is the expanding mean of OOF labels **including the current bar's label**: `running = cumsum(y_masked)/arange(...)` is mapped to index `i` (`edge_discovery.py:590-591`, `arbitration_metrics.py:204-205`). At bar `i` the ML hurdle therefore contains up to five future bars of label information that production would not have. The leak is harness-only (production uses the realised-history base rate of the promoted bundle), is bounded by one label (`≤1/n` per bar), and biases **against** the delivered book: on each side, the current bar's winning label raises that side's hurdle while a losing label lowers it, so own-side winners are vetoed slightly more and own-side losers passed slightly more. It cannot manufacture the delivered `+0.034 %`; removing it would move the estimate up or leave it unchanged, not create an edge. |
| P7 | NON-BLOCKING | The OOF calibrator is fitted on all OOF labels and then applied to early bars (`models_tabular.py:151-160`). This is transductive rather than strictly point-in-time, but the mapping is monotone and the method choice itself is made on a chronological inner split; it injects no per-trade future outcome. Production calibration at "now" only uses realised labels. |

## 4. Screener vs stock-detail adjudication

Both paths build the same canonical `build_analysis_snapshot` (`signal_service.py:320,1050`),
so lookback, timeframe set, resampling, features, regime, MTF label and trade levels are
identical for identical inputs. The differences that remain are downstream of the snapshot:

| ID | Severity | Finding |
|---|---|---|
| P8 | **WARNING** | ML inference is not identical: the screener asks for `fast_screener_mode=True` (`:1097`) while the detail path uses the full ensemble (`:414-423`), and the detail path adds F&O-ban/surveillance event flags (`:382-388`) that the screener does not. The same symbol/horizon can therefore receive a different ML probability and, at the ML_VETO margin, a different final action between the screener and the detail page. |
| P9 | NON-BLOCKING | The screener re-enriches each candidate in stage 1 and then rebuilds the full snapshot in stage 2 (`:984` vs `:1050`). This is redundant compute, not a correctness issue (the Phase-1 perf item). |

**Phase-2 impact: none.** The harness does not call `SignalService`; it refits ML itself and
runs the chain directly. The audit's causal claim concerns the harness, not live screener/detail
parity. Closing P8 is a Phase-1/live-parity task.

## 5. Research data contamination / reproducibility

Verified:

* Folds and bootstrap draws are deterministic (`FOLDS=3`, `BOOTSTRAP_SEED=7`); Task 1 replays
  the cached book through the production engine: **224/224** trades matched on entry time,
  `max_abs_entry_price_diff = 0`, exit-price difference ≤ ₹0.01, expectancy `+0.034 %`
  (engine `+0.033 %`), chain lift `+0.446 pp`, reality-check `p = 0.0587`.
* The committed metrics are internally consistent where it matters: `task1`, `task5` delivered/
  population and `task6` are identical between the committed file and both reproduction runs.
* All three cache copies are byte-identical (SHA-256 `3f4b57af…`), have 11,841 candidates,
  479 delivered, and `entry_idx == signal_idx + 1` for every entry.

| ID | Severity | Finding |
|---|---|---|
| P10 | **WARNING** | The cache stores candidates but not the OHLCV snapshot, window, universe or a schema/version fingerprint. `--reuse` replays `signal_idx`/`entry_idx` **positionally** against a fresh `_fetch` (`phase2_validation.py:1007-1016,1020`), so a changed bar count or a vendor revision silently re-aligns a candidate to another date instead of failing. The committed run is unaffected because its window is closed (end 2026-06-30) and it was produced from the same cache, but exact reproduction depends on the market-data provider. |
| P11 | **WARNING** | The committed `phase2_metrics.json` is a hybrid of two data vintages: existing Task-2/3/4 blocks came from the original run, while the new `symbol`/`ml_prob`/`htf_confirmation` blocks were injected from the extended run. Re-fetching today moves a few segment buckets by 1–2 trades and some third-decimal values (e.g. `no_consensus` 743 trades in the JSON vs 741 / 744 in the two reproduction runs; Task-4 importances move more, as expected from threaded ML training). `docs/strategy_diagnostics.md` §3/§4 quote the 744-trade run, so those two tables differ by one trade from the committed JSON. Headline/task5/task6 conclusions are unchanged. |
| P12 | **WARNING** | `experiment_registry.json` hard-codes `reproducibility.cached_candidates = "/tmp/edge_cache_full.json"`, but the committed metrics were produced from `edge_cache_c2.json` (361 vs 479 delivered). A reproduction attempt following the registry literally would not reproduce the committed book. The `/tmp/...` default is also POSIX-only; `phase2_validation.py` runs on Windows from `backend/`. |
| P13 | NON-BLOCKING | Committed `phase2_metrics.json` embeds an absolute Windows temp path (`cached_entries_used`) and a `generated_at` timestamp, so the file is non-portable and every rerun produces a diff. |

**Phase-2 impact:** the estimand and every decision-relevant conclusion reproduce; only
bucket-level third-decimal numbers and threaded-ML importances move. Recommended follow-up
(not done here): pin an OHLCV parquet + hash next to the candidate cache, generate the metrics
in one pass from that snapshot, and make the registry cite the cache actually used.

---

## Causal-validity statement

Phase 2 is a **causal, next-open, cost-inclusive replay**, not an in-sample fit:

1. A signal is evaluated on bar `i` using only data available at that close; the trade fills at
   the open of bar `i+1` (`entry_idx = signal_idx + 1`, verified for every cached entry).
2. Exits are evaluated forward from the entry bar with gap-through fills; no exit can use a
   later bar to set the price it is filled at.
3. ML probabilities are out-of-fold, produced by expanding purged/embargoed folds; features are
   backward-only. The only lookahead found is the harness base-rate hurdle (P6), which is
   bounded by one label and biases the result **against** finding an edge.
4. The arbiter replay is isolated from live state (`_NullStore`, fresh arbiter, `reset()`).
5. The simulator and the production engine agree on the full delivered book (224/224 matched),
   and the headline result survives the independent reality check (`p = 0.0587` over 19 exit
   configurations) — the measured edge is weak and not established, which is the honest
   conclusion; it is not an artifact of leakage.

**Bottom line:** no preflight BLOCKER. The Phase-2 numbers should be read as a within-sample,
daily-bar, 12-large-cap estimate with limited power — which is exactly how the reports frame
them — and the live-parity/cross-process defects above must be fixed before any production
alpha claim (Phase 1 scope).

## Verification run

* `backend/.venv/Scripts/python.exe -m pytest tests -q` → **199 passed** (77.6 s).
* Cache invariants: 11,841/11,841 entries next-open; 479 delivered; identical SHA-256 across
  root/`p2repro`/`p2ext` caches.
* Task 1 replay: 224 engine trades = 224 simulator trades; expectancy `+0.034 %`; realism check
  `p = 0.0587`; ML-VETO drift `−0.519 → −0.506 pp`.
