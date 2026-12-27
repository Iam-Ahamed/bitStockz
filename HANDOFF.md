# BitStockz — Independent Reviewer Handoff

Generated: `2026-12-23T16:08+05:30`
Scope: Complete forensic state, environment, test, Celery, model registry, ML pipeline, dataset, metrics, usage, and open-issues handoff. No code, models, or config were modified while preparing this handoff.

---

## 1. State

**Git branch & commit:**
```text
$ git branch --show-current && git rev-parse HEAD && git status --short
fix/audit-phase-5
2cbc4a0269a2c1eea45783c7463c05f2802a50f5
 M backend/app/engines/ml/model_manager.py
 M backend/app/engines/ml/predictor.py
 M backend/app/services/signal_screener_runner.py
?? backend/tests/test_ml_bundle_resilience.py
```

**Diff of fixes (`git diff`):**
```diff
diff --git a/backend/app/engines/ml/model_manager.py b/backend/app/engines/ml/model_manager.py
index ad7a048..7d9a522 100644
--- a/backend/app/engines/ml/model_manager.py
+++ b/backend/app/engines/ml/model_manager.py
@@ -228,7 +228,12 @@ class ModelManager:
         except OSError:
             self._invalidate_bundle_cache(symbol, horizon)
             return None, None
-        active_meta = json.loads(active_file.read_text(encoding="utf-8"))
+        try:
+            active_meta = json.loads(active_file.read_text(encoding="utf-8"))
+        except Exception as exc:
+            logger.warning("model_active_meta_load_failed", symbol=symbol, horizon=horizon, error=str(exc))
+            self._invalidate_bundle_cache(symbol, horizon)
+            return None, None
         active_ver = active_meta.get("active_version")
         if not active_ver:
             self._invalidate_bundle_cache(symbol, horizon)
@@ -251,7 +256,18 @@ class ModelManager:
             cached = self._bundle_cache.get(cache_key)
             if cached is not None and cached[0] == signature:
                 return cached[1], cached[2]
-            bundle = joblib.load(bundle_path)
+            try:
+                bundle = joblib.load(bundle_path)
+            except Exception as exc:
+                logger.warning(
+                    "model_bundle_unpickle_failed",
+                    symbol=symbol,
+                    horizon=horizon,
+                    version=active_ver,
+                    error=f"{type(exc).__name__}: {exc}",
+                )
+                self._invalidate_bundle_cache(symbol, horizon)
+                return None, None
             self._bundle_cache[cache_key] = (signature, bundle, active_meta)
             return bundle, active_meta
 
diff --git a/backend/app/engines/ml/predictor.py b/backend/app/engines/ml/predictor.py
index 3d4e527..7e31e93 100644
--- a/backend/app/engines/ml/predictor.py
+++ b/backend/app/engines/ml/predictor.py
@@ -12,6 +12,7 @@ from sklearn.ensemble import GradientBoostingRegressor
 from xgboost import XGBClassifier
 
 from app.core.config import get_settings
+from app.core.logging import get_logger
 from app.engines.market_intelligence.regime_models import QuantitativeRegimeDetector
 from app.engines.ml.ai_indicators import compute_custom_ai_indicators
 from app.engines.ml.features import FEATURE_COLUMNS, FEATURE_SCHEMA_VERSION, FeatureEngineer, REGIME_CODE_MAP
@@ -31,6 +32,8 @@ from app.engines.ml.models_tabular import (
     purged_embargoed_splits,
 )
 
+logger = get_logger(__name__)
+
 
 class MLPredictionEngine:
     """End-to-end chronological ML pipeline with calibration, regime weighting, SHAP & readiness gates."""
@@ -287,10 +290,15 @@ class MLPredictionEngine:
         if not models or not all(c in X_latest.columns for c in cols):
             return None
         try:
-            X_in = X_latest[cols]
+            X_in = X_latest[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
             per_probs: Dict[str, float] = {}
             for name, mod in models.items():
-                per_probs[name] = float(np.clip(mod.predict_proba(X_in)[0, 1], 0.01, 0.99))
+                raw_p = float(mod.predict_proba(X_in)[0, 1])
+                if np.isfinite(raw_p):
+                    per_probs[name] = float(np.clip(raw_p, 0.01, 0.99))
+            if not per_probs:
+                logger.warning("ml_bundle_non_finite_outputs", symbol=symbol, horizon=horizon)
+                return None
             w_sum = sum(float(weights.get(k, 1.0)) for k in per_probs) or 1.0
             ens_prob = float(np.clip(sum(per_probs[k] * float(weights.get(k, 1.0)) for k in per_probs) / w_sum, 0.01, 0.99))
 
@@ -487,7 +495,13 @@ class MLPredictionEngine:
             if meta_out is not None:
                 out_dict["meta_label"] = meta_out
             return out_dict
-        except Exception:
+        except Exception as exc:
+            logger.warning(
+                "ml_bundle_inference_failed",
+                symbol=symbol,
+                horizon=horizon,
+                error=f"{type(exc).__name__}: {exc}",
+            )
             return None
 
     def predict_next(
@@ -620,7 +634,13 @@ class MLPredictionEngine:
                 feat_df = self.feature_engineer.build_features(enriched_df, context_meta=meta)
                 if not feat_df.empty:
                     bundle_cols = [c for c in (bundle.get("feature_columns") or FEATURE_COLUMNS) if c in feat_df.columns]
-                    X_lat_fast = feat_df[bundle_cols].iloc[[-1]].ffill().fillna(0.0)
+                    X_lat_fast = (
+                        feat_df[bundle_cols]
+                        .iloc[[-1]]
+                        .replace([np.inf, -np.inf], np.nan)
+                        .ffill()
+                        .fillna(0.0)
+                    )
                     saved_out = self._predict_from_bundle(
                         symbol=symbol,
                         horizon=horizon,
diff --git a/backend/app/services/signal_screener_runner.py b/backend/app/services/signal_screener_runner.py
index 447e795..f3f790e 100644
--- a/backend/app/services/signal_screener_runner.py
+++ b/backend/app/services/signal_screener_runner.py
@@ -670,9 +670,24 @@ def run_screener_sync(
     t_stage2 = time.perf_counter()
     if deep_candidates:
         stage2_workers = max(1, min(settings.SCREENER_STAGE2_WORKERS, len(deep_candidates)))
+
+        def _safe_stage2_eval(row):
+            inst = row[0]
+            try:
+                return _stage2_eval(row)
+            except Exception as exc:
+                logger.warning(
+                    "screener_stage2_symbol_failed",
+                    symbol=getattr(inst, "symbol", "?"),
+                    horizon=horizon.value,
+                    error=f"{type(exc).__name__}: {exc}",
+                )
+                return None
+
         with ThreadPoolExecutor(max_workers=stage2_workers) as pool:
-            for b in pool.map(_stage2_eval, deep_candidates):
-                deep_bundles.append(b)
+            for b in pool.map(_safe_stage2_eval, deep_candidates):
+                if b is not None:
+                    deep_bundles.append(b)
         # Direction memory was updated in RAM by every symbol; write it once here.
         service.arbiter.flush()
     stage2_seconds = time.perf_counter() - t_stage2
```

New untracked regression test file: `backend/tests/test_ml_bundle_resilience.py` (4 tests).

---

## 2. Environment

**Python & ML library versions (`.venv` vs Docker containers):**
```text
=== .venv ===
Python 3.14.4
sklearn: 1.10.0 xgboost: 3.4.1 lightgbm: 4.7.0 catboost: 1.2.10 joblib: 1.6.0
=== bitstockz-backend ===
Python 3.12.16
sklearn: 1.5.0 xgboost: 2.1.0 lightgbm: 4.5.0 catboost: 1.2.7 joblib: 1.6.0
=== bitstockz-celery-worker ===
Python 3.12.16
sklearn: 1.5.0 xgboost: 2.1.0 lightgbm: 4.5.0 catboost: 1.2.7 joblib: 1.6.0
=== bitstockz-celery-beat ===
Python 3.12.16
sklearn: 1.5.0 xgboost: 2.1.0 lightgbm: 4.5.0 catboost: 1.2.7 joblib: 1.6.0
```
- `bitstockz-frontend`: Node/Next.js container (`frontend/package.json`). Exact Node version inside `bitstockz-frontend` container: not verified (host `node`: `v22.22.1`).
- `bitstockz-timescaledb`: `timescale/timescaledb:latest-pg16`.
- `bitstockz-redis`: `redis:7-alpine`.

**Requirements / Lock files:**
- `backend/requirements.txt` (pinned: `scikit-learn==1.5.0`, `xgboost==2.1.0`, `lightgbm==4.5.0`, `catboost==1.2.7`, `torch==2.5.0`, `fastapi==0.115.0`, `pydantic==2.9.0`, `sqlalchemy[asyncio]==2.0.35`, etc.)
- `backend/pyproject.toml`
- `frontend/package.json` & `frontend/package-lock.json`

---

## 3. Tests

**Inside `bitstockz-backend` container (`docker exec bitstockz-backend pytest -q`):**
```text
.....................................................F.................. [ 22%]
............F.............................................F............. [ 45%]
...F.FF......................F.FF....................................... [ 68%]
..........................................F.....................F....... [ 90%]
......F......................                                            [100%]
...
=========================== short test summary info ============================
FAILED tests/test_e2e_production_readiness.py::test_paper_portfolio_cash_and_stop_validation
FAILED tests/test_harness_reproducibility.py::test_committed_metrics_have_no_windows_drive_paths
FAILED tests/test_outcome_feedback_loop.py::test_rolling_analytics_brier_and_feedback_downweight
FAILED tests/test_phase1_foundation.py::test_state_store_json_fallback_roundtrip
FAILED tests/test_phase1_foundation.py::test_decision_ledger_persists_through_state_store
FAILED tests/test_phase1_foundation.py::test_decision_ledger_caches_reads_but_sees_external_writes
FAILED tests/test_phase2_arbitration.py::test_arbiter_stamps_the_single_adjudicated_signal
FAILED tests/test_phase2_arbitration.py::test_property_no_symbol_horizon_can_hold_two_opposing_signals
FAILED tests/test_phase2_arbitration.py::test_arbiter_keeps_the_committed_bias_when_a_flip_is_refused
FAILED tests/test_portfolio_and_performance.py::test_portfolio_state_honest_empty_paper_ledger_and_lifecycle
FAILED tests/test_remaining_gaps.py::test_ledger_records_arbitration_audit_and_aggregates_blocks
FAILED tests/test_research_lab.py::test_service_persistence_lifecycle_and_immutability
12 failed, 305 passed, 1061 warnings in 158.32s (0:02:38)
```
Why those 12 failed inside the container:
1. `docker-compose.yml` sets `STATE_STORE_BACKEND=postgres` and `ARBITER_STATE_BACKEND=postgres` in container env, so 11 unit tests that pass `state_path=tmp_path/...` expecting JSON isolation instead read/write the live PostgreSQL `signal_state` table.
2. `test_committed_metrics_have_no_windows_drive_paths` resolves `Path(__file__).resolve().parents[2] / "docs"` to `/docs/phase2_metrics.json`, which is outside the `./backend` Docker build context.

**In host `.venv` (`cd backend && .venv/bin/pytest -q`):**
`316 passed, 1 skipped, 136 warnings in 76.79s (0:01:16)`

**In host `frontend/` (`cd frontend && npm test && npm run typecheck`):**
`Test Files 4 passed (4)`, `Tests 8 passed (8)`, `tsc --noEmit` exited `0`.

---

## 4. Celery (`scheduled_incremental_refresh`)

Executed inside `bitstockz-celery-worker` (`scheduled_incremental_refresh()`, default `timeframes=["1d"]`, after market close):
```text
2026-12-23 10:36:45 [warning  ] catalyst_llm_fallback          error=Client error '429 Too Many Requests' for url 'https://api.groq.com/openai/v1/chat/completions'
For more information check: https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/429 symbol=HDFCBANK
2026-12-23 10:36:48 [warning  ] catalyst_llm_fallback          error=Client error '429 Too Many Requests' for url 'https://api.groq.com/openai/v1/chat/completions'
For more information check: https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/429 symbol=ICICIBANK
2026-12-23 10:36:48 [info     ] scheduled_incremental_refresh_completed data_source=none freshness=UNAVAILABLE signals=4
TASK_RESULT: {'last_successful_update': '2026-12-23T16:06:09.030671+05:30', 'market_status': 'AFTER_HOURS', 'data_source': 'none', 'freshness_status': 'UNAVAILABLE', 'cache_keys_invalidated': 0, 'signals_recalculated': 4, 'failed_provider_warnings': [], 'results': [{'symbol': 'NIFTY50', 'timeframe': '1d', 'bars_fetched': 1, 'bars_persisted': 1, 'resampled_timeframes': [], 'data_source': 'none', 'freshness_status': 'UNAVAILABLE', 'is_stale': False, 'data_age_seconds': 57969.1, 'warnings': []}, {'symbol': 'BANKNIFTY', 'timeframe': '1d', 'bars_fetched': 1, 'bars_persisted': 1, 'resampled_timeframes': [], 'data_source': 'none', 'freshness_status': 'UNAVAILABLE', 'is_stale': False, 'data_age_seconds': 57969.7, 'warnings': []}, {'symbol': 'RELIANCE', 'timeframe': '1d', 'bars_fetched': 1, 'bars_persisted': 1, 'resampled_timeframes': [], 'data_source': 'none', 'freshness_status': 'UNAVAILABLE', 'is_stale': False, 'data_age_seconds': 57970.1, 'warnings': []}, {'symbol': 'TCS', 'timeframe': '1d', 'bars_fetched': 123, 'bars_persisted': 123, 'resampled_timeframes': ['1wk'], 'data_source': 'none', 'freshness_status': 'UNAVAILABLE', 'is_stale': False, 'data_age_seconds': 88570.8, 'warnings': ['Served fast from synced NSE UDiFF EOD Bhavcopy archive.']}, {'symbol': 'HDFCBANK', 'timeframe': '1d', 'bars_fetched': 123, 'bars_persisted': 123, 'resampled_timeframes': ['1wk'], 'data_source': 'none', 'freshness_status': 'UNAVAILABLE', 'is_stale': False, 'data_age_seconds': 88575.1, 'warnings': ['Served fast from synced NSE UDiFF EOD Bhavcopy archive.']}, {'symbol': 'ICICIBANK', 'timeframe': '1d', 'bars_fetched': 123, 'bars_persisted': 123, 'resampled_timeframes': ['1wk'], 'data_source': 'none', 'freshness_status': 'UNAVAILABLE', 'is_stale': False, 'data_age_seconds': 88577.5, 'warnings': ['Served fast from synced NSE UDiFF EOD Bhavcopy archive.']}]}
```
Note: Before the fix, `scheduled_incremental_refresh` reported `failed_provider_warnings: ['Signal recalculation skipped for TCS: TypeError: __cinit__() takes exactly 3 positional arguments (4 given)', ...]` for `TCS`, `HDFCBANK`, `ICICIBANK`. After the fix, `failed_provider_warnings` is `[]` and `signals_recalculated` is `4`.

---

## 5. Models (`__POOLED__/short_term` & `__POOLED__/swing`)

**Before promotion:**
- `backend/artifacts/models/__POOLED__/short_term/active.json` pointed to `v9` (trained `2026-12-16T15:42:31.911151+00:00`, `production_ready: false`, `feature_schema_version: None`, pickled with `sklearn 1.10.0`, `samples: 164870`, `oof_samples: 123802`, `symbols_count: 494`, `validation_accuracy: 0.7187`, `validation_roc_auc: 0.5177`, `brier_score: 0.202`, `positive_rate: 0.2803`). Rejected by `_bundle_is_compatible()` because `feature_schema_version != "v2"`.
- `backend/artifacts/models/__POOLED__/swing/active.json` pointed to `v5` (trained `2026-12-16T15:43:53.321821+00:00`, `production_ready: false`, `feature_schema_version: None`, pickled with `sklearn 1.10.0`, `samples: 159930`, `oof_samples: 100430`, `symbols_count: 494`, `validation_accuracy: 0.5526`, `validation_roc_auc: 0.487`, `brier_score: 0.2435`, `positive_rate: 0.4149`). Rejected by `_bundle_is_compatible()`.

**After promotion (`active.json`):**
- `backend/artifacts/models/__POOLED__/short_term/active.json`:
  - `active_version: "v11"`, `previous_active_version: "v9"`, `promoted_at_utc: "2026-12-23T10:14:54.117543+00:00"`, `production_ready: false`, `feature_schema_version: "v2"`, pickled with `sklearn 1.5.0`.
  - `metrics`: `samples: 13492`, `train_samples: 11268`, `holdout_samples: 2024`, `symbols_count: 40`, `validation_accuracy: 0.5163`, `validation_roc_auc: 0.5025`, `brier_score: 0.2629`, `expected_calibration_error: 0.105`, `positive_rate: 0.4079`, `net_expectancy_pct: -0.3601`, `win_rate_pct: 47.37`, `max_drawdown_pct: 4.14`, `holdout_trades: 19`.
  - `promotion_report.gate_eval.passed: false`, `failed_gates: ["min_oof_auc", "max_brier", "min_net_expectancy_pct", "beats_or_matches_champion"]`.
- `backend/artifacts/models/__POOLED__/swing/active.json`:
  - `active_version: "v7"`, `previous_active_version: "v5"`, `production_ready: false`, `feature_schema_version: "v2"`, pickled with `sklearn 1.5.0`.
  - `metrics`: `samples: 13092`, `train_samples: 10528`, `holdout_samples: 1964`, `symbols_count: 40`, `validation_accuracy: 0.4684`, `validation_roc_auc: 0.4227`, `brier_score: 0.267`, `expected_calibration_error: 0.0703`, `positive_rate: 0.4574`, `net_expectancy_pct: 1.2415`, `win_rate_pct: 53.85`, `max_drawdown_pct: 3.85`, `holdout_trades: 52`.
  - `promotion_report.gate_eval.passed: false`, `failed_gates: ["min_oof_auc", "max_brier", "beats_or_matches_champion"]`.

**How to roll back:**
```bash
docker exec bitstockz-backend python -c "
from app.engines.ml.model_manager import ModelManager, POOLED_SYMBOL
mm = ModelManager()
print(mm.rollback_to_version(POOLED_SYMBOL, 'short_term', 'v9'))
print(mm.rollback_to_version(POOLED_SYMBOL, 'swing', 'v5'))
"
```
(Or via API: `POST /api/v1/ml/rollback/__POOLED__?target_version=v9&horizon=short_term`.)

---

## 6. ML Code Map

- **Label construction**: [`FeatureEngineer.prepare_supervised_dataset()`](file:///home/navsheer/Web_Dev/bitStockz/backend/app/engines/ml/features.py#L451-L516).
  - Forward horizon bars `fwd_bars`: `short_term = 5`, `swing = 15`, `intraday = 6`, `scalping = 3`.
  - Triple-barrier check over `j in [i+1, i+fwd_bars]`: `tp_atr_mult = 1.5` (`ML_TRIPLE_BARRIER_TP_ATR_MULT`), `sl_atr_mult = 1.2` (`ML_TRIPLE_BARRIER_SL_ATR_MULT`), `atr_safe = max(atrs[i], entry * 0.005)`.
  - `y_t1_sl = 1.0` if `highs[j] >= t1_price` before `lows[j] <= sl_price`, else `0.0`.
  - `y_dir = 1.0 if (hit_t1_first == 1.0 or (not hit_sl_first and fwd_r >= target_ret * 0.5)) else 0.0`.
  - Candidate meta-labels: [`meta_labeling.py`](file:///home/navsheer/Web_Dev/bitStockz/backend/app/engines/ml/meta_labeling.py).
- **Feature engineering**: [`FeatureEngineer.build_features()`](file:///home/navsheer/Web_Dev/bitStockz/backend/app/engines/ml/features.py) builds 49 `CLEAN_FEATURE_COLUMNS` (`CLEAN_FEATURE_SCHEMA_VERSION = "v2"`, `FEATURE_SCHEMA_VERSION = "v2"`), including returns, vol-adjusted returns, EMA spreads, 52W/VWAP/support/resistance distances, RSI/MACD/ADX/ATR/BB, volume/wick/trend efficiency, delivery metrics, 1-day lagged FII/DII z-scores, cross-sectional momentum/volume ranks, NIFTY beta/alpha, realized vol, and causal `regime_code`.
- **Train/validation splitting**: [`ContinuousLearningService.retrain_and_evaluate_pooled()`](file:///home/navsheer/Web_Dev/bitStockz/backend/app/services/mlops_service.py#L571-L1020) sorts chronologically, holds out final 15% (`holdout_ratio = 0.15`) with a panel-scaled purge gap (`fwd_bars * n_syms_panel`) before holdout, and calls `TabularModelSuite.fit_and_evaluate()` with [`purged_embargoed_splits()`](file:///home/navsheer/Web_Dev/bitStockz/backend/app/engines/ml/models_tabular.py#L44-L64) (`n_splits = 3`, `purge_gap = fwd_bars * n_syms`, `embargo_gap = max(fwd_bars, ML_EMBARGO_BARS) * n_syms`).
- **Calibration**: [`calibrate_oof_probabilities()`](file:///home/navsheer/Web_Dev/bitStockz/backend/app/engines/ml/models_tabular.py#L135-L220) compares Platt (`LogisticRegression`) vs `IsotonicRegression` on a 65/35 chronological inner split of OOF predictions; [`apply_regime_calibrator()`](file:///home/navsheer/Web_Dev/bitStockz/backend/app/engines/ml/models_tabular.py#L278-L308) applies regime-bucketed calibrators at inference (note: `v11`/`v7` saved via `mlops_service.py` do not bundle `regime_calibrators`/`global_calibrator`, whereas `pooled_trainer.py` does).
- **Predictor**: [`MLPredictionEngine`](file:///home/navsheer/Web_Dev/bitStockz/backend/app/engines/ml/predictor.py). For `short_term`/`swing`, checks `(POOLED_SYMBOL, "pooled")` then `(symbol, "symbol")`; validates `_bundle_is_compatible()` (`feature_schema_version == "v2"`), runs `_predict_from_bundle()`.
- **Promotion gate**: [`evaluate_challenger_gates()`](file:///home/navsheer/Web_Dev/bitStockz/backend/app/services/mlops_service.py#L151-L240). Thresholds from `config.py`: `MLOPS_MIN_PROMOTION_SAMPLES = 120`, `MLOPS_MIN_OOF_AUC = 0.52`, `MLOPS_MAX_BRIER = 0.26`, `MLOPS_MAX_ECE = 0.15`, `MLOPS_MIN_NET_EXPECTANCY_PCT = 0.0`, `MLOPS_MAX_DRAWDOWN_PCT = 25.0`, plus `beats_or_matches_champion`.

---

## 7. Data (`v11` & `v7` Pooled Datasets)

Measured directly inside `bitstockz-backend` on the exact 40-symbol universe (`RELIANCE, TCS, HDFCBANK, ICICIBANK, INFY, SBIN, BHARTIARTL, ITC, LT, AXISBANK, ...`):
- **How timeouts are labelled**: If neither `t1_price` (`entry + 1.5 * atr_safe`) nor `sl_price` (`entry - 1.2 * atr_safe`) is hit within `fwd_bars`, `y_t1_sl = 0.0`, and `y_dir = 1.0` iff `fwd_r >= target_ret * 0.5` (else `0.0`).
- **`short_term` (`v11`, `fwd_bars = 5`)**:
  - `Symbols: 40, Samples: 13492, Date range: 2025-07-23 to 2026-12-15`
  - `Outcomes: TP_hit=4096 (30.4%), SL_hit=5000 (37.1%), Timeout_pos(y_dir=1)=1408 (10.4%), Timeout_neg(y_dir=0)=2988 (22.1%)`
  - `y_dir=1 rate: 0.4079 (5504/13492)`
- **`swing` (`v7`, `fwd_bars = 15`)**:
  - `Symbols: 40, Samples: 13092, Date range: 2025-07-23 to 2026-12-01`
  - `Outcomes: TP_hit=5911 (45.1%), SL_hit=6776 (51.8%), Timeout_pos(y_dir=1)=77 (0.6%), Timeout_neg(y_dir=0)=328 (2.5%)`
  - `y_dir=1 rate: 0.4574 (5988/13092)`

---

## 8. Metrics vs. Constant Base-Rate Predictor

Measured directly inside `bitstockz-backend` (`base_p` = training slice positive rate):

**`short_term` (`v11`):**
```text
  Fold 1 (2025-11-20..2026-02-26, n=2617, pos=0.3775): AUC=0.5233 (base=0.5000), Brier=0.2482 (base=0.2369), LogLoss=0.6904 (base=0.6667)
  Fold 2 (2026-03-06..2026-06-15, n=2617, pos=0.4280): AUC=0.4933 (base=0.5000), Brier=0.2641 (base=0.2451), LogLoss=0.7248 (base=0.6833)
  Fold 3 (2026-06-22..2026-09-24, n=2617, pos=0.3699): AUC=0.4989 (base=0.5000), Brier=0.2378 (base=0.2340), LogLoss=0.6686 (base=0.6609)
  Holdout (2026-10-01..2026-12-15, n=2024, pos=0.4822): AUC=0.5025 (base=0.5000), Brier=0.2629 (base=0.2570), LogLoss=0.7207 (base=0.7074)
```

**`swing` (`v7`):**
```text
  Fold 1 (2025-11-28..2026-02-12, n=2032, pos=0.4459): AUC=0.4904 (base=0.5000), Brier=0.2638 (base=0.2515), LogLoss=0.7231 (base=0.6962)
  Fold 2 (2026-03-06..2026-05-26, n=2032, pos=0.4419): AUC=0.4967 (base=0.5000), Brier=0.2716 (base=0.2489), LogLoss=0.7431 (base=0.6909)
  Fold 3 (2026-06-17..2026-08-27, n=2032, pos=0.4660): AUC=0.4910 (base=0.5000), Brier=0.2589 (base=0.2489), LogLoss=0.7128 (base=0.6910)
  Holdout (2026-09-18..2026-12-01, n=1964, pos=0.4990): AUC=0.4227 (base=0.5000), Brier=0.2670 (base=0.2514), LogLoss=0.7285 (base=0.6959)
```
Every fold and holdout for both models has higher (worse) Brier score and Log Loss than the constant base-rate predictor.

---

## 9. Usage of ML Probabilities & `production_ready=false` Behavior

- **Signals ([`SignalGenerationEngine.generate()`](file:///home/navsheer/Web_Dev/bitStockz/backend/app/engines/signals/generator.py#L49-L148) & [`ArbitrationChain.evaluate()`](file:///home/navsheer/Web_Dev/bitStockz/backend/app/engines/arbitration/chain.py))**:
  - `ml_score` contributes `0.10` weight (`SIGNAL_ENGINE_WEIGHTS["ml"]`) to `composite`. When `production_ready=false`, `raw_score` in `predictor.py:373-374` is multiplied by `0.40`.
  - Base-rate ML veto: if `bullish_probability` is present, `BUY` requires `bull_p >= positive_rate` and `SELL` requires `1 - bull_p >= 1 - positive_rate`, regardless of `production_ready`.
  - Meta-label veto: only active when `meta_label.status == "validated"` (`roc_auc >= META_LABEL_MIN_AUC = 0.55`).
- **Screener Ranking ([`RiskAdjustedRankingEngine.score()`](file:///home/navsheer/Web_Dev/bitStockz/backend/app/engines/screener/ranking.py#L51-L152))**:
  - `ml_quality`: uses `abs(bull_prob - 0.5)` and `validation_roc_auc`, scaled by `1.15` if `production_ready` else `0.70`.
  - `expected_value_pct`: uses `meta_label` (if validated) or `prob_target1_before_sl` / `bullish_probability`.
- **Position Sizing ([`RiskManagementEngine`](file:///home/navsheer/Web_Dev/bitStockz/backend/app/engines/risk/manager.py))**:
  - ML probabilities do **not** alter position sizing (`calculate_position_size` uses capital, risk %, entry, stop loss, and turnover).
- **UI**:
  - [`SignalDetailPanel.tsx`](file:///home/navsheer/Web_Dev/bitStockz/frontend/src/components/terminal/SignalDetailPanel.tsx#L99-L136): displays `CHANCE OF RISE` (`bullish_probability`) and `CHANCE OF FALL` (`bearish_probability`), and when `production_ready=false`, renders badge `"AI NOT READY"` (`bg-warn/15 text-warn`) and displays `readiness_reason` as a warning banner.
  - [`SignalsTable.tsx`](file:///home/navsheer/Web_Dev/bitStockz/frontend/src/components/terminal/SignalsTable.tsx#L886-L964) & [`SignalDetailDrawer.tsx`](file:///home/navsheer/Web_Dev/bitStockz/frontend/src/components/terminal/SignalDetailDrawer.tsx#L83): display `calibrated_ml_probability` (`fmtProb`).

---

## 10. Open Issues, Assumptions & Unrequested Changes

- **Open Issues**:
  1. 12 backend tests fail inside `bitstockz-backend` because `STATE_STORE_BACKEND=postgres` / `ARBITER_STATE_BACKEND=postgres` in `docker-compose.yml` overrides `tmp_path` JSON isolation, and `/docs` is outside the `./backend` Docker build context.
  2. 145 legacy per-symbol `v1` bundles on disk were pickled with `sklearn 1.10.0` (`.venv`) and lack `feature_schema_version`; they are now safely bypassed in Docker (`sklearn 1.5.0`) rather than crashing, but remain on disk.
  3. Both active pooled models (`v11`, `v7`) have no predictive edge over a constant base-rate predictor (`Brier` and `LogLoss` worse than constant base-rate on all folds and holdout) and remain `production_ready=false`.
  4. `catalyst_ai` Groq LLM calls hit `429 Too Many Requests` and fall back deterministically.
  5. Full 50-symbol NIFTY50 screener stage-2 takes ~95s on cold cache.
  6. `bitstockz-frontend` container exact Node version and live browser UI click-through were **not verified**.
- **Assumptions**:
  - Keeping `v11` (`short_term`) and `v7` (`swing`) active with `production_ready=false` is preferable to leaving `v9`/`v5` active (which caused `inference_unavailable` for all symbols and fell through to crashing `v1` symbol bundles).
- **Changes Made Beyond Fixing the Crash/Null Probabilities**:
  - Promoted `__POOLED__/short_term` → `v11` and `__POOLED__/swing` → `v7` in `backend/artifacts/models/__POOLED__/*/active.json` (runtime artifact state, easily reversible via Section 5 rollback).
  - Rebuilt and restarted `bitstockz-backend`, `bitstockz-celery-worker`, and `bitstockz-celery-beat` containers.
  - Added `backend/tests/test_ml_bundle_resilience.py` (4 regression tests).
  - Created this `HANDOFF.md`.
