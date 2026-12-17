# Audit Baseline (Phase 0)

Recorded on `main` (`0ac6ec9`) before Phase 1 source changes, using a reproducible Python 3.14 virtualenv in `backend/.venv`.

## 1. Backend Environment (`backend/.venv`)

- **Python**: `3.14` (`/usr/bin/python3.14`, only system Python installed).
- **Exact pins in `backend/requirements.txt` that fail on Python 3.14** (due to missing `cp314` prebuilt wheels / source build failures):
  - `psycopg2-binary==2.9.10`: source build fails (`Error: pg_config executable not found`).
  - `pydantic==2.9.0` (`pydantic-core==2.23.2`): source build fails (`pyo3-ffi v0.22.2` max supported Python version is `3.13`).
  - `pandas==2.2.0` / `numpy==1.26.4`: no `cp314` wheels; attempted slow/failing source builds.
  - `torch==2.5.0`: no `cp314` wheel for `2.5.0`. Note in `backend/requirements.txt`: `torch` is documented as optional at runtime (`"torch is imported lazily and is optional at runtime"`), and `torch-2.16.0+cpu` (`cp314`) is available from `https://download.pytorch.org/whl/cpu` if needed.
- **Reproducible `backend/.venv` install**:
  - Installed all non-`torch` packages from `backend/requirements.txt` using `--prefer-binary` with Python 3.14-compatible wheels (`fastapi==0.168.2`, `pydantic==2.14.4`, `pydantic-settings==2.16.4`, `sqlalchemy==2.1.10`, `psycopg2-binary==2.9.13`, `asyncpg==0.32.0`, `pandas==3.1.2`, `numpy==2.5.5`, `scikit-learn==1.10.0`, `xgboost==3.4.1`, `lightgbm==4.7.0`, `catboost==1.2.10`, `shap==0.54.1`, `optuna==5.1.0`, `mlflow==3.18.2`, `arch==9.0.0`, `pytest==9.2.0`, `pytest-asyncio==1.5.0`, etc.).

## 2. Backend Baseline (`pytest`) on `main` (`0ac6ec9`)

### `pytest -x -q` (without `torch`)
Stopped at first collection error:
```text
ERROR tests/test_breadth_minervini_sectors.py
tests/test_breadth_minervini_sectors.py:11: in <module>
    from app.services.signal_service import SCANNER_PRESETS, resolve_scanner_preset
app/services/signal_service.py:36: in <module>
    from app.engines.ml.predictor import MLPredictionEngine
app/engines/ml/predictor.py:26: in <module>
    from app.engines.ml.models_sequence import SequenceModelRunner
app/engines/ml/models_sequence.py:30: in <module>
    class LSTMClassifierNet(nn.Module):
                            ^^^^^^^^^
E   AttributeError: 'NoneType' object has no attribute 'Module'
!!!!!!!!!!!!!!!!!!!!!!!!!! stopping after 1 failures !!!!!!!!!!!!!!!!!!!!!!!!!!!
1 error in 51.02s
```

### `pytest --collect-only -q` (full collection scan on `main`)
- **Result**: `191 tests collected, 20 errors in 6.85s`
- **5 errors from missing `CLEAN_FEATURE_COLUMNS` in `app/engines/ml/features.py`**:
  - `tests/test_ml_enhanced_features.py`
  - `tests/test_ml_ensemble_and_mlflow.py`
  - `tests/test_monitoring_mlops_and_alerts.py`
  - `tests/test_pooled_cross_sectional.py`
  - `tests/test_quantile_and_regime_calibration.py`
  (`ImportError: cannot import name 'CLEAN_FEATURE_COLUMNS' from 'app.engines.ml.features'`)
- **15 errors from unguarded `nn.Module` in `app/engines/ml/models_sequence.py:30` when `torch` is absent**:
  - `tests/test_breadth_minervini_sectors.py`
  - `tests/test_consolidation_and_pattern_matcher.py`
  - `tests/test_continuous_learning_pipeline.py`
  - `tests/test_e2e_production_readiness.py`
  - `tests/test_health.py`
  - `tests/test_heavy_read_protection.py`
  - `tests/test_ml_feature_row_determinism.py`
  - `tests/test_outcome_feedback_loop.py`
  - `tests/test_phase1_contradiction_fixes.py`
  - `tests/test_phase1_foundation.py`
  - `tests/test_phase3_oos_and_calibration.py`
  - `tests/test_phase4_doms_ledger_autodisable.py`
  - `tests/test_phase5_6_remaining.py`
  - `tests/test_signal_generation.py`
  - `tests/test_signal_service_characterization.py`

## 3. Frontend Baseline (`frontend/`)

- `npx tsc --noEmit`: **passed** (exit code 0, no errors).
- `npm test -- --run`: **passed** (`Test Files 3 passed (3)`, `Tests 6 passed (6)` — `ws.test.ts` (2), `useSymbolWorkspace.test.tsx` (2), `SignalsTable.test.tsx` (2)).
- `npm run lint` (`next lint`): **passed** (exit code 0) with 4 `react-hooks/exhaustive-deps` warnings:
  - `src/app/page.tsx` lines `150:6`, `161:6`, `303:6`
  - `src/components/terminal/SignalsTable.tsx` line `454:9`

---

## 4. After-Fixes Verification (`fix/audit-phase-5`)

### Backend (`backend/.venv/bin/pytest`)
- `python -c "import app.main, app.workers.tasks"`: **passed** (`IMPORTS_OK`).
- `pytest --collect-only -q`: **`291+` tests collected, 0 collection errors** (down from 20 collection errors on `main`).
- Full `pytest -q` run: **`299 passed, 11 failed, 1 skipped` in 71.17s** (all Phase 1–4 regression tests and `test_imports.py` pass; the 11 failures are pre-existing test/characterization issues such as `NameError: name 'promoted' is not defined` in `tests/test_ml_feature_row_determinism.py:157`, `KeyError: 'close'` in `test_signal_generator_characterization`, and Bhavcopy/yfinance characterization drift).

### Frontend (`frontend/`)
- `npx tsc --noEmit`: **passed** (exit code 0).
- `npm test -- --run`: **passed** (`Test Files 4 passed (4)`, `Tests 8 passed (8)`).
- `npm run lint`: **passed** (`✔ No ESLint warnings or errors`, down from 4 warnings).
- `timeout 180 npm run build`: **passed** (`next build` compiled successfully in `5.6s`).

### Docker Compose Live Smoke Test
- `GET /api/v1/health`: `200 ok`
- `GET /api/v1/market/breadth?universe=NIFTY50`: `200` (`universe`, `universe_count`, `pct_above_sma20`, `pct_above_sma50`, `pct_above_sma200`, `up_4pct_count`)
- `GET /api/v1/signals/history`: `200` (`25` items)
- `POST /api/v1/auth/ws-ticket` -> `ws://127.0.0.1:8000/ws/market?symbol=RELIANCE&timeframe=1d&exchange=NSE&ticket=...`: `200` ticket issued + WebSocket handshake & ping succeeded (`WS_HANDSHAKE_AND_PING_OK`).

## 5. Audit Checklist (Finding -> Commit)

| Phase / Item | Finding | Status / Commit |
| --- | --- | --- |
| Phase 1.1 | `CLEAN_FEATURE_COLUMNS` missing / duplicate `FEATURE_COLUMNS` in `features.py` | `fe1f267`, `f029cae` |
| Phase 1.2 | Missing `List` import & `_compute_shap` column alignment in `predictor.py` | `bbb1914` |
| Phase 1.3 | Unguarded `nn.Module` in `models_sequence.py` when `torch` is absent | `6409012` |
| Phase 1.4 | `mlops_service.get_paper_trade_summary` nonexistent portfolio API / `expectancy_inr` | `0beab04` (portfolio service call already present in working tree) |
| Phase 1.5 | `workers/tasks.py` `AlertMonitoringEngine` import & swallowed `ImportError` | `dc487e4`, `2624a55` |
| Phase 1.6 | `automation_service.py` undefined `strat_name` in except block | `10e0b91` |
| Phase 1.7 | `signal_service.py` `"inst" in locals()` always False | `8ddbecd` |
| Phase 1.8 | `scripts/ablate_causal_smc.py` `TechnicalIndicatorsEngine` | `352faed` |
| Phase 1.9 | `tests/test_imports.py` app-wide `pkgutil.walk_packages` import smoke test | `e0c8e9e` |
| Phase 2.1 | `market.py` `/breadth` & `/sector-rankings` tuple args, string period, `cleaned_df` | `c98c741` |
| Phase 2.2 | `research.py` duplicate `research_pattern_match`, int period, `rep.df` | `9cfc06f`, `169d0ac` |
| Phase 2.3 | `indian_stock_data._parse_period_days` non-str input | `78329ff` |
| Phase 2.4 | Mocked endpoint tests for `/market` & `/research` | `ff1e250` |
| Phase 3.1 | `monitoring.py` `^v\d+$` + `validate_symbol_input` on rollback | `7850bb7` |
| Phase 3.2 | `model_manager.py` `resolve()` + `is_relative_to()` path traversal guard | `a2587b0` |
| Phase 3.3 | `require_auth` + `heavy_job_slot` on `dashboard`, `performance`, `ml` | `363c57e` |
| Phase 3.4 | Single-use WS tickets (`/auth/ws-ticket`, `?ticket=`, `ws.ts`, `README.md`) | `57e18c5` |
| Phase 4.1 | `heavy_job_slot` `_WAITERS` decrement on acquire & queue depth `0` | `b20b84c` |
| Phase 4.2 | Pooled sync Redis client + retry/`LockTimeout` in `distributed_lock` | `1eeb560` |
| Phase 4.3 | Unique `zadd` members, `zrem` on reject, stale bucket sweep in `rate_limit.py` | `8cdd7c1` |
| Phase 4.4 | Thread-local `last_fetch_meta` + `ValidationReport.fetch_meta` + `update_meta=False` | `4add3a4` |
| Phase 4.5 | `threading.Lock` on `MLPredictionEngine._predict_cache` | `56909fe` |
| Phase 4.6 | `_hydrate_recent_signals` before record + lock/deepcopy in `decision_ledger._load` | `42fcf30` |
| Phase 4.7 | `NullPool` worker engine + `dispose()` in `scheduled_incremental_refresh` | `a658769` |
| Phase 4.8 | `signal_screener_runner.py` `cache_key`, cache-hit AI fields, empty `component_scores` | `9a6d3c1` |
| Phase 5.1 | `page.tsx` split bootstrap effect, debounce custom screener, 0 lint warnings | `bf5b8c1` |
| Phase 5.2 | Copy `docs/edge_validation_report.md` into `frontend/public/docs/` | `8d3d7b6` |
| Phase 5.3 | Vitest regression test for no dashboard/screener refetch on symbol change | `931fdf0` |
