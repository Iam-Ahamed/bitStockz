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
