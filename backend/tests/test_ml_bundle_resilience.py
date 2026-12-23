"""Regression tests for ML bundle loading resilience, NaN/Inf guards, and probability output."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd

from app.engines.ml.features import FEATURE_COLUMNS, FEATURE_SCHEMA_VERSION
from app.engines.ml.model_manager import ModelManager
from app.engines.ml.predictor import MLPredictionEngine


class _DummyProbModel:
    def __init__(self, prob: float) -> None:
        self.prob = prob

    def predict_proba(self, X):  # noqa: N803
        n = len(X)
        return np.tile(np.array([[1.0 - self.prob, self.prob]], dtype=float), (n, 1))


class _NaNProbModel:
    def predict_proba(self, X):  # noqa: N803
        n = len(X)
        return np.full((n, 2), np.nan, dtype=float)


def test_model_manager_handles_corrupt_or_incompatible_pickle(tmp_path: Path) -> None:
    mm = ModelManager(artifacts_root=tmp_path)
    base_dir = mm._model_dir("TCS", "short_term")
    ver_dir = base_dir / "v1"
    ver_dir.mkdir(parents=True, exist_ok=True)
    (ver_dir / "ensemble_bundle.joblib").write_bytes(b"not a valid joblib pickle")
    (base_dir / "active.json").write_text('{"active_version": "v1"}', encoding="utf-8")

    bundle, meta = mm.load_active_bundle_with_meta("TCS", "short_term")
    assert bundle is None
    assert meta is None


def test_model_manager_handles_corrupt_active_json(tmp_path: Path) -> None:
    mm = ModelManager(artifacts_root=tmp_path)
    base_dir = mm._model_dir("INFY", "short_term")
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "active.json").write_text("{corrupt json", encoding="utf-8")

    bundle, meta = mm.load_active_bundle_with_meta("INFY", "short_term")
    assert bundle is None
    assert meta is None


def test_predict_from_bundle_sanitizes_inf_nan_and_computes_probabilities(tmp_path: Path) -> None:
    mm = ModelManager(artifacts_root=tmp_path)
    engine = MLPredictionEngine(model_manager=mm)
    cols = FEATURE_COLUMNS[:10]
    bundle = {
        "models": {
            "xgb_stub": _DummyProbModel(0.62),
            "nan_stub": _NaNProbModel(),
        },
        "weights": {"xgb_stub": 0.5, "nan_stub": 0.5},
        "feature_columns": cols,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "positive_rate": 0.35,
        "production_ready": True,
        "metrics": {"validation_accuracy": 0.58, "validation_roc_auc": 0.56, "brier_score": 0.22},
    }
    row = {c: 0.1 for c in cols}
    row[cols[0]] = np.inf
    row[cols[1]] = np.nan
    X_latest = pd.DataFrame([row])

    out = engine._predict_from_bundle(
        symbol="RELIANCE",
        horizon="short_term",
        bundle=bundle,
        X_latest=X_latest,
        reg={"regime": "WEAK_BULLISH_TREND"},
        technical={"rsi_14": 55.0, "adx_14": 22.0, "relative_volume": 1.1},
        smc={},
        strategy_quality_score=60.0,
        fast_screener_mode=True,
        model_scope="pooled",
        bundle_meta={"active_version": "v11", "production_ready": True, "metrics": bundle["metrics"]},
    )
    assert out is not None
    assert out["bullish_probability"] == 0.62
    assert out["bearish_probability"] == 0.38
    assert np.isfinite(out["bullish_probability"])
    assert np.isfinite(out["bearish_probability"])


def test_predict_next_rejects_legacy_bundle_without_schema_version(tmp_path: Path) -> None:
    mm = ModelManager(artifacts_root=tmp_path)
    base_dir = mm._model_dir("__POOLED__", "short_term")
    ver_dir = base_dir / "v1"
    ver_dir.mkdir(parents=True, exist_ok=True)
    legacy_bundle = {
        "models": {"xgb_stub": _DummyProbModel(0.6)},
        "weights": {"xgb_stub": 1.0},
        "feature_columns": FEATURE_COLUMNS[:5],
        # Missing feature_schema_version
    }
    joblib.dump(legacy_bundle, ver_dir / "ensemble_bundle.joblib")
    (base_dir / "active.json").write_text('{"active_version": "v1"}', encoding="utf-8")

    engine = MLPredictionEngine(model_manager=mm)
    idx = pd.date_range("2025-01-01", periods=60, freq="B", tz="Asia/Kolkata")
    df = pd.DataFrame(
        {
            "open": np.linspace(100, 110, 60),
            "high": np.linspace(101, 111, 60),
            "low": np.linspace(99, 109, 60),
            "close": np.linspace(100, 110, 60),
            "volume": np.full(60, 100000.0),
        },
        index=idx,
    )
    out = engine.predict_next(
        enriched_df=df,
        horizon="short_term",
        symbol="RELIANCE",
        use_saved_model=True,
        fast_screener_mode=True,
    )
    assert out["status"] == "inference_unavailable"
    assert out["bullish_probability"] is None
    assert out["bearish_probability"] is None
