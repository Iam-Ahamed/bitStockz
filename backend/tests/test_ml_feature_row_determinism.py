"""The same bar must always give the same ML probability.

The live regime detector flipped between UNUSUAL_MARKET_CONDITIONS and SIDEWAYS_MARKET
within minutes, and its code was written into the last feature row, so INDIGO returned
33.1%, 39.2% and 35.2% for one unchanged bar. The feature row is now built from the bars
only, so a regime change alone can no longer move the probability.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.engines.ml.features import FEATURE_COLUMNS, FEATURE_SCHEMA_VERSION
from app.engines.ml.predictor import MLPredictionEngine


class _RegimeSensitiveModel:
    """Fake estimator whose output depends on the regime_code column only."""

    def __init__(self, prob_scale: float = 0.02) -> None:
        self.prob_scale = prob_scale

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        prob = 0.50 + self.prob_scale * float(X["regime_code"].iloc[0])
        return np.array([[1.0 - prob, prob]])


class _StubModelManager:
    """Returns one promoted bundle for every symbol."""

    def __init__(self, version: str = "v1") -> None:
        self.version = version
        self.bundle = {
            "models": {"xgboost": _RegimeSensitiveModel()},
            "weights": {"xgboost": 1.0},
            "feature_columns": FEATURE_COLUMNS,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "positive_rate": 0.40,
            "t1_clf": None,
            "metrics": {
                "validation_accuracy": 0.58,
                "validation_roc_auc": 0.58,
                "brier_score": 0.22,
                "positive_rate": 0.40,
                "samples": 400,
            },
            "production_ready": True,
        }

    def get_active_version(self, symbol: str, horizon: str) -> str | None:
        if symbol == "__POOLED__":
            return None
        return self.version

    def load_active_bundle_with_meta(self, symbol: str, horizon: str):
        if symbol == "__POOLED__":
            return None, None
        return self.bundle, {
            "active_version": self.version,
            "production_ready": True,
            "metrics": self.bundle["metrics"],
        }


def _enriched_bars(n: int = 260) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    idx = pd.date_range("2025-01-01", periods=n, freq="B", tz="Asia/Kolkata")
    close = 100.0 + np.cumsum(rng.normal(0.05, 0.8, n))
    df = pd.DataFrame(
        {
            "open": close - 0.2,
            "high": close + 0.6,
            "low": close - 0.7,
            "close": close,
            "volume": rng.integers(100_000, 500_000, n).astype(float),
            "ema_9": close * 1.001,
            "ema_20": close * 1.000,
            "ema_21": close * 1.000,
            "ema_50": close * 0.999,
            "ema_200": close * 0.995,
            "vwap": close * 0.9995,
            "rsi_14": np.full(n, 55.0),
            "macd_hist": np.full(n, 0.2),
            "adx_14": np.full(n, 22.0),
            "atr_14": close * 0.02,
            "atr_pct": np.full(n, 2.0),
            "bb_upper": close * 1.03,
            "bb_lower": close * 0.97,
            "relative_volume": np.full(n, 1.1),
            "rs_vs_nifty_roc_10": np.zeros(n),
        },
        index=idx,
    )
    return df


def _predict(engine: MLPredictionEngine, bars: pd.DataFrame, regime: str = "SIDEWAYS_MARKET") -> dict:
    return engine.predict_next(
        enriched_df=bars,
        horizon="short_term",
        technical={"rsi_14": 55.0, "adx_14": 22.0, "relative_volume": 1.1},
        smc={},
        regime_info={"regime": regime, "regime_score": 50.0, "garch_forecast": {}},
        symbol="INDIGO",
        use_saved_model=True,
        fast_screener_mode=True,
    )


def test_same_bar_same_probability_when_live_regime_flips() -> None:
    bars = _enriched_bars()
    unusual = _predict(MLPredictionEngine(model_manager=_StubModelManager()), bars, "UNUSUAL_MARKET_CONDITIONS")
    sideways = _predict(MLPredictionEngine(model_manager=_StubModelManager()), bars, "SIDEWAYS_MARKET")

    assert unusual["inference_source"] == "saved_bundle"
    assert unusual["bullish_probability"] == sideways["bullish_probability"]
    assert unusual["latest_feature_snapshot"] == sideways["latest_feature_snapshot"]


def test_re_promoted_bundle_takes_effect_without_waiting_for_cache() -> None:
    manager = _StubModelManager(version="v1")
    engine = MLPredictionEngine(model_manager=manager)
    bars = _enriched_bars()

    first = _predict(engine, bars)
    cached = _predict(engine, bars)
    assert first["bullish_probability"] == cached["bullish_probability"]
    assert cached["model_version"] == "v1"

    # Re-promote: a stronger model on the same bar must be used on the next call.
    manager.version = "v2"
    manager.bundle["models"]["xgboost"] = _RegimeSensitiveModel(prob_scale=0.05)
    promoted = _predict(engine, bars)

    assert promoted["model_version"] == "v2"


def test_stale_feature_schema_version_bundle_is_rejected() -> None:
    engine = MLPredictionEngine()
    stub = _StubModelManager()
    stale_bundle = dict(stub.bundle, feature_schema_version="v1")
    X_latest = pd.DataFrame([{c: 0.0 for c in FEATURE_COLUMNS}])
    assert (
        engine._predict_from_bundle(
            symbol="RELIANCE",
            horizon="short_term",
            bundle=stale_bundle,
            X_latest=X_latest,
            reg={"regime": "SIDEWAYS_MARKET"},
            technical=None,
            smc=None,
            strategy_quality_score=50.0,
        )
        is None
    )
    assert promoted["bullish_probability"] != first["bullish_probability"]
