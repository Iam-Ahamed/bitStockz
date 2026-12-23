"""Tests for 5 Tabular Models, 6 PyTorch Sequence Nets, Ensemble, AI Indicators & MLflow Manager."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.engines.ml.features import FEATURE_COLUMNS, FeatureEngineer
from app.engines.ml.model_manager import ModelManager
from app.engines.ml.models_sequence import SEQUENCE_ARCHITECTURES, SequenceModelRunner
from app.engines.ml.predictor import MLPredictionEngine
from app.engines.smc.smart_money import SmartMoneyConceptsEngine
from app.engines.technical.indicators import TechnicalAnalysisEngine


def _make_long_ohlcv(periods: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    idx = pd.date_range("2025-06-01", periods=periods, freq="B", tz="UTC")
    rets = rng.normal(loc=0.0012, scale=0.012, size=periods)
    closes = 1000.0 * np.cumprod(1.0 + rets)
    opens = closes * (1.0 + rng.normal(0.0, 0.003, size=periods))
    highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.005, 0.003, size=periods)))
    lows = np.minimum(opens, closes) * (1.0 - np.abs(rng.normal(0.005, 0.003, size=periods)))
    vols = rng.integers(800_000, 3_500_000, size=periods)
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols},
        index=idx,
    )


def test_six_pytorch_sequence_architectures_forward_and_gate() -> None:
    torch = pytest.importorskip("torch")
    x = torch.randn(4, 20, len(FEATURE_COLUMNS))
    for arch_name, cls in SEQUENCE_ARCHITECTURES.items():
        net = cls(input_dim=len(FEATURE_COLUMNS))
        out = net(x)
        assert out.shape == (4,), f"{arch_name} output shape mismatch"

    runner = SequenceModelRunner()
    gated = runner.evaluate_if_ready(
        X=np.random.randn(100, len(FEATURE_COLUMNS)).astype(np.float32),
        y=np.random.randint(0, 2, size=100).astype(np.float32),
        tabular_auc=0.60,
    )
    assert gated["status"] == "gated_insufficient_data"


def test_ensemble_outputs_metrics_ai_indicators_and_readiness() -> None:
    df = _make_long_ohlcv(240)
    tech_eng = TechnicalAnalysisEngine()
    enriched = tech_eng.compute_dataframe(df, benchmark_df=df)
    technical = tech_eng.summarize(enriched)
    smc = SmartMoneyConceptsEngine().analyze(enriched)

    pred = MLPredictionEngine().predict_next(
        enriched_df=enriched,
        horizon="short_term",
        technical=technical,
        smc=smc,
    )

    assert len(pred["per_model_metrics"]) == 5
    for model_name in ("xgboost", "lightgbm", "catboost", "random_forest", "logistic_regression"):
        assert model_name in pred["per_model_metrics"]
        assert "roc_auc" in pred["per_model_metrics"][model_name]

    assert 0.0 < pred["bullish_probability"] < 1.0
    assert abs((pred["bullish_probability"] + pred["bearish_probability"]) - 1.0) < 1e-3
    assert 0.0 < pred["prob_target1_before_sl"] < 1.0
    assert set(pred["expected_return_distribution"].keys()) >= {"mean_pct", "p10_pct", "p50_pct", "p90_pct", "std_pct"}
    assert "institutional_accumulation_proxy" in pred["ai_indicators"]
    assert "not confirmed institutional" in pred["ai_indicators"]["institutional_accumulation_proxy"]["disclaimer"]
    assert isinstance(pred["production_ready"], bool)
    assert pred["readiness_reason"]


def test_mlflow_model_manager_versioning_rollback_and_drift(tmp_path: Path) -> None:
    df = _make_long_ohlcv(200)
    enriched = TechnicalAnalysisEngine().compute_dataframe(df)
    pred = MLPredictionEngine().predict_next(enriched, horizon="short_term")

    manager = ModelManager(artifacts_root=tmp_path)
    v1 = manager.save_and_track(
        symbol="RELIANCE",
        horizon="short_term",
        model_bundle=pred["fitted_bundle"],
        metrics={"validation_accuracy": 0.55, "validation_roc_auc": 0.56, "brier_score": 0.24},
        feature_importance=pred["shap_drivers"],
        baseline_features=pred["feature_matrix"],
        params={"test": 1},
        production_ready=True,
    )
    v2 = manager.save_and_track(
        symbol="RELIANCE",
        horizon="short_term",
        model_bundle=pred["fitted_bundle"],
        metrics={"validation_accuracy": 0.57, "validation_roc_auc": 0.58, "brier_score": 0.23},
        feature_importance=pred["shap_drivers"],
        baseline_features=pred["feature_matrix"],
        params={"test": 2},
        production_ready=True,
    )
    assert v1["version"] == "v1"
    assert v1["mlflow_run_id"] is not None
    assert v2["version"] == "v2"
    assert v2["mlflow_run_id"] is not None

    listing = manager.list_versions("RELIANCE", "short_term")
    assert listing["active_version"] == "v2"
    assert len(listing["versions"]) == 2

    rb = manager.rollback_to_version("RELIANCE", "short_term", "v1")
    assert rb["rolled_back_to"] == "v1"
    assert manager.list_versions("RELIANCE", "short_term")["active_version"] == "v1"

    loaded = manager.load_active_bundle("RELIANCE", "short_term")
    assert loaded is not None and "models" in loaded

    drift = manager.check_drift("RELIANCE", "short_term", pred["feature_matrix"].tail(30))
    assert "max_psi" in drift
