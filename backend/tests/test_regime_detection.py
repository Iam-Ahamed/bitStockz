"""Tests for Quantitative Market Regime Detection (HMM, GMM, Change Points, Kalman, GARCH)."""

import numpy as np
import pandas as pd

from app.engines.market_intelligence.regime_models import (
    ALL_EIGHT_REGIMES,
    QuantitativeRegimeDetector,
)
from app.engines.technical.indicators import TechnicalAnalysisEngine


def test_regime_detector_runs_hmm_gmm_kalman_garch_changepoint(synthetic_uptrend_df: pd.DataFrame) -> None:
    enriched = TechnicalAnalysisEngine().compute_dataframe(synthetic_uptrend_df)
    detector = QuantitativeRegimeDetector()
    res = detector.detect(enriched)

    assert res["regime"] in ALL_EIGHT_REGIMES
    assert "garch_1d_ann_vol_pct" in res["garch_forecast"]
    assert "kalman_slope_pct" in res["kalman"]
    assert "hmm_regime_label" in res["hmm_gmm"]
    assert "gmm_cluster" in res["hmm_gmm"]
    assert "changepoint_count" in res["changepoints"]


def test_regime_detector_detects_unusual_shock() -> None:
    rng = np.random.default_rng(7)
    idx = pd.date_range("2026-01-01", periods=90, freq="B", tz="UTC")
    closes = 1000.0 + np.cumsum(rng.normal(0.5, 4.0, size=90))
    # Inject extreme structural jump at end
    closes[-1] = closes[-2] * 1.18
    df = pd.DataFrame(
        {
            "open": closes * 0.995,
            "high": closes * 1.01,
            "low": closes * 0.99,
            "close": closes,
            "volume": [1_000_000] * 90,
        },
        index=idx,
    )
    enriched = TechnicalAnalysisEngine().compute_dataframe(df)
    res = QuantitativeRegimeDetector().detect(enriched)
    assert res["regime"] in ALL_EIGHT_REGIMES
    assert abs(res["kalman"]["kalman_innovation_z"]) > 2.5
