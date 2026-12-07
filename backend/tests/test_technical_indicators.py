"""Unit tests for TechnicalAnalysisEngine vectorized indicators."""

import pandas as pd

from app.engines.technical.indicators import TechnicalAnalysisEngine


def test_technical_indicators_compute_and_summarize(synthetic_uptrend_df: pd.DataFrame) -> None:
    engine = TechnicalAnalysisEngine()
    enriched = engine.compute_dataframe(synthetic_uptrend_df)

    for col in ("ema_9", "ema_21", "ema_50", "ema_200", "rsi_14", "macd_hist", "atr_14", "adx_14", "vwap"):
        assert col in enriched.columns
        assert enriched[col].notna().all()

    summary = engine.summarize(enriched)
    assert 0.0 <= summary["rsi_14"] <= 100.0
    assert summary["atr_14"] > 0.0
    assert -100.0 <= summary["technical_score"] <= 100.0
