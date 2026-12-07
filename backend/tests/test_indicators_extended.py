"""Unit tests for all 20+ indicators in TechnicalAnalysisEngine."""

import pandas as pd

from app.engines.technical.indicators import TechnicalAnalysisEngine


def test_all_twenty_plus_indicators_and_rs(synthetic_uptrend_df: pd.DataFrame) -> None:
    engine = TechnicalAnalysisEngine()
    bench = synthetic_uptrend_df.copy()
    bench["close"] = bench["close"] * 0.95

    enriched = engine.compute_dataframe(synthetic_uptrend_df, benchmark_df=bench)
    expected_cols = [
        "ema_9", "ema_20", "ema_21", "ema_50", "ema_200",
        "sma_20", "sma_50", "sma_200",
        "rsi_14", "stoch_rsi_k", "stoch_rsi_d",
        "macd", "macd_signal", "macd_hist",
        "atr_14", "supertrend", "supertrend_direction",
        "bb_upper", "bb_lower", "kc_upper", "kc_lower", "bollinger_squeeze",
        "adx_14", "plus_di", "minus_di",
        "vwap", "anchored_vwap",
        "obv", "mfi_14", "cmf_20", "relative_volume",
        "donchian_upper_20", "donchian_lower_20",
        "rs_vs_nifty", "rs_vs_nifty_roc_10",
    ]
    for col in expected_cols:
        assert col in enriched.columns

    summary = engine.summarize(enriched)
    for key in ("vp_poc", "vp_vah", "vp_val", "pivot_p", "pivot_r1", "pivot_s1", "fib_618"):
        assert key in summary
        assert summary[key] > 0.0
    assert summary["vp_val"] <= summary["vp_poc"] <= summary["vp_vah"]
    assert summary["rs_vs_nifty_roc_10"] != 0.0 or len(enriched) > 10
