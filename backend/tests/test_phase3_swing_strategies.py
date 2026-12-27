"""Phase 3 Unit Tests: Look-Ahead Bias & Causal Signal Verification for the 3 Swing Strategies."""

from __future__ import annotations

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from app.engines.technical.indicators import TechnicalAnalysisEngine
from scripts.run_phase3_swing_validation import (
    build_50dma_pullback_signals,
    build_donchian_signals,
    build_rs_signals,
)

IST = ZoneInfo("Asia/Kolkata")


def _sample_ohlcv(n: int = 260) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = pd.bdate_range("2024-01-01", periods=n, tz=IST)
    closes = np.linspace(100.0, 160.0, n) + np.sin(np.arange(n) * 0.2) * 3.0
    df = pd.DataFrame(
        {
            "open": closes * 0.995,
            "high": closes * 1.01,
            "low": closes * 0.99,
            "close": closes,
            "volume": np.full(n, 400_000, dtype="int64"),
        },
        index=idx,
    )
    bench = df.copy()
    bench["close"] = np.linspace(10000.0, 11000.0, n)
    return df, bench


def test_donchian_excludes_current_bar_from_channel() -> None:
    df, bench = _sample_ohlcv(100)
    # Bar 80 makes a clear new 55-day high above bars 25..79
    df.iloc[80, df.columns.get_loc("high")] = 250.0
    df.iloc[80, df.columns.get_loc("close")] = 245.0
    df.iloc[80, df.columns.get_loc("volume")] = 900_000

    tech = TechnicalAnalysisEngine()
    enr = tech.compute_dataframe(df, benchmark_df=bench)
    sigs20 = build_donchian_signals(enr, {"lookback": 20, "rel_vol_min": 1.2})
    sigs55 = build_donchian_signals(enr, {"lookback": 55, "rel_vol_min": 1.2})

    assert int(sigs20.iloc[80]) == 1
    assert int(sigs55.iloc[80]) == 1


def test_all_three_strategies_have_zero_future_leakage() -> None:
    df, bench = _sample_ohlcv(260)
    tech = TechnicalAnalysisEngine()
    enr_full = tech.compute_dataframe(df, benchmark_df=bench)

    # Truncate at bar 220 and compare signals on [0..220]
    enr_trunc = tech.compute_dataframe(df.iloc[:221], benchmark_df=bench.iloc[:221])

    for builder, params in (
        (build_rs_signals, {"rs_20_min": 2.0, "rel_vol_min": 1.0}),
        (build_50dma_pullback_signals, {"band_pct": 0.02, "rel_vol_min": 1.0}),
        (build_donchian_signals, {"lookback": 20, "rel_vol_min": 1.0}),
        (build_donchian_signals, {"lookback": 55, "rel_vol_min": 1.0}),
    ):
        s_full = builder(enr_full, params).iloc[:221]
        s_trunc = builder(enr_trunc, params)
        assert (s_full == s_trunc).all()
