"""Unit tests for Phase 1 historical data validation, corporate action separation & quality reporting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.engines.data_ingestion.validator import MarketDataValidator


def _make_daily_df(days: int = 300, start: str = "2024-01-01", base_price: float = 100.0) -> pd.DataFrame:
    idx = pd.bdate_range(start=start, periods=days, tz="Asia/Kolkata")
    closes = np.linspace(base_price, base_price * 1.3, days)
    return pd.DataFrame(
        {
            "open": closes * 0.995,
            "high": closes * 1.01,
            "low": closes * 0.99,
            "close": closes,
            "volume": np.full(days, 250_000, dtype="int64"),
        },
        index=idx,
    )


def test_separate_adjusted_and_executable_reconstructs_pre_split_prices() -> None:
    idx = pd.bdate_range("2024-10-23", periods=4, tz="Asia/Kolkata")
    # Split-adjusted raw series (2:1 bonus on 2024-10-25)
    raw = pd.DataFrame(
        {
            "Open": [100.0, 102.0, 104.0, 106.0],
            "High": [103.0, 105.0, 107.0, 108.0],
            "Low": [99.0, 101.0, 103.0, 105.0],
            "Close": [101.0, 103.0, 105.0, 107.0],
            "Volume": [1000, 1100, 2000, 2100],
            "Stock Splits": [0.0, 0.0, 2.0, 0.0],
            "Dividends": [0.0, 0.0, 0.0, 0.0],
        },
        index=idx,
    )
    adj = raw[["Open", "High", "Low", "Close", "Volume"]].copy() * 0.98
    adj["Volume"] = raw["Volume"]

    out = MarketDataValidator.separate_adjusted_and_executable(raw, adj)
    # Analysis close uses adj
    assert np.isclose(out.iloc[0]["close"], 101.0 * 0.98)
    # Pre-split executable close is reconstructed to ~202.0 and ~206.0; post-split stays ~105.0
    assert np.isclose(out.iloc[0]["exec_close"], 202.0)
    assert np.isclose(out.iloc[1]["exec_close"], 206.0)
    assert np.isclose(out.iloc[2]["exec_close"], 105.0)
    assert np.isclose(out.iloc[3]["exec_close"], 107.0)


def test_assess_instrument_quality_detects_clean_and_defective_series() -> None:
    validator = MarketDataValidator()
    clean_df = _make_daily_df(days=300)
    clean_rec = validator.assess_instrument_quality("RELIANCE", clean_df, min_bars=250)
    assert clean_rec["quality_status"] == "PASS"
    assert clean_rec["observations"] == 300
    assert clean_rec["duplicate_records"] == 0
    assert clean_rec["unadjusted_jump_flags"] == []

    # Inject duplicate row, invalid OHLC on one bar, and a -55% unadjusted split jump
    bad_df = clean_df.copy()
    for col in ("open", "high", "low", "close"):
        bad_df.iloc[100:, bad_df.columns.get_loc(col)] *= 0.45
    bad_df.iloc[10, bad_df.columns.get_loc("high")] = bad_df.iloc[10]["low"] - 1.0  # invalid OHLC
    bad_df = pd.concat([bad_df, bad_df.iloc[[5]]])  # duplicate timestamp

    bad_rec = validator.assess_instrument_quality("BADSYM", bad_df, min_bars=250)
    assert bad_rec["quality_status"] == "WARN"
    assert bad_rec["duplicate_records"] == 1
    assert bad_rec["dropped_invalid_ohlc"] == 2
    assert len(bad_rec["unadjusted_jump_flags"]) >= 1
