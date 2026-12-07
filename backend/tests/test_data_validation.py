"""Unit tests for MarketDataValidator OHLCV integrity rules."""

import pandas as pd

from app.engines.data_ingestion.validator import MarketDataValidator


def test_validator_drops_inconsistent_bars(synthetic_uptrend_df: pd.DataFrame) -> None:
    df = synthetic_uptrend_df.copy()
    # Corrupt bar 5 so high < close
    df.iloc[5, df.columns.get_loc("high")] = df.iloc[5]["low"] - 10.0
    # Corrupt bar 10 with negative volume
    df.iloc[10, df.columns.get_loc("volume")] = -100

    validator = MarketDataValidator()
    report = validator.validate(df, min_bars=50)

    assert report.passed is True
    assert report.dropped_rows == 2
    assert len(report.cleaned_df) == len(df) - 2
    assert any("Dropped 2 bars" in w for w in report.warnings)


def test_validator_rejects_empty_dataframe() -> None:
    validator = MarketDataValidator()
    report = validator.validate(pd.DataFrame())
    assert report.passed is False
    assert "Empty OHLCV" in report.warnings[0]
