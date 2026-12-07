"""Tests for NSE Trading Calendar, IST MTF Resampler & Data Quality Engine."""

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd

from app.engines.data_ingestion.nse_calendar import NSETradingCalendar
from app.engines.data_ingestion.resampler import MultiTimeframeResampler
from app.engines.data_ingestion.validator import MarketDataValidator

IST = ZoneInfo("Asia/Kolkata")


def test_nse_calendar_holidays_and_sessions() -> None:
    assert NSETradingCalendar.is_trading_day(date(2026, 1, 26)) is False  # Republic Day
    assert NSETradingCalendar.get_session_status(datetime(2026, 1, 26, 10, 30, tzinfo=IST)) == "CLOSED_HOLIDAY"
    assert NSETradingCalendar.get_session_status(datetime(2026, 12, 4, 10, 30, tzinfo=IST)) == "OPEN_LIVE"
    assert NSETradingCalendar.get_session_status(datetime(2026, 12, 5, 10, 30, tzinfo=IST)) == "CLOSED_WEEKEND"


def test_ist_resampler_anchors_to_0915_market_open() -> None:
    # Build 60 one-minute bars starting 09:15 IST on a trading day
    idx = pd.date_range("2026-12-04 09:15:00", periods=60, freq="1min", tz=IST)
    df_1m = pd.DataFrame(
        {
            "open": [100.0 + i * 0.1 for i in range(60)],
            "high": [100.5 + i * 0.1 for i in range(60)],
            "low": [99.5 + i * 0.1 for i in range(60)],
            "close": [100.2 + i * 0.1 for i in range(60)],
            "volume": [1000] * 60,
        },
        index=idx,
    )

    resampler = MultiTimeframeResampler()
    df_3m = resampler.resample(df_1m, "1m", "3m")
    df_15m = resampler.resample(df_1m, "1m", "15m")
    df_1h = resampler.resample(df_1m, "1m", "1h")

    assert len(df_3m) == 20
    assert len(df_15m) == 4
    assert len(df_1h) == 1
    assert df_1h.index[0].hour == 9 and df_1h.index[0].minute == 15
    assert df_1h.iloc[0]["volume"] == 60_000


def test_quality_engine_corporate_action_adjustment_and_stale_gate() -> None:
    idx = pd.date_range("2026-11-01", periods=30, freq="B", tz="UTC")
    df = pd.DataFrame(
        {
            "open": [1000.0] * 30,
            "high": [1010.0] * 30,
            "low": [990.0] * 30,
            "close": [1005.0] * 30,
            "volume": [100_000] * 30,
        },
        index=idx,
    )
    # Introduce 1 duplicate timestamp & 1 abnormal volume spike
    dup_df = pd.concat([df, df.iloc[[-1]]])
    dup_df.iloc[10, dup_df.columns.get_loc("volume")] = 5_000_000

    validator = MarketDataValidator()
    # Evaluate as of 2026-12-20 so November bars are stale
    report = validator.validate(
        dup_df,
        min_bars=20,
        timeframe="1d",
        now=datetime(2026, 12, 20, 12, 0, tzinfo=IST),
        enforce_freshness=True,
    )
    assert report.passed is True
    assert report.duplicate_rows_removed == 1
    assert report.abnormal_volume_bars >= 1
    assert report.is_stale is True
    assert report.allow_signal_generation is False  # Blocks signal generation on stale data

    # Test 1:5 split adjustment prior to 2026-11-16
    adjusted = validator.apply_corporate_actions(
        df,
        [{"action_type": "SPLIT", "ex_date": "2026-11-16", "ratio_numerator": 5.0, "ratio_denominator": 1.0}],
    )
    assert round(float(adjusted.iloc[0]["close"]), 2) == 201.0
    assert int(adjusted.iloc[0]["volume"]) == 500_000
