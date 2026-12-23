"""Tests ensuring UNAVAILABLE market data is treated as stale and never generates signals."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from app.engines.analysis.snapshot import build_analysis_snapshot
from app.engines.data_ingestion.indian_stock_data import IndianStockDataEngine
from app.engines.data_ingestion.providers.base import FreshnessStatus, ProviderFetchResult
from app.engines.data_ingestion.validator import ValidationReport
from app.services.signal_presets import freshness_state


def _sample_df(n: int = 80) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="B", tz="Asia/Kolkata")
    close = np.linspace(1000.0, 1100.0, n)
    return pd.DataFrame(
        {
            "open": close * 0.998,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(n, 1_000_000.0),
        },
        index=idx,
    )


def test_freshness_state_marks_unavailable_as_stale_blocked() -> None:
    rep = SimpleNamespace(source_provider="none", freshness_status="UNAVAILABLE", is_stale=False)
    is_stale, is_delayed, label = freshness_state(rep)
    assert is_stale is True
    assert is_delayed is True
    assert label == "STALE_BLOCKED"

    is_stale2, is_delayed2, label2 = freshness_state(None, {"freshness_status": "UNAVAILABLE"})
    assert is_stale2 is True
    assert is_delayed2 is True
    assert label2 == "STALE_BLOCKED"


def test_fetch_ohlcv_marks_unavailable_provider_result_stale_and_blocks_signals() -> None:
    engine = IndianStockDataEngine()
    df = _sample_df(80)

    class _UnavailableRouter:
        providers = []

        def fetch_candles(self, **kwargs):  # noqa: ANN003
            return ProviderFetchResult(
                success=True,
                provider_name="stub_unavailable",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                df=df,
            )

    engine.router = _UnavailableRouter()  # type: ignore[assignment]
    engine._bhavcopy_ohlcv_result = lambda *a, **kw: None  # type: ignore[method-assign]

    rep = engine.fetch_ohlcv("RELIANCE", timeframe="1d", exchange="NSE", period="6mo", min_bars=20)
    assert rep.freshness_status == "UNAVAILABLE"
    assert rep.is_stale is True
    assert rep.allow_signal_generation is False


def test_build_analysis_snapshot_blocks_signals_on_unavailable_report() -> None:
    df = _sample_df(80)
    rep = ValidationReport(
        passed=True,
        cleaned_df=df,
        is_stale=False,
        allow_signal_generation=True,
        freshness_status="UNAVAILABLE",
        fetch_meta={"freshness_status": "UNAVAILABLE"},
    )
    stub_engine = SimpleNamespace(
        get_instrument_meta=lambda sym, exch: SimpleNamespace(
            symbol=sym, exchange=exch, sector="Energy", tick_size=0.05, fno_ban_active=False, surveillance_tier="NONE"
        ),
        last_fetch_meta={"freshness_status": "UNAVAILABLE"},
    )
    snap = build_analysis_snapshot(
        stub_engine,
        "RELIANCE",
        "short_term",
        exchange="NSE",
        preloaded_report=rep,
        benchmark_df=df,
    )
    assert snap.is_stale is True
    assert snap.allow_signal_generation is False
