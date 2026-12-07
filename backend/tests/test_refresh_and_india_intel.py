"""Tests for IncrementalRefreshService & India Intelligence provenance catalog."""

from datetime import datetime
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from app.engines.data_ingestion.providers.base import FreshnessStatus
from app.engines.data_ingestion.validator import ValidationReport
from app.engines.market_intelligence.india_datasets import build_india_datasets_status
from app.services.refresh_service import IncrementalRefreshService

IST = ZoneInfo("Asia/Kolkata")


def test_india_datasets_catalog_never_fabricates_unavailable_feeds() -> None:
    rows = build_india_datasets_status(has_live_broker=False, has_udiff_dir=False)
    by_key = {r["dataset_key"]: r for r in rows}
    assert by_key["fii_dii_activity"]["availability_status"] == "REQUIRES_AUTHORIZED_FEED"
    assert by_key["options_oi_pcr"]["availability_status"] == "REQUIRES_AUTHORIZED_FEED"
    assert by_key["india_vix"]["availability_status"] == "AVAILABLE_DELAYED"

    live_rows = build_india_datasets_status(has_live_broker=True, has_udiff_dir=True)
    live_by_key = {r["dataset_key"]: r for r in live_rows}
    assert live_by_key["options_oi_pcr"]["availability_status"] == "AVAILABLE_LIVE"
    assert live_by_key["delivery_percentage"]["availability_status"] == "AVAILABLE_EOD"


@pytest.mark.asyncio
async def test_incremental_refresh_uses_watermark_and_invalidates_cache() -> None:
    svc = IncrementalRefreshService()
    idx = pd.date_range("2026-12-01", periods=10, freq="B", tz=IST)
    sample_df = pd.DataFrame(
        {
            "open": [1300.0 + i for i in range(10)],
            "high": [1310.0 + i for i in range(10)],
            "low": [1295.0 + i for i in range(10)],
            "close": [1305.0 + i for i in range(10)],
            "volume": [1_000_000] * 10,
        },
        index=idx,
    )
    fake_report = ValidationReport(passed=True, cleaned_df=sample_df, data_age_seconds=12.0)

    # Pre-seed watermark so incremental delta slices only bars >= watermark
    svc._memory_watermarks["NSE:RELIANCE:1d"] = idx[-3].to_pydatetime()

    with (
        patch.object(svc.data_engine, "fetch_ohlcv", return_value=fake_report) as mock_fetch,
        patch.object(svc, "_invalidate_symbol_caches", new=AsyncMock(return_value=4)),
    ):
        svc.data_engine.last_fetch_meta = {
            "provider_name": "yfinance_delayed",
            "freshness_status": FreshnessStatus.HISTORICAL_EOD.value,
        }
        resp = await svc.refresh_incremental(
            db=None,
            symbols=["RELIANCE"],
            timeframes=["1d"],
            recalculate_signals=False,
        )

    assert mock_fetch.called
    assert resp.cache_keys_invalidated == 4
    assert len(resp.results) == 1
    assert resp.results[0].bars_fetched == 3  # Only delta since watermark, not all 10 bars
    assert "1wk" in resp.results[0].resampled_timeframes
