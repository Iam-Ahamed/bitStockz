"""Upstox API v3 adapter supporting dynamic {unit}/{interval} candles & quotes."""

import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

from app.core.config import get_settings
from app.engines.data_ingestion.providers.base import (
    FreshnessStatus,
    MarketDataProvider,
    ProviderCapabilities,
    ProviderFetchResult,
    SlidingWindowRateLimiter,
    execute_with_retry,
)

IST = ZoneInfo("Asia/Kolkata")


class UpstoxProvider(MarketDataProvider):
    """Upstox API v3 historical & market-quote adapter.

    Verified limits from Upstox API v3 documentation:
    - Unit/Interval: minutes/1..300 (1-15m max 1 month/req, >15m max 1 quarter/req; from Jan 2022)
    - hours/1..5 (1 quarter/req; from Jan 2022), days/1 (1 decade/req; from Jan 2000), weeks/1
    - Rate limits: 50 req/sec, 500 req/min, 2000 req/30min.
    - Market Depth: V3 WebSocket supports full / 30-level depth (full_d30).
    """

    BASE_URL = "https://api.upstox.com/v3"

    INTERVAL_MAP: Dict[str, tuple[str, int, int]] = {
        "1m": ("minutes", 1, 30),
        "3m": ("minutes", 3, 30),
        "5m": ("minutes", 5, 30),
        "15m": ("minutes", 15, 30),
        "30m": ("minutes", 30, 90),
        "1h": ("hours", 1, 90),
        "1d": ("days", 1, 3650),
        "1wk": ("weeks", 1, 3650),
    }

    def __init__(self) -> None:
        settings = get_settings()
        self.access_token = settings.UPSTOX_ACCESS_TOKEN
        self.limiter = SlidingWindowRateLimiter(requests_per_second=20.0)

    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider_name="upstox_v3",
            display_name="Upstox API v3",
            supported_timeframes=tuple(self.INTERVAL_MAP.keys()),
            resampled_timeframes=(),
            max_days_per_request={tf: days for tf, (_, _, days) in self.INTERVAL_MAP.items()},
            historical_depth_notes="Intraday minutes/hours from Jan 2022; daily/weekly from Jan 2000.",
            rate_limit_per_sec=50.0,
            rate_limit_per_min=500,
            market_depth_levels=30,
            supports_delivery_data=False,
            supports_open_interest=True,
            requires_credentials=True,
            freshness_class=FreshnessStatus.LIVE,
            docs_reference="https://upstox.com/developer/api-documentation/v3/get-historical-candle-data",
        )

    def is_configured(self) -> bool:
        return bool(self.access_token)

    def _headers(self) -> Dict[str, str]:
        return {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.access_token}",
        }

    def fetch_historical_candles(
        self,
        symbol: str,
        timeframe: str,
        start_dt: datetime,
        end_dt: datetime,
        exchange: str = "NSE",
        instrument_token: Optional[str] = None,
    ) -> ProviderFetchResult:
        t0 = time.perf_counter()
        if not self.is_configured():
            return ProviderFetchResult(
                success=False,
                provider_name="upstox_v3",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error="Upstox UPSTOX_ACCESS_TOKEN not configured.",
            )

        if timeframe not in self.INTERVAL_MAP:
            return ProviderFetchResult(
                success=False,
                provider_name="upstox_v3",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error=f"Unsupported Upstox timeframe '{timeframe}'.",
            )

        if not instrument_token:
            return ProviderFetchResult(
                success=False,
                provider_name="upstox_v3",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error=f"Missing Upstox instrument_key (e.g. NSE_EQ|INE...) for {symbol}.",
            )

        unit, interval, max_days = self.INTERVAL_MAP[timeframe]
        candles: List[List[object]] = []
        cursor = start_dt.astimezone(IST).date()
        end_date = end_dt.astimezone(IST).date()

        try:
            with httpx.Client(timeout=15.0) as client:
                while cursor <= end_date:
                    chunk_end = min(cursor + timedelta(days=max_days), end_date)

                    def _call() -> dict:
                        self.limiter.acquire()
                        url = (
                            f"{self.BASE_URL}/historical-candle/{instrument_token}/"
                            f"{unit}/{interval}/{chunk_end.isoformat()}/{cursor.isoformat()}"
                        )
                        resp = client.get(url, headers=self._headers())
                        resp.raise_for_status()
                        return resp.json()

                    payload = execute_with_retry(_call)
                    rows = payload.get("data", {}).get("candles", [])
                    candles.extend(rows)
                    cursor = chunk_end + timedelta(days=1)
        except Exception as exc:
            return ProviderFetchResult(
                success=False,
                provider_name="upstox_v3",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error=f"Upstox v3 request failed: {exc}",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        if not candles:
            return ProviderFetchResult(
                success=False,
                provider_name="upstox_v3",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error="Upstox v3 returned zero candles.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        cols = ["timestamp", "open", "high", "low", "close", "volume", "open_interest"][: len(candles[0])]
        df = pd.DataFrame(candles, columns=cols)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.set_index("timestamp").sort_index()

        freshness = FreshnessStatus.HISTORICAL_EOD if timeframe in ("1d", "1wk") else FreshnessStatus.LIVE
        return ProviderFetchResult(
            success=True,
            provider_name="upstox_v3",
            freshness_status=freshness,
            df=df,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
