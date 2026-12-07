"""Angel One SmartAPI historical candle adapter."""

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


class AngelSmartAPIProvider(MarketDataProvider):
    """Angel One SmartAPI getCandleData adapter.

    Verified limits from SmartAPI documentation:
    - ONE_MINUTE (30d / 8000 candles max), THREE_MINUTE (60d), FIVE_MINUTE (100d),
      FIFTEEN_MINUTE (200d), THIRTY_MINUTE (200d), ONE_HOUR (365d), ONE_DAY (2000d).
    - Weekly (1wk) is NOT native and must be resampled from ONE_DAY.
    - Rate limits: 3 req/sec, 180 req/min.
    """

    ENDPOINT = "https://apiconnect.angelone.in/rest/secure/angelbroking/historical/v1/getCandleData"

    INTERVAL_MAP: Dict[str, tuple[str, int]] = {
        "1m": ("ONE_MINUTE", 30),
        "3m": ("THREE_MINUTE", 60),
        "5m": ("FIVE_MINUTE", 100),
        "15m": ("FIFTEEN_MINUTE", 200),
        "30m": ("THIRTY_MINUTE", 200),
        "1h": ("ONE_HOUR", 365),
        "1d": ("ONE_DAY", 2000),
    }

    def __init__(self) -> None:
        settings = get_settings()
        self.api_key = settings.ANGEL_API_KEY
        self.access_token = settings.ANGEL_ACCESS_TOKEN
        self.limiter = SlidingWindowRateLimiter(requests_per_second=2.8)

    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider_name="angel_smartapi",
            display_name="Angel One SmartAPI",
            supported_timeframes=tuple(self.INTERVAL_MAP.keys()),
            resampled_timeframes=("1wk",),
            max_days_per_request={tf: days for tf, (_, days) in self.INTERVAL_MAP.items()},
            historical_depth_notes="1m capped at 30d/8000 records per request; weekly resampled from ONE_DAY.",
            rate_limit_per_sec=3.0,
            rate_limit_per_min=180,
            market_depth_levels=5,
            supports_delivery_data=False,
            supports_open_interest=False,
            requires_credentials=True,
            freshness_class=FreshnessStatus.LIVE,
            docs_reference="https://smartapi.angelone.in/docs/Historical",
        )

    def is_configured(self) -> bool:
        return bool(self.api_key and self.access_token)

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
                provider_name="angel_smartapi",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error="Angel SmartAPI credentials (ANGEL_API_KEY / ANGEL_ACCESS_TOKEN) not configured.",
            )

        if timeframe not in self.INTERVAL_MAP:
            return ProviderFetchResult(
                success=False,
                provider_name="angel_smartapi",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error=f"Angel SmartAPI does not natively support '{timeframe}'.",
            )

        if not instrument_token:
            return ProviderFetchResult(
                success=False,
                provider_name="angel_smartapi",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error=f"Missing Angel symboltoken for {exchange}:{symbol}.",
            )

        angel_interval, max_days = self.INTERVAL_MAP[timeframe]
        candles: List[List[object]] = []
        cursor = start_dt.astimezone(IST)
        end_ist = end_dt.astimezone(IST)

        headers = {
            "X-PrivateKey": self.api_key,
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        try:
            with httpx.Client(timeout=15.0) as client:
                while cursor < end_ist:
                    chunk_end = min(cursor + timedelta(days=max_days), end_ist)

                    def _call() -> dict:
                        self.limiter.acquire()
                        resp = client.post(
                            self.ENDPOINT,
                            headers=headers,
                            json={
                                "exchange": exchange.upper(),
                                "symboltoken": instrument_token,
                                "interval": angel_interval,
                                "fromdate": cursor.strftime("%Y-%m-%d %H:%M"),
                                "todate": chunk_end.strftime("%Y-%m-%d %H:%M"),
                            },
                        )
                        resp.raise_for_status()
                        return resp.json()

                    payload = execute_with_retry(_call)
                    rows = payload.get("data") or []
                    candles.extend(rows)
                    cursor = chunk_end + timedelta(minutes=1)
        except Exception as exc:
            return ProviderFetchResult(
                success=False,
                provider_name="angel_smartapi",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error=f"Angel SmartAPI request failed: {exc}",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        if not candles:
            return ProviderFetchResult(
                success=False,
                provider_name="angel_smartapi",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error="Angel SmartAPI returned zero candles.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        df = pd.DataFrame(candles, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.set_index("timestamp").sort_index()

        freshness = FreshnessStatus.HISTORICAL_EOD if timeframe in ("1d", "1wk") else FreshnessStatus.LIVE
        return ProviderFetchResult(
            success=True,
            provider_name="angel_smartapi",
            freshness_status=freshness,
            df=df,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
