"""Zerodha Kite Connect v3 adapter enforcing documented interval & rate-limit constraints."""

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


class KiteConnectProvider(MarketDataProvider):
    """Zerodha Kite Connect historical & quote REST adapter.

    Verified limits from Kite Connect v3 documentation:
    - Native intervals: minute (60d), 3minute (100d), 5minute (100d),
      15minute (200d), 30minute (200d), 60minute (400d), day (2000d).
    - Weekly (1wk) is NOT native and must be resampled from day candles.
    - Historical rate limit: 3 requests/second.
    """

    BASE_URL = "https://api.kite.trade"

    INTERVAL_MAP: Dict[str, tuple[str, int]] = {
        "1m": ("minute", 60),
        "3m": ("3minute", 100),
        "5m": ("5minute", 100),
        "15m": ("15minute", 200),
        "30m": ("30minute", 200),
        "1h": ("60minute", 400),
        "1d": ("day", 2000),
    }

    def __init__(self) -> None:
        settings = get_settings()
        self.api_key = settings.KITE_API_KEY
        self.access_token = settings.KITE_ACCESS_TOKEN
        self.limiter = SlidingWindowRateLimiter(requests_per_second=2.8)

    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider_name="kite_connect",
            display_name="Zerodha Kite Connect",
            supported_timeframes=("1m", "3m", "5m", "15m", "30m", "1h", "1d"),
            resampled_timeframes=("1wk",),
            max_days_per_request={tf: days for tf, (_, days) in self.INTERVAL_MAP.items()},
            historical_depth_notes="Intraday available from ~2015; daily multi-decade; weekly requires resampling from day.",
            rate_limit_per_sec=3.0,
            rate_limit_per_min=180,
            market_depth_levels=5,
            supports_delivery_data=False,
            supports_open_interest=True,
            requires_credentials=True,
            freshness_class=FreshnessStatus.LIVE,
            docs_reference="https://kite.trade/docs/connect/v3/historical/",
        )

    def is_configured(self) -> bool:
        return bool(self.api_key and self.access_token)

    def _headers(self) -> Dict[str, str]:
        return {
            "X-Kite-Version": "3",
            "Authorization": f"token {self.api_key}:{self.access_token}",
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
                provider_name="kite_connect",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error="Kite Connect credentials (KITE_API_KEY / KITE_ACCESS_TOKEN) not configured.",
            )

        if timeframe not in self.INTERVAL_MAP:
            return ProviderFetchResult(
                success=False,
                provider_name="kite_connect",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error=f"Kite Connect does not natively support timeframe '{timeframe}'.",
            )

        if not instrument_token:
            return ProviderFetchResult(
                success=False,
                provider_name="kite_connect",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error=f"Missing Kite instrument_token for {exchange}:{symbol}. Load instruments master first.",
            )

        kite_interval, max_days = self.INTERVAL_MAP[timeframe]
        candles: List[List[object]] = []
        cursor = start_dt.astimezone(IST)
        end_ist = end_dt.astimezone(IST)

        try:
            with httpx.Client(timeout=15.0) as client:
                while cursor < end_ist:
                    chunk_end = min(cursor + timedelta(days=max_days), end_ist)

                    def _call() -> dict:
                        self.limiter.acquire()
                        url = f"{self.BASE_URL}/instruments/historical/{instrument_token}/{kite_interval}"
                        resp = client.get(
                            url,
                            headers=self._headers(),
                            params={
                                "from": cursor.strftime("%Y-%m-%d %H:%M:%S"),
                                "to": chunk_end.strftime("%Y-%m-%d %H:%M:%S"),
                                "oi": 1,
                            },
                        )
                        resp.raise_for_status()
                        return resp.json()

                    payload = execute_with_retry(_call)
                    rows = payload.get("data", {}).get("candles", [])
                    candles.extend(rows)
                    cursor = chunk_end + timedelta(seconds=1)
        except Exception as exc:
            return ProviderFetchResult(
                success=False,
                provider_name="kite_connect",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error=f"Kite Connect request failed: {exc}",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        if not candles:
            return ProviderFetchResult(
                success=False,
                provider_name="kite_connect",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error="Kite Connect returned zero candles for requested range.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        cols = ["timestamp", "open", "high", "low", "close", "volume", "open_interest"][: len(candles[0])]
        df = pd.DataFrame(candles, columns=cols)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.set_index("timestamp").sort_index()

        freshness = FreshnessStatus.HISTORICAL_EOD if timeframe in ("1d", "1wk") else FreshnessStatus.LIVE
        return ProviderFetchResult(
            success=True,
            provider_name="kite_connect",
            freshness_status=freshness,
            df=df,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def fetch_live_quote(
        self,
        symbol: str,
        exchange: str = "NSE",
        instrument_token: Optional[str] = None,
    ) -> Optional[Dict[str, object]]:
        if not self.is_configured():
            return None
        key = f"{exchange.upper()}:{symbol.upper()}"
        try:
            with httpx.Client(timeout=10.0) as client:
                self.limiter.acquire()
                resp = client.get(
                    f"{self.BASE_URL}/quote",
                    headers=self._headers(),
                    params={"i": key},
                )
                resp.raise_for_status()
                return resp.json().get("data", {}).get(key)
        except Exception:
            return None
