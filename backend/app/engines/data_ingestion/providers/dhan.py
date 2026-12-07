"""Dhan HQ API v2 historical intraday & daily candle adapter."""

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


class DhanProvider(MarketDataProvider):
    """Dhan HQ API v2 adapter.

    Verified limits from Dhan HQ API v2 documentation:
    - /v2/charts/intraday native intervals: 1, 5, 15, 25, 60 minute ONLY.
      Note: 3m and 30m are NOT native and must be resampled from 1m/5m.
    - Max 90 days per intraday request; intraday history up to 5 years.
    - /v2/charts/historical provides daily OHLC candles.
    - Market Depth: 20-level & 200-level WebSocket market depth supported.
    """

    INTRADAY_URL = "https://api.dhan.co/v2/charts/intraday"
    DAILY_URL = "https://api.dhan.co/v2/charts/historical"

    INTRADAY_INTERVAL_MAP: Dict[str, str] = {
        "1m": "1",
        "5m": "5",
        "15m": "15",
        "1h": "60",
    }

    def __init__(self) -> None:
        settings = get_settings()
        self.client_id = settings.DHAN_CLIENT_ID
        self.access_token = settings.DHAN_ACCESS_TOKEN
        self.limiter = SlidingWindowRateLimiter(requests_per_second=5.0)

    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider_name="dhan_v2",
            display_name="Dhan HQ API v2",
            supported_timeframes=("1m", "5m", "15m", "1h", "1d"),
            resampled_timeframes=("3m", "30m", "1wk"),
            max_days_per_request={"1m": 90, "5m": 90, "15m": 90, "1h": 90, "1d": 3650},
            historical_depth_notes="Intraday up to 5 years in 90-day chunks; 3m/30m/1wk resampled locally.",
            rate_limit_per_sec=10.0,
            rate_limit_per_min=250,
            market_depth_levels=20,
            supports_delivery_data=False,
            supports_open_interest=True,
            requires_credentials=True,
            freshness_class=FreshnessStatus.LIVE,
            docs_reference="https://dhanhq.co/docs/v2/historical-data/",
        )

    def is_configured(self) -> bool:
        return bool(self.client_id and self.access_token)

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
                provider_name="dhan_v2",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error="Dhan credentials (DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN) not configured.",
            )

        if timeframe not in ("1d", *self.INTRADAY_INTERVAL_MAP.keys()):
            return ProviderFetchResult(
                success=False,
                provider_name="dhan_v2",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error=f"Dhan API v2 does not natively support '{timeframe}' (requires local resampling).",
            )

        if not instrument_token:
            return ProviderFetchResult(
                success=False,
                provider_name="dhan_v2",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error=f"Missing Dhan securityId for {exchange}:{symbol}.",
            )

        headers = {
            "access-token": self.access_token,
            "client-id": self.client_id,
            "Content-Type": "application/json",
        }
        ex_seg = "BSE_EQ" if exchange.upper() == "BSE" else "NSE_EQ"

        frames: List[pd.DataFrame] = []
        cursor = start_dt.astimezone(IST)
        end_ist = end_dt.astimezone(IST)
        step_days = 3650 if timeframe == "1d" else 90

        try:
            with httpx.Client(timeout=15.0) as client:
                while cursor < end_ist:
                    chunk_end = min(cursor + timedelta(days=step_days), end_ist)

                    def _call() -> dict:
                        self.limiter.acquire()
                        if timeframe == "1d":
                            resp = client.post(
                                self.DAILY_URL,
                                headers=headers,
                                json={
                                    "securityId": instrument_token,
                                    "exchangeSegment": ex_seg,
                                    "instrument": "EQUITY",
                                    "fromDate": cursor.strftime("%Y-%m-%d"),
                                    "toDate": chunk_end.strftime("%Y-%m-%d"),
                                },
                            )
                        else:
                            resp = client.post(
                                self.INTRADAY_URL,
                                headers=headers,
                                json={
                                    "securityId": instrument_token,
                                    "exchangeSegment": ex_seg,
                                    "instrument": "EQUITY",
                                    "interval": self.INTRADAY_INTERVAL_MAP[timeframe],
                                    "oi": True,
                                    "fromDate": cursor.strftime("%Y-%m-%d %H:%M:%S"),
                                    "toDate": chunk_end.strftime("%Y-%m-%d %H:%M:%S"),
                                },
                            )
                        resp.raise_for_status()
                        return resp.json()

                    data = execute_with_retry(_call)
                    ts_list = data.get("timestamp") or []
                    if ts_list:
                        chunk_df = pd.DataFrame(
                            {
                                "timestamp": pd.to_datetime(ts_list, unit="s", utc=True),
                                "open": data["open"],
                                "high": data["high"],
                                "low": data["low"],
                                "close": data["close"],
                                "volume": data["volume"],
                            }
                        )
                        if "open_interest" in data:
                            chunk_df["open_interest"] = data["open_interest"]
                        frames.append(chunk_df.set_index("timestamp"))
                    cursor = chunk_end + (timedelta(days=1) if timeframe == "1d" else timedelta(seconds=1))
        except Exception as exc:
            return ProviderFetchResult(
                success=False,
                provider_name="dhan_v2",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error=f"Dhan API v2 request failed: {exc}",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        if not frames:
            return ProviderFetchResult(
                success=False,
                provider_name="dhan_v2",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error="Dhan API v2 returned zero candles.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        df = pd.concat(frames).sort_index()
        freshness = FreshnessStatus.HISTORICAL_EOD if timeframe in ("1d", "1wk") else FreshnessStatus.LIVE
        return ProviderFetchResult(
            success=True,
            provider_name="dhan_v2",
            freshness_status=freshness,
            df=df,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
