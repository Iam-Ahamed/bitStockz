"""Upstox API v3 adapter supporting dynamic {unit}/{interval} candles & quotes."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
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
from app.engines.data_ingestion.universe import UniverseInstrument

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

    CACHE_TTL_SECONDS: float = 300.0
    CACHE_MAX_ENTRIES: int = 2000

    def __init__(self) -> None:
        settings = get_settings()
        self.access_token = settings.UPSTOX_ACCESS_TOKEN
        self.limiter = SlidingWindowRateLimiter(requests_per_second=35.0)
        self._cache_lock = threading.Lock()
        self._candle_cache: Dict[Tuple[str, str, str, str], Tuple[float, ProviderFetchResult]] = {}
        self._client = httpx.Client(
            timeout=15.0,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=20),
        )

    def _get_cached(self, key: Tuple[str, str, str, str]) -> Optional[ProviderFetchResult]:
        now = time.monotonic()
        with self._cache_lock:
            hit = self._candle_cache.get(key)
            if hit is None:
                return None
            ts, res = hit
            if now - ts > self.CACHE_TTL_SECONDS:
                self._candle_cache.pop(key, None)
                return None
            return res

    def _put_cached(self, key: Tuple[str, str, str, str], res: ProviderFetchResult) -> None:
        with self._cache_lock:
            if len(self._candle_cache) >= self.CACHE_MAX_ENTRIES:
                self._candle_cache.clear()
            self._candle_cache[key] = (time.monotonic(), res)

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

        cache_key = (instrument_token, timeframe, start_dt.astimezone(IST).date().isoformat(), end_dt.astimezone(IST).date().isoformat())
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        unit, interval, max_days = self.INTERVAL_MAP[timeframe]
        candles: List[List[object]] = []
        cursor = start_dt.astimezone(IST).date()
        end_date = end_dt.astimezone(IST).date()
        today_ist = datetime.now(IST).date()
        hist_end = min(end_date, today_ist - timedelta(days=1))

        try:
            while cursor <= hist_end:
                chunk_end = min(cursor + timedelta(days=max_days), hist_end)

                def _call() -> dict:
                    self.limiter.acquire()
                    url = (
                        f"{self.BASE_URL}/historical-candle/{instrument_token}/"
                        f"{unit}/{interval}/{chunk_end.isoformat()}/{cursor.isoformat()}"
                    )
                    resp = self._client.get(url, headers=self._headers())
                    resp.raise_for_status()
                    return resp.json()

                payload = execute_with_retry(_call)
                rows = payload.get("data", {}).get("candles", [])
                candles.extend(rows)
                cursor = chunk_end + timedelta(days=1)

            if end_date >= today_ist and unit in ("minutes", "hours", "days"):
                def _call_intraday() -> dict:
                    self.limiter.acquire()
                    url = (
                        f"{self.BASE_URL}/historical-candle/intraday/"
                        f"{instrument_token}/{unit}/{interval}"
                    )
                    resp = self._client.get(url, headers=self._headers())
                    if resp.status_code in (400, 404):
                        return {}
                    resp.raise_for_status()
                    return resp.json()

                intraday_payload = execute_with_retry(_call_intraday)
                intraday_rows = intraday_payload.get("data", {}).get("candles", [])
                candles.extend(intraday_rows)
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
        df = df.set_index("timestamp")
        df = df[~df.index.duplicated(keep="last")].sort_index()

        freshness = FreshnessStatus.HISTORICAL_EOD if timeframe in ("1d", "1wk") else FreshnessStatus.LIVE
        result = ProviderFetchResult(
            success=True,
            provider_name="upstox_v3",
            freshness_status=freshness,
            df=df,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
        self._put_cached(cache_key, result)
        return result

    def fetch_batch_candles(
        self,
        instruments: List[UniverseInstrument],
        timeframe: str,
        start_dt: datetime,
        end_dt: datetime,
        max_workers: int = 8,
    ) -> Dict[Tuple[str, str], ProviderFetchResult]:
        """Fetch historical candles across many instruments concurrently under Upstox rate limits."""
        results: Dict[Tuple[str, str], ProviderFetchResult] = {}
        if not instruments or not self.is_configured() or timeframe not in self.INTERVAL_MAP:
            return results

        def _fetch_one(inst: UniverseInstrument) -> Tuple[Tuple[str, str], ProviderFetchResult]:
            token = inst.upstox_instrument_key
            if not token and inst.instrument_type == "EQUITY" and inst.isin:
                prefix = "BSE_EQ" if inst.exchange.upper() == "BSE" else "NSE_EQ"
                token = f"{prefix}|{inst.isin.strip()}"
            res = self.fetch_historical_candles(
                symbol=inst.symbol,
                timeframe=timeframe,
                start_dt=start_dt,
                end_dt=end_dt,
                exchange=inst.exchange,
                instrument_token=token,
            )
            return (inst.symbol, inst.exchange), res

        workers = max(1, min(max_workers, len(instruments)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_fetch_one, inst) for inst in instruments]
            for fut in as_completed(futs):
                key, res = fut.result()
                results[key] = res
        return results
