"""Yahoo Finance delayed/EOD fallback adapter — never mislabels delayed feeds as LIVE."""

import time
from datetime import datetime
from typing import Dict, Optional

import pandas as pd
import yfinance as yf

from app.core.config import get_settings
from app.engines.data_ingestion.providers.base import (
    FreshnessStatus,
    MarketDataProvider,
    ProviderCapabilities,
    ProviderFetchResult,
    SlidingWindowRateLimiter,
    execute_with_retry,
)


class YFinanceFallbackProvider(MarketDataProvider):
    """Delayed/EOD market data fallback when licensed Indian broker feeds are unconfigured.

    Explicitly reports FreshnessStatus.DELAYED (for intraday) or HISTORICAL_EOD (daily/weekly).
    Never supports 3m natively (3m is resampled from 1m).
    """

    INTERVAL_MAP: Dict[str, tuple[str, int]] = {
        "1m": ("1m", 7),
        "5m": ("5m", 59),
        "15m": ("15m", 59),
        "30m": ("30m", 59),
        "1h": ("60m", 729),
        "1d": ("1d", 3650),
        "1wk": ("1wk", 3650),
    }

    def __init__(self) -> None:
        self.settings = get_settings()
        self.limiter = SlidingWindowRateLimiter(requests_per_second=4.0)

    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider_name="yfinance_delayed",
            display_name="Yahoo Finance (Delayed / EOD Fallback)",
            supported_timeframes=tuple(self.INTERVAL_MAP.keys()),
            resampled_timeframes=("3m",),
            max_days_per_request={tf: d for tf, (_, d) in self.INTERVAL_MAP.items()},
            historical_depth_notes="1m capped at 7d; 5m/15m/30m at 60d; 1h at 730d; daily multi-year. Delayed ~15m during live NSE hours.",
            rate_limit_per_sec=4.0,
            rate_limit_per_min=120,
            market_depth_levels=0,
            supports_delivery_data=False,
            supports_open_interest=False,
            requires_credentials=False,
            freshness_class=FreshnessStatus.DELAYED,
            docs_reference="https://github.com/ranaroussi/yfinance",
        )

    def is_configured(self) -> bool:
        return bool(self.settings.ENABLE_DELAYED_FALLBACK)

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
                provider_name="yfinance_delayed",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error="Delayed fallback provider disabled by configuration.",
            )

        if timeframe not in self.INTERVAL_MAP:
            return ProviderFetchResult(
                success=False,
                provider_name="yfinance_delayed",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error=f"Yahoo Finance fallback does not natively support '{timeframe}'.",
            )

        yf_interval, max_days = self.INTERVAL_MAP[timeframe]
        yahoo_sym = instrument_token or symbol

        # Clamp start_dt to provider depth limit
        min_allowed = end_dt - pd.Timedelta(days=max_days)
        eff_start = max(start_dt, min_allowed)

        warnings = []
        if eff_start > start_dt:
            warnings.append(
                f"Yahoo Finance {timeframe} depth capped at {max_days} days; requested earlier history truncated."
            )

        try:
            def _fetch() -> pd.DataFrame:
                self.limiter.acquire()
                ticker = yf.Ticker(yahoo_sym)
                if timeframe in ("1d", "1wk"):
                    return ticker.history(
                        start=eff_start.strftime("%Y-%m-%d"),
                        end=(end_dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                        interval=yf_interval,
                        auto_adjust=True,
                    )
                period_days = max(1, min(max_days, (end_dt - eff_start).days + 2))
                return ticker.history(period=f"{period_days}d", interval=yf_interval, auto_adjust=True)

            raw_df = execute_with_retry(_fetch, max_attempts=2)
        except Exception as exc:
            return ProviderFetchResult(
                success=False,
                provider_name="yfinance_delayed",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error=f"yfinance fetch error for {yahoo_sym}: {exc}",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        if raw_df is None or raw_df.empty:
            return ProviderFetchResult(
                success=False,
                provider_name="yfinance_delayed",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error=f"No bars returned by yfinance for {yahoo_sym} ({timeframe}).",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        if isinstance(raw_df.columns, pd.MultiIndex):
            raw_df.columns = raw_df.columns.get_level_values(0)
        raw_df = raw_df.rename(columns={c: str(c).lower() for c in raw_df.columns})

        # Strictly honor [eff_start, end_dt] bounds even for period-based intraday queries
        if isinstance(raw_df.index, pd.DatetimeIndex):
            idx = raw_df.index.tz_localize("Asia/Kolkata") if raw_df.index.tz is None else raw_df.index
            start_ts = pd.Timestamp(eff_start)
            end_ts = pd.Timestamp(end_dt)
            start_ts = start_ts.tz_localize("Asia/Kolkata") if start_ts.tz is None else start_ts.tz_convert(idx.tz)
            end_ts = end_ts.tz_localize("Asia/Kolkata") if end_ts.tz is None else end_ts.tz_convert(idx.tz)
            raw_df.index = idx
            raw_df = raw_df[(raw_df.index >= start_ts - pd.Timedelta(minutes=1)) & (raw_df.index <= end_ts + pd.Timedelta(days=1 if timeframe in ("1d", "1wk") else 0))]

        freshness = (
            FreshnessStatus.HISTORICAL_EOD
            if timeframe in ("1d", "1wk")
            else FreshnessStatus.DELAYED
        )
        warnings.append(
            f"Using Yahoo Finance fallback ({freshness.value}); connect Kite/Upstox/Angel/Dhan for real-time exchange ticks."
        )

        return ProviderFetchResult(
            success=True,
            provider_name="yfinance_delayed",
            freshness_status=freshness,
            df=raw_df,
            warnings=warnings,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
