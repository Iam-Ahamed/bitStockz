"""Yahoo Finance delayed/EOD fallback adapter — never mislabels delayed feeds as LIVE."""

import logging
import multiprocessing
import os
import tempfile
import threading
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd
import yfinance as yf

_YF_CACHE_PID: Optional[int] = None
_YF_CACHE_LOCK = threading.Lock()


def _ensure_pid_yf_cache() -> None:
    """Isolate yfinance SQLite caches per PID & set busy_timeout=30000 to stop multiprocess locks."""
    global _YF_CACHE_PID
    pid = os.getpid()
    if _YF_CACHE_PID == pid:
        return
    with _YF_CACHE_LOCK:
        if _YF_CACHE_PID == pid:
            return
        pid_dir = os.path.join(tempfile.gettempdir(), f"py_yfinance_{pid}")
        os.makedirs(pid_dir, exist_ok=True)
        try:
            yf.cache.set_cache_location(pid_dir)
            from yfinance import cache as yf_cache

            for mgr_name in ("_TzDBManager", "_CookieDBManager", "_ISINDBManager"):
                mgr = getattr(yf_cache, mgr_name, None)
                if mgr is not None:
                    db = mgr.get_database()
                    if db is not None:
                        pragmas = list(getattr(db, "_pragmas", None) or [])
                        if ("busy_timeout", 30000) not in pragmas:
                            pragmas.append(("busy_timeout", 30000))
                            db._pragmas = pragmas
                        if not db.is_closed():
                            db.close()
        except Exception:
            pass
        _YF_CACHE_PID = pid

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


class YFinanceFallbackProvider(MarketDataProvider):
    # Declared capability: bulk multi-ticker download is available for EOD bhavcopy fast-path.
    batch_downloads_enabled = True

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

    CACHE_TTL_SECONDS: float = 300.0
    CACHE_MAX_ENTRIES: int = 2000

    def __init__(self) -> None:
        self.settings = get_settings()
        self.limiter = SlidingWindowRateLimiter(requests_per_second=4.0)
        self._cache_lock = threading.Lock()
        self._candle_cache: Dict[Tuple[str, str, str, str], Tuple[float, ProviderFetchResult]] = {}
        logging.getLogger("yfinance").setLevel(logging.WARNING)

    def clear_cache(self, symbols: Optional[List[str]] = None) -> int:
        """Invalidate cached Yahoo Finance responses on manual refresh."""
        with self._cache_lock:
            if not symbols:
                n = len(self._candle_cache)
                self._candle_cache.clear()
                return n
            targets = {s.upper().replace(".NS", "").replace(".BO", "") for s in symbols}
            to_del = [
                k for k in self._candle_cache
                if k[0].upper().replace(".NS", "").replace(".BO", "") in targets
            ]
            for k in to_del:
                self._candle_cache.pop(k, None)
            return len(to_del)

    @staticmethod
    def _normalize_df(
        raw_df: pd.DataFrame,
        timeframe: str,
        eff_start: datetime,
        end_dt: datetime,
    ) -> pd.DataFrame:
        if raw_df is None or raw_df.empty:
            return pd.DataFrame()
        df = raw_df.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns={c: str(c).lower() for c in df.columns})
        df = df.dropna(subset=[c for c in ("open", "high", "low", "close") if c in df.columns], how="all")
        if df.empty:
            return df
        if isinstance(df.index, pd.DatetimeIndex):
            idx = df.index.tz_localize("Asia/Kolkata") if df.index.tz is None else df.index
            start_ts = pd.Timestamp(eff_start)
            end_ts = pd.Timestamp(end_dt)
            start_ts = start_ts.tz_localize("Asia/Kolkata") if start_ts.tz is None else start_ts.tz_convert(idx.tz)
            end_ts = end_ts.tz_localize("Asia/Kolkata") if end_ts.tz is None else end_ts.tz_convert(idx.tz)
            df.index = idx
            df = df[
                (df.index >= start_ts - pd.Timedelta(minutes=1))
                & (df.index <= end_ts + pd.Timedelta(days=1 if timeframe in ("1d", "1wk") else 0))
            ]
        return df

    def _get_cached(self, cache_key: Tuple[str, str, str, str]) -> Optional[ProviderFetchResult]:
        now = time.monotonic()
        with self._cache_lock:
            hit = self._candle_cache.get(cache_key)
            if hit is not None and (now - hit[0]) < self.CACHE_TTL_SECONDS:
                return hit[1]
            if hit is not None:
                self._candle_cache.pop(cache_key, None)
        return None

    def _put_cached(self, cache_key: Tuple[str, str, str, str], res: ProviderFetchResult) -> None:
        now = time.monotonic()
        with self._cache_lock:
            if len(self._candle_cache) >= self.CACHE_MAX_ENTRIES:
                oldest = next(iter(self._candle_cache))
                self._candle_cache.pop(oldest, None)
            self._candle_cache[cache_key] = (now, res)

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

        # Clamp start_dt strictly within Yahoo Finance provider depth (buffer -2d for intraday TZ/holiday spans)
        safe_days = max_days if timeframe in ("1d", "1wk") else max(1, max_days - 2)
        min_allowed = end_dt - pd.Timedelta(days=safe_days)
        eff_start = max(start_dt, min_allowed)
        cache_key = (yahoo_sym, timeframe, eff_start.date().isoformat(), end_dt.date().isoformat())
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        warnings = []
        if eff_start > start_dt:
            warnings.append(
                f"Yahoo Finance {timeframe} depth capped at {max_days} days; requested earlier history truncated."
            )

        try:
            def _fetch() -> pd.DataFrame:
                self.limiter.acquire()
                _ensure_pid_yf_cache()
                ticker = yf.Ticker(yahoo_sym)
                if timeframe in ("1d", "1wk"):
                    return ticker.history(
                        start=eff_start.strftime("%Y-%m-%d"),
                        end=(end_dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                        interval=yf_interval,
                        auto_adjust=True,
                    )
                return ticker.history(
                    start=eff_start,
                    end=end_dt,
                    interval=yf_interval,
                    auto_adjust=True,
                )

            raw_df = execute_with_retry(_fetch, max_attempts=2)
        except Exception as exc:
            return ProviderFetchResult(
                success=False,
                provider_name="yfinance_delayed",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error=f"yfinance fetch error for {yahoo_sym}: {exc}",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        norm_df = self._normalize_df(raw_df, timeframe, eff_start, end_dt)
        if norm_df.empty:
            return ProviderFetchResult(
                success=False,
                provider_name="yfinance_delayed",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error=f"No bars returned by yfinance for {yahoo_sym} ({timeframe}).",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        freshness = (
            FreshnessStatus.HISTORICAL_EOD
            if timeframe in ("1d", "1wk")
            else FreshnessStatus.DELAYED
        )
        warnings.append(
            f"Using Yahoo Finance fallback ({freshness.value}); connect Kite/Upstox/Angel/Dhan for real-time exchange ticks."
        )

        result = ProviderFetchResult(
            success=True,
            provider_name="yfinance_delayed",
            freshness_status=freshness,
            df=norm_df,
            warnings=warnings,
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
        chunk_size: int = 80,
    ) -> Dict[Tuple[str, str], ProviderFetchResult]:
        """Bulk-download multiple symbols via chunked yf.download + TTL cache."""
        results: Dict[Tuple[str, str], ProviderFetchResult] = {}
        if not instruments or not self.is_configured() or timeframe not in self.INTERVAL_MAP:
            return results

        yf_interval, max_days = self.INTERVAL_MAP[timeframe]
        safe_days = max_days if timeframe in ("1d", "1wk") else max(1, max_days - 2)
        min_allowed = end_dt - pd.Timedelta(days=safe_days)
        eff_start = max(start_dt, min_allowed)
        freshness = FreshnessStatus.HISTORICAL_EOD if timeframe in ("1d", "1wk") else FreshnessStatus.DELAYED
        base_warnings = [
            f"Using Yahoo Finance batch fallback ({freshness.value}); connect Kite/Upstox/Angel/Dhan for real-time exchange ticks."
        ]

        misses: List[UniverseInstrument] = []
        for inst in instruments:
            cache_key = (inst.yahoo_symbol, timeframe, eff_start.date().isoformat(), end_dt.date().isoformat())
            hit = self._get_cached(cache_key)
            if hit is not None:
                results[(inst.symbol, inst.exchange)] = hit
            else:
                misses.append(inst)

        for i in range(0, len(misses), chunk_size):
            chunk = misses[i : i + chunk_size]
            yahoo_syms = [inst.yahoo_symbol for inst in chunk]
            t0 = time.perf_counter()
            try:
                self.limiter.acquire()
                _ensure_pid_yf_cache()
                use_threads = multiprocessing.current_process().name == "MainProcess"
                if timeframe in ("1d", "1wk"):
                    bulk = yf.download(
                        tickers=yahoo_syms,
                        start=eff_start.strftime("%Y-%m-%d"),
                        end=(end_dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                        interval=yf_interval,
                        group_by="ticker",
                        threads=use_threads,
                        progress=False,
                        auto_adjust=True,
                    )
                else:
                    bulk = yf.download(
                        tickers=yahoo_syms,
                        start=eff_start,
                        end=end_dt,
                        interval=yf_interval,
                        group_by="ticker",
                        threads=use_threads,
                        progress=False,
                        auto_adjust=True,
                    )
            except Exception as exc:
                for inst in chunk:
                    results[(inst.symbol, inst.exchange)] = ProviderFetchResult(
                        success=False,
                        provider_name="yfinance_delayed",
                        freshness_status=FreshnessStatus.UNAVAILABLE,
                        error=f"yfinance batch fetch error: {exc}",
                    )
                continue

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            for inst in chunk:
                sub_df = pd.DataFrame()
                if bulk is not None and not bulk.empty:
                    if isinstance(bulk.columns, pd.MultiIndex):
                        lvl0 = bulk.columns.get_level_values(0)
                        if inst.yahoo_symbol in lvl0:
                            sub_df = bulk[inst.yahoo_symbol]
                    elif len(chunk) == 1:
                        sub_df = bulk

                norm_df = self._normalize_df(sub_df, timeframe, eff_start, end_dt)
                if norm_df.empty:
                    res = ProviderFetchResult(
                        success=False,
                        provider_name="yfinance_delayed",
                        freshness_status=FreshnessStatus.UNAVAILABLE,
                        error=f"No bars returned by yfinance for {inst.yahoo_symbol} ({timeframe}).",
                        latency_ms=latency_ms,
                    )
                else:
                    res = ProviderFetchResult(
                        success=True,
                        provider_name="yfinance_delayed",
                        freshness_status=freshness,
                        df=norm_df,
                        warnings=list(base_warnings),
                        latency_ms=latency_ms,
                    )
                    cache_key = (inst.yahoo_symbol, timeframe, eff_start.date().isoformat(), end_dt.date().isoformat())
                    self._put_cached(cache_key, res)
                results[(inst.symbol, inst.exchange)] = res
        return results
