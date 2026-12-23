"""Indian Stock Data Engine orchestrating universe, providers, MTF resampling & validation."""

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

from app.core.logging import get_logger
from app.engines.data_ingestion.bhavcopy_sync import NSEBhavcopyStore, get_shared_bhavcopy_store
from app.engines.data_ingestion.nse_calendar import NSETradingCalendar
from app.engines.data_ingestion.providers.base import FreshnessStatus, ProviderFetchResult
from app.engines.data_ingestion.providers.router import MarketDataProviderRouter
from app.engines.data_ingestion.resampler import MultiTimeframeResampler, SUPPORTED_TIMEFRAMES
from app.engines.data_ingestion.universe import (
    DEFAULT_INDIAN_UNIVERSE,
    InstrumentMasterRegistry,
    UniverseInstrument,
)
from app.engines.data_ingestion.validator import MarketDataValidator, ValidationReport

logger = get_logger(__name__)
IST = ZoneInfo("Asia/Kolkata")

DEFAULT_LOOKBACK_DAYS: Dict[str, int] = {
    "1m": 5,
    "3m": 7,
    "5m": 15,
    "15m": 45,
    "30m": 45,
    "1h": 180,
    "1d": 730,
    "1wk": 1825,
}


class IndianStockDataEngine:
    """Provider-independent Indian equity data engine with quality gates & MTF resampling."""

    # Declared capability (see app.engines.data_ingestion.source.MarketDataSource).
    # Replace mocks by injecting a source with this set to False instead of sniffing
    # bound-method identity.
    supports_live_batch_fetch: bool = True

    def __init__(
        self,
        validator: Optional[MarketDataValidator] = None,
        registry: Optional[InstrumentMasterRegistry] = None,
        router: Optional[MarketDataProviderRouter] = None,
        resampler: Optional[MultiTimeframeResampler] = None,
        bhavcopy_store: Optional[NSEBhavcopyStore] = None,
    ) -> None:
        self.validator = validator or MarketDataValidator()
        self.registry = registry or InstrumentMasterRegistry()
        self.router = router or MarketDataProviderRouter()
        self.resampler = resampler or MultiTimeframeResampler()
        self.bhavcopy_store = bhavcopy_store or get_shared_bhavcopy_store()
        self._fetch_meta_tls = threading.local()

    @property
    def last_fetch_meta(self) -> Dict[str, object]:
        return dict(getattr(self._fetch_meta_tls, "meta", None) or {})

    @last_fetch_meta.setter
    def last_fetch_meta(self, value: Dict[str, object]) -> None:
        self._fetch_meta_tls.meta = dict(value or {})

    def list_universe(
        self, exchange: Optional[str] = None, index_filter: Optional[str] = None
    ) -> List[UniverseInstrument]:
        return self.registry.list_all(exchange=exchange, index_filter=index_filter)

    def get_instrument_meta(self, symbol: str, exchange: str = "NSE") -> UniverseInstrument:
        return self.registry.get(symbol, exchange)

    def resolve_yahoo_symbol(self, symbol: str, exchange: str = "NSE") -> str:
        return self.registry.get(symbol, exchange).yahoo_symbol

    def list_provider_capabilities(self) -> List[Dict[str, object]]:
        return self.router.list_capabilities()

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1d",
        exchange: str = "NSE",
        period: Optional[str] = None,
        min_bars: int = 20,
        start_dt: Optional[datetime] = None,
        end_dt: Optional[datetime] = None,
        enforce_freshness: bool = False,
        update_meta: bool = True,
    ) -> ValidationReport:
        """Fetch, resample if needed (e.g., 3m from 1m), and validate OHLCV bars."""
        inst = self.get_instrument_meta(symbol, exchange)
        now_ist = datetime.now(tz=IST)
        eff_end = end_dt or now_ist

        if start_dt is not None:
            eff_start = start_dt
        elif period:
            days = self._parse_period_days(period)
            eff_start = eff_end - timedelta(days=days)
        else:
            eff_start = eff_end - timedelta(days=DEFAULT_LOOKBACK_DAYS.get(timeframe, 365))

        resampled_from: Optional[str] = None
        res: Optional[ProviderFetchResult] = None

        # Fast path for daily NSE equities outside live hours: read the synced
        # EOD Bhavcopy archive before calling live providers (same as the batch scan).
        if (
            timeframe == "1d"
            and inst.exchange == "NSE"
            and inst.instrument_type == "EQUITY"
            and NSETradingCalendar.get_session_status(now_ist) != "OPEN"
        ):
            res = self._bhavcopy_ohlcv_result(
                inst.symbol, eff_start, eff_end, min_bars, timeframe, now_ist, enforce_freshness
            )

        if res is None:
            # Attempt direct fetch first; if timeframe (e.g. 3m or 1wk) isn't native, resample
            res = self.router.fetch_candles(inst=inst, timeframe=timeframe, start_dt=eff_start, end_dt=eff_end)

        # Fallback for daily NSE equities when a live provider fails during market hours.
        if (
            not res.success
            and timeframe == "1d"
            and inst.exchange == "NSE"
            and inst.instrument_type == "EQUITY"
        ):
            fallback = self._bhavcopy_ohlcv_result(
                inst.symbol, eff_start, eff_end, min_bars, timeframe, now_ist, enforce_freshness
            )
            if fallback is not None:
                res = fallback

        if not res.success and timeframe in ("3m", "5m", "15m", "30m", "1h"):
            # Fallback to 1m -> target_tf resampling
            base_res = self.router.fetch_candles(inst=inst, timeframe="1m", start_dt=eff_start, end_dt=eff_end)
            if base_res.success and not base_res.df.empty:
                base_val = self.validator.validate(base_res.df, min_bars=5, timeframe="1m")
                if base_val.passed:
                    resampled_df = self.resampler.resample(base_val.cleaned_df, "1m", timeframe)
                    res = ProviderFetchResult(
                        success=not resampled_df.empty,
                        provider_name=f"{base_res.provider_name} (resampled 1m->{timeframe})",
                        freshness_status=base_res.freshness_status,
                        df=resampled_df,
                        warnings=base_res.warnings + [f"Resampled {timeframe} candles from validated 1m bars."],
                        latency_ms=base_res.latency_ms,
                    )
                    resampled_from = "1m"

        if not res.success and timeframe == "1wk":
            base_res = self.router.fetch_candles(inst=inst, timeframe="1d", start_dt=eff_start, end_dt=eff_end)
            if base_res.success and not base_res.df.empty:
                base_val = self.validator.validate(base_res.df, min_bars=5, timeframe="1d")
                if base_val.passed:
                    resampled_df = self.resampler.resample(base_val.cleaned_df, "1d", "1wk")
                    res = ProviderFetchResult(
                        success=not resampled_df.empty,
                        provider_name=f"{base_res.provider_name} (resampled 1d->1wk)",
                        freshness_status=base_res.freshness_status,
                        df=resampled_df,
                        warnings=base_res.warnings + ["Resampled 1wk candles from validated 1d bars."],
                        latency_ms=base_res.latency_ms,
                    )
                    resampled_from = "1d"

        if not res.success or res.df.empty:
            fail_meta: Dict[str, object] = {
                "provider_name": res.provider_name,
                "freshness_status": FreshnessStatus.UNAVAILABLE.value,
                "warnings": res.warnings + ([res.error] if res.error else []),
                "resampled_from": resampled_from,
            }
            if update_meta:
                self.last_fetch_meta = fail_meta
            return ValidationReport(
                passed=False,
                cleaned_df=pd.DataFrame(),
                warnings=res.warnings + ([res.error] if res.error else []),
                is_stale=True,
                stale_reason=res.error or "No provider returned market data.",
                allow_signal_generation=False,
                freshness_status=FreshnessStatus.UNAVAILABLE.value,
                fetch_meta=fail_meta,
            )

        report = self.validator.validate(
            res.df,
            min_bars=min_bars,
            timeframe=timeframe,
            now=now_ist,
            enforce_freshness=enforce_freshness,
        )
        report.warnings = res.warnings + report.warnings
        report.source_provider = str(res.provider_name or "")
        report.freshness_status = str(
            getattr(res.freshness_status, "value", res.freshness_status) or ""
        )
        if report.freshness_status.upper() == FreshnessStatus.UNAVAILABLE.value:
            report.is_stale = True
            report.allow_signal_generation = False
            if not report.stale_reason:
                report.stale_reason = "Market data freshness is UNAVAILABLE."

        meta: Dict[str, object] = {
            "provider_name": res.provider_name,
            "freshness_status": res.freshness_status.value,
            "warnings": report.warnings,
            "latency_ms": res.latency_ms,
            "resampled_from": resampled_from,
            "is_stale": report.is_stale,
            "data_age_seconds": report.data_age_seconds,
        }
        report.fetch_meta = meta
        if update_meta:
            self.last_fetch_meta = meta
        return report

    def _bhavcopy_ohlcv_result(
        self,
        symbol: str,
        eff_start: datetime,
        eff_end: datetime,
        min_bars: int,
        timeframe: str,
        now_ist: datetime,
        enforce_freshness: bool,
    ) -> Optional[ProviderFetchResult]:
        """Return a validated daily OHLCV result from the synced Bhavcopy archive, if usable."""
        if self.bhavcopy_store.latest_synced_trade_date() is None:
            return None
        bhav_dfs = self.bhavcopy_store.get_batch_dfs(
            [symbol],
            start_date=eff_start.date().isoformat(),
            end_date=eff_end.date().isoformat(),
        )
        b_df = bhav_dfs.get(symbol)
        if b_df is None or len(b_df) < max(min_bars, 25):
            return None
        b_report = self.validator.validate(
            df=b_df,
            min_bars=min_bars,
            timeframe=timeframe,
            now=now_ist,
            enforce_freshness=enforce_freshness,
        )
        if not b_report.passed or b_report.is_stale:
            return None
        return ProviderFetchResult(
            success=True,
            provider_name="nse_bhavcopy_udiff",
            freshness_status=FreshnessStatus.HISTORICAL_EOD,
            df=b_df,
            warnings=["Served fast from synced NSE UDiFF EOD Bhavcopy archive."],
            latency_ms=0.0,
        )

    @staticmethod
    def _parse_period_days(period: str) -> int:
        if not isinstance(period, str):
            raise ValueError(
                f"period must be a string (e.g. '1y', '6mo', '30d'), got {type(period).__name__}"
            )
        p = period.strip().lower()
        try:
            if p.endswith("mo") and len(p) > 2:
                return max(1, min(3650, int(p[:-2]) * 30))
            if p.endswith("d") and len(p) > 1:
                return max(1, min(3650, int(p[:-1])))
            if p.endswith("y") and len(p) > 1:
                return max(1, min(3650, int(p[:-1]) * 365))
        except ValueError:
            pass
        return 365

    def clear_caches(self, symbols: Optional[List[str]] = None) -> int:
        """Clear in-memory provider caches (e.g., on manual Refresh)."""
        cleared = 0
        for provider in self.router.providers:
            fn = getattr(provider, "clear_cache", None)
            if callable(fn):
                cleared += int(fn(symbols) or 0)
        return cleared

    def _active_batch_provider(self, timeframe: str):
        for provider in self.router.providers:
            if not provider.is_configured():
                continue
            cap = provider.get_capabilities()
            if timeframe not in cap.supported_timeframes:
                continue
            # Skip providers that can only fetch one symbol per call, and keep looking for a
            # provider that can fetch the whole universe in bulk. Returning None here used to
            # force the slow per-symbol path even when a bulk provider was configured.
            if hasattr(provider, "fetch_batch_candles"):
                return provider
        return None

    def fetch_batch_ohlcv(
        self,
        items: List[Tuple[str, str]],
        timeframe: str = "1d",
        period: Optional[str] = None,
        min_bars: int = 20,
        enforce_freshness: bool = False,
        max_workers: int = 6,
    ) -> Dict[Tuple[str, str], ValidationReport]:
        """Fetch and validate OHLCV across multiple (symbol, exchange) pairs in parallel."""
        results: Dict[Tuple[str, str], ValidationReport] = {}
        if not items:
            return results

        # Use bulk multi-ticker provider batching when unmocked and primary active provider supports it
        batch_provider = (
            self._active_batch_provider(timeframe)
            if len(items) > 1 and self.supports_live_batch_fetch
            else None
        )
        if batch_provider is not None:
            now_ist = datetime.now(tz=IST)
            days = self._parse_period_days(period) if period else DEFAULT_LOOKBACK_DAYS.get(timeframe, 365)
            start_dt = now_ist - timedelta(days=days)
            inst_map = {(sym, exch): self.get_instrument_meta(sym, exch) for sym, exch in items}

            # Fast path for daily scans outside live trading session: read NSE EOD bars from SQLite Bhavcopy store
            unmocked_yf_batch = bool(getattr(batch_provider, "batch_downloads_enabled", False))
            bhav_dfs: Dict[str, pd.DataFrame] = {}
            session_status = NSETradingCalendar.get_session_status(now_ist)
            if (
                timeframe == "1d"
                and unmocked_yf_batch
                and session_status != "OPEN"
                and self.bhavcopy_store.latest_synced_trade_date() is not None
            ):
                nse_eq_syms = [
                    inst.symbol
                    for inst in inst_map.values()
                    if inst.exchange == "NSE" and inst.instrument_type == "EQUITY"
                ]
                if nse_eq_syms:
                    bhav_dfs = self.bhavcopy_store.get_batch_dfs(
                        nse_eq_syms, start_date=start_dt.date().isoformat(), end_date=now_ist.date().isoformat()
                    )

            missing_insts: List[UniverseInstrument] = []
            for sym, exch in items:
                inst = inst_map[(sym, exch)]
                b_df = bhav_dfs.get(inst.symbol) if (inst.exchange == "NSE" and inst.instrument_type == "EQUITY") else None
                if b_df is not None and len(b_df) >= max(min_bars, 25):
                    report = self.validator.validate(
                        df=b_df,
                        min_bars=min_bars,
                        timeframe=timeframe,
                        now=now_ist,
                        enforce_freshness=enforce_freshness,
                    )
                    if report.passed and not report.is_stale:
                        report.warnings = ["Served fast from synced NSE UDiFF EOD Bhavcopy archive."] + report.warnings
                        report.source_provider = "nse_bhavcopy_udiff"
                        report.freshness_status = "DELAYED_EOD"
                        results[(sym, exch)] = report
                        continue
                missing_insts.append(inst)

            raw_batch = (
                batch_provider.fetch_batch_candles(
                    instruments=missing_insts,
                    timeframe=timeframe,
                    start_dt=start_dt,
                    end_dt=now_ist,
                )
                if missing_insts
                else {}
            )
            for sym, exch in items:
                if (sym, exch) in results:
                    continue
                inst = inst_map[(sym, exch)]
                res = raw_batch.get((inst.symbol, inst.exchange))
                if res is None or not res.success:
                    results[(sym, exch)] = ValidationReport(
                        passed=False,
                        cleaned_df=pd.DataFrame(),
                        warnings=[res.error or "No batch bars available."] if res else ["No batch response."],
                        is_stale=True,
                        stale_reason="Provider returned no candles.",
                        allow_signal_generation=False,
                        source_provider=str(getattr(res, "provider_name", "") or ""),
                        freshness_status="UNAVAILABLE",
                    )
                else:
                    report = self.validator.validate(
                        df=res.df,
                        min_bars=min_bars,
                        timeframe=timeframe,
                        now=now_ist,
                        enforce_freshness=enforce_freshness,
                    )
                    report.warnings = res.warnings + report.warnings
                    report.source_provider = str(res.provider_name or "")
                    report.freshness_status = str(
                        getattr(res.freshness_status, "value", res.freshness_status) or ""
                    )
                    if report.freshness_status.upper() == FreshnessStatus.UNAVAILABLE.value:
                        report.is_stale = True
                        report.allow_signal_generation = False
                        if not report.stale_reason:
                            report.stale_reason = "Market data freshness is UNAVAILABLE."
                    results[(sym, exch)] = report

            # Fall back to the primary provider router (e.g. Upstox/Kite) for any items
            # that failed or had insufficient bars in the batch fallback (e.g. ^CNXFIN).
            for sym, exch in items:
                if not results[(sym, exch)].passed:
                    fallback_rep = self.fetch_ohlcv(
                        symbol=sym,
                        timeframe=timeframe,
                        exchange=exch,
                        period=period,
                        min_bars=min_bars,
                        enforce_freshness=enforce_freshness,
                        update_meta=False,
                    )
                    if fallback_rep.passed:
                        results[(sym, exch)] = fallback_rep

            for rep in results.values():
                if rep.passed:
                    self.last_fetch_meta = {
                        "provider_name": rep.source_provider or getattr(batch_provider.get_capabilities(), "provider_name", "unknown"),
                        "freshness_status": rep.freshness_status or FreshnessStatus.DELAYED.value,
                        "warnings": rep.warnings,
                    }
                    break
            return results

        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(items)))) as pool:
            futs = {
                pool.submit(
                    self.fetch_ohlcv,
                    symbol=sym,
                    timeframe=timeframe,
                    exchange=exch,
                    period=period,
                    min_bars=min_bars,
                    enforce_freshness=enforce_freshness,
                ): (sym, exch)
                for sym, exch in items
            }
            for fut in as_completed(futs):
                key = futs[fut]
                try:
                    results[key] = fut.result()
                except Exception as exc:
                    results[key] = ValidationReport(
                        passed=False,
                        cleaned_df=pd.DataFrame(),
                        warnings=[str(exc)],
                        is_stale=True,
                        stale_reason="Batch worker failed.",
                        allow_signal_generation=False,
                        freshness_status=FreshnessStatus.UNAVAILABLE.value,
                    )
        return results

    @staticmethod
    def get_market_session_status(now: Optional[datetime] = None) -> str:
        return NSETradingCalendar.get_session_status(now)

    @staticmethod
    def supported_timeframes() -> tuple[str, ...]:
        return SUPPORTED_TIMEFRAMES


_shared_data_engine: Optional[IndianStockDataEngine] = None


def get_shared_data_engine() -> IndianStockDataEngine:
    """Return process-wide shared IndianStockDataEngine singleton."""
    global _shared_data_engine
    if _shared_data_engine is None:
        _shared_data_engine = IndianStockDataEngine()
    return _shared_data_engine
