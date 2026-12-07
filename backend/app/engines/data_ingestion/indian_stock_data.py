"""Indian Stock Data Engine orchestrating universe, providers, MTF resampling & validation."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

from app.core.logging import get_logger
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

    def __init__(
        self,
        validator: Optional[MarketDataValidator] = None,
        registry: Optional[InstrumentMasterRegistry] = None,
        router: Optional[MarketDataProviderRouter] = None,
        resampler: Optional[MultiTimeframeResampler] = None,
    ) -> None:
        self.validator = validator or MarketDataValidator()
        self.registry = registry or InstrumentMasterRegistry()
        self.router = router or MarketDataProviderRouter()
        self.resampler = resampler or MultiTimeframeResampler()
        self.last_fetch_meta: Dict[str, object] = {}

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

        # Attempt direct fetch first; if timeframe (e.g. 3m or 1wk) isn't native, resample
        res = self.router.fetch_candles(inst=inst, timeframe=timeframe, start_dt=eff_start, end_dt=eff_end)
        resampled_from: Optional[str] = None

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
            self.last_fetch_meta = {
                "provider_name": res.provider_name,
                "freshness_status": FreshnessStatus.UNAVAILABLE.value,
                "warnings": res.warnings + ([res.error] if res.error else []),
                "resampled_from": resampled_from,
            }
            return ValidationReport(
                passed=False,
                cleaned_df=pd.DataFrame(),
                warnings=res.warnings + ([res.error] if res.error else []),
                is_stale=True,
                stale_reason=res.error or "No provider returned market data.",
                allow_signal_generation=False,
            )

        report = self.validator.validate(
            res.df,
            min_bars=min_bars,
            timeframe=timeframe,
            now=now_ist,
            enforce_freshness=enforce_freshness,
        )
        report.warnings = res.warnings + report.warnings

        self.last_fetch_meta = {
            "provider_name": res.provider_name,
            "freshness_status": res.freshness_status.value,
            "warnings": report.warnings,
            "latency_ms": res.latency_ms,
            "resampled_from": resampled_from,
            "is_stale": report.is_stale,
            "data_age_seconds": report.data_age_seconds,
        }
        return report

    @staticmethod
    def _parse_period_days(period: str) -> int:
        p = (period or "").strip().lower()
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
