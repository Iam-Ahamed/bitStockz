"""Provider Registry & Failover Router selecting configured Indian market data sources."""

from datetime import datetime
from typing import Dict, List, Optional

from app.core.logging import get_logger
from app.engines.data_ingestion.providers.angel_smartapi import AngelSmartAPIProvider
from app.engines.data_ingestion.providers.base import (
    FreshnessStatus,
    MarketDataProvider,
    ProviderCapabilities,
    ProviderFetchResult,
)
from app.engines.data_ingestion.providers.bhavcopy_udiff import UDiFFBhavcopyProvider
from app.engines.data_ingestion.providers.dhan import DhanProvider
from app.engines.data_ingestion.providers.kite_connect import KiteConnectProvider
from app.engines.data_ingestion.providers.upstox import UpstoxProvider
from app.engines.data_ingestion.providers.yfinance_fallback import YFinanceFallbackProvider
from app.engines.data_ingestion.universe import UniverseInstrument

logger = get_logger(__name__)


class MarketDataProviderRouter:
    """Orchestrates provider priority, capability checks, failover, and error reporting."""

    def __init__(self, providers: Optional[List[MarketDataProvider]] = None) -> None:
        self.providers: List[MarketDataProvider] = providers or [
            KiteConnectProvider(),
            UpstoxProvider(),
            DhanProvider(),
            AngelSmartAPIProvider(),
            UDiFFBhavcopyProvider(),
            YFinanceFallbackProvider(),
        ]

    def list_capabilities(self) -> List[Dict[str, object]]:
        """Return verified capabilities & configuration status for every registered provider."""
        rows: List[Dict[str, object]] = []
        for provider in self.providers:
            cap: ProviderCapabilities = provider.get_capabilities()
            rows.append(
                {
                    "provider_name": cap.provider_name,
                    "display_name": cap.display_name,
                    "configured": provider.is_configured(),
                    "freshness_class": cap.freshness_class.value,
                    "supported_timeframes": list(cap.supported_timeframes),
                    "resampled_timeframes": list(cap.resampled_timeframes),
                    "max_days_per_request": cap.max_days_per_request,
                    "rate_limit_per_sec": cap.rate_limit_per_sec,
                    "rate_limit_per_min": cap.rate_limit_per_min,
                    "market_depth_levels": cap.market_depth_levels,
                    "supports_delivery_data": cap.supports_delivery_data,
                    "supports_open_interest": cap.supports_open_interest,
                    "historical_depth_notes": cap.historical_depth_notes,
                    "docs_reference": cap.docs_reference,
                }
            )
        return rows

    @staticmethod
    def _token_for_provider(provider_name: str, inst: UniverseInstrument) -> Optional[str]:
        if provider_name == "kite_connect":
            return inst.kite_token
        if provider_name == "upstox_v3":
            if inst.upstox_instrument_key:
                return inst.upstox_instrument_key
            if inst.instrument_type == "EQUITY" and inst.isin:
                prefix = "BSE_EQ" if inst.exchange.upper() == "BSE" else "NSE_EQ"
                return f"{prefix}|{inst.isin.strip()}"
            return None
        if provider_name == "angel_smartapi":
            return inst.angel_token
        if provider_name == "dhan_v2":
            return inst.dhan_security_id
        if provider_name == "yfinance_delayed":
            return inst.yahoo_symbol
        return inst.symbol

    def fetch_candles(
        self,
        inst: UniverseInstrument,
        timeframe: str,
        start_dt: datetime,
        end_dt: datetime,
    ) -> ProviderFetchResult:
        """Attempt configured providers in priority order and record any failed provider warnings."""
        failed_warnings: List[str] = []

        for provider in self.providers:
            cap = provider.get_capabilities()
            if not provider.is_configured():
                continue
            if timeframe not in cap.supported_timeframes:
                continue

            token = self._token_for_provider(cap.provider_name, inst)
            res = provider.fetch_historical_candles(
                symbol=inst.symbol,
                timeframe=timeframe,
                start_dt=start_dt,
                end_dt=end_dt,
                exchange=inst.exchange,
                instrument_token=token,
            )
            if res.success and not res.df.empty:
                res.warnings = failed_warnings + res.warnings
                return res

            msg = f"{cap.display_name} failed: {res.error or 'empty response'}"
            failed_warnings.append(msg)
            logger.warning("provider_attempt_failed", provider=cap.provider_name, symbol=inst.symbol, error=res.error)

        return ProviderFetchResult(
            success=False,
            provider_name="none",
            freshness_status=FreshnessStatus.UNAVAILABLE,
            warnings=failed_warnings,
            error="All configured market data providers failed or do not support this timeframe.",
        )
