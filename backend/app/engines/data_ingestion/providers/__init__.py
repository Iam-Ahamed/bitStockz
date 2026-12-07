"""Indian market data provider adapters package."""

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
from app.engines.data_ingestion.providers.router import MarketDataProviderRouter
from app.engines.data_ingestion.providers.upstox import UpstoxProvider
from app.engines.data_ingestion.providers.yfinance_fallback import YFinanceFallbackProvider

__all__ = [
    "FreshnessStatus",
    "MarketDataProvider",
    "ProviderCapabilities",
    "ProviderFetchResult",
    "KiteConnectProvider",
    "UpstoxProvider",
    "AngelSmartAPIProvider",
    "DhanProvider",
    "UDiFFBhavcopyProvider",
    "YFinanceFallbackProvider",
    "MarketDataProviderRouter",
]
