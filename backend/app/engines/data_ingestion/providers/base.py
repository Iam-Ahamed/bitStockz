"""Provider-independent market data interfaces, capability contracts, rate limiters & retries."""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from threading import Lock
from typing import Callable, Dict, List, Optional, TypeVar

import httpx
import pandas as pd

T = TypeVar("T")


class FreshnessStatus(str, Enum):
    LIVE = "LIVE"
    DELAYED = "DELAYED"
    HISTORICAL_EOD = "HISTORICAL_EOD"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass(frozen=True)
class ProviderCapabilities:
    """Explicitly documents each provider's verified timeframe, depth, and rate limits."""

    provider_name: str
    display_name: str
    supported_timeframes: tuple[str, ...]
    resampled_timeframes: tuple[str, ...]
    max_days_per_request: Dict[str, int]
    historical_depth_notes: str
    rate_limit_per_sec: float
    rate_limit_per_min: int
    market_depth_levels: int
    supports_delivery_data: bool
    supports_open_interest: bool
    requires_credentials: bool
    freshness_class: FreshnessStatus
    docs_reference: str


@dataclass
class ProviderFetchResult:
    """Standardized return envelope from any Indian market data provider."""

    success: bool
    provider_name: str
    freshness_status: FreshnessStatus
    df: pd.DataFrame = field(default_factory=pd.DataFrame)
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None
    depth: Optional[Dict[str, object]] = None
    latency_ms: float = 0.0


class SlidingWindowRateLimiter:
    """Thread-safe request spacing throttle respecting per-second provider caps."""

    def __init__(self, requests_per_second: float) -> None:
        self.min_interval = 1.0 / max(requests_per_second, 0.1)
        self._lock = Lock()
        self._last_ts = 0.0

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self.min_interval - (now - self._last_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_ts = time.monotonic()


def execute_with_retry(
    fn: Callable[[], T],
    max_attempts: int = 3,
    base_delay_sec: float = 0.4,
) -> T:
    """Retry transient network/429/5xx errors; fail fast on non-retryable 4xx client errors."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except httpx.HTTPStatusError as exc:
            last_exc = exc
            if exc.response is not None and exc.response.status_code in {400, 401, 403, 404}:
                raise
            if attempt < max_attempts - 1:
                time.sleep(base_delay_sec * (2**attempt))
        except Exception as exc:
            last_exc = exc
            if attempt < max_attempts - 1:
                time.sleep(base_delay_sec * (2**attempt))
    if last_exc is None:  # unreachable in practice; never use ``assert`` in production code
        raise RuntimeError("Retry loop exited without capturing an exception.")
    raise last_exc


class MarketDataProvider(ABC):
    """Abstract contract for all Indian equity & index data providers."""

    @abstractmethod
    def get_capabilities(self) -> ProviderCapabilities:
        """Return verified API capabilities and limits."""

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when required credentials or local archives are present."""

    @abstractmethod
    def fetch_historical_candles(
        self,
        symbol: str,
        timeframe: str,
        start_dt: datetime,
        end_dt: datetime,
        exchange: str = "NSE",
        instrument_token: Optional[str] = None,
    ) -> ProviderFetchResult:
        """Fetch OHLCV (+ optional OI/delivery) for [start_dt, end_dt] in IST/UTC."""

    def fetch_live_quote(
        self,
        symbol: str,
        exchange: str = "NSE",
        instrument_token: Optional[str] = None,
    ) -> Optional[Dict[str, object]]:
        """Fetch live LTP/volume/depth when supported by provider."""
        return None
