"""Market data source contract used for explicit dependency injection.

Replaces the ``IndianStockDataEngine.fetch_ohlcv.__func__`` identity sniffing that was
used to detect mocks: callers now ask the source what it supports instead of guessing
from the bound method object.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol, Tuple, runtime_checkable


@runtime_checkable
class MarketDataSource(Protocol):
    """Minimal contract the signal pipeline needs from a data engine."""

    supports_live_batch_fetch: bool

    @property
    def resampler(self) -> Any: ...

    @property
    def registry(self) -> Any: ...

    @property
    def last_fetch_meta(self) -> Dict[str, Any]: ...

    def get_instrument_meta(self, symbol: str, exchange: str = "NSE") -> Any: ...

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1d",
        exchange: str = "NSE",
        period: Optional[str] = None,
        min_bars: int = 20,
        enforce_freshness: bool = False,
        **kwargs: Any,
    ) -> Any: ...

    def fetch_batch_ohlcv(
        self,
        items: List[Tuple[str, str]],
        timeframe: str = "1d",
        period: Optional[str] = None,
        min_bars: int = 20,
        enforce_freshness: bool = False,
        max_workers: int = 6,
    ) -> Dict[Tuple[str, str], Any]: ...


def supports_live_batch_fetch(source: Any) -> bool:
    """True only when the injected source declares real bulk-fetch capability."""
    return bool(getattr(source, "supports_live_batch_fetch", False))
