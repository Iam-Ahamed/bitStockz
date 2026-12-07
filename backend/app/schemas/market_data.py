"""Market data, provenance, India intelligence, and incremental refresh Pydantic contracts."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class InstrumentOut(BaseModel):
    """NSE/BSE equity or index metadata with tokens, restrictions & latest price snapshot."""

    symbol: str
    yahoo_symbol: str
    name: str
    exchange: str
    sector: Optional[str] = None
    instrument_type: str = "EQUITY"
    isin: Optional[str] = None
    tick_size: float = 0.05
    lot_size: int = 1
    index_memberships: List[str] = Field(default_factory=list)
    surveillance_tier: str = "NONE"
    fno_ban_active: bool = False
    last_price: Optional[float] = None
    change_pct: Optional[float] = None
    volume: Optional[int] = None


class CandleOut(BaseModel):
    """OHLCV candlestick bar formatted for TradingView Lightweight Charts."""

    time: int  # Unix epoch seconds
    timestamp_iso: str
    open: float
    high: float
    low: float
    close: float
    volume: int
    ema_9: Optional[float] = None
    ema_21: Optional[float] = None
    ema_50: Optional[float] = None
    vwap: Optional[float] = None
    rsi_14: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_hist: Optional[float] = None
    adx_14: Optional[float] = None
    atr_14: Optional[float] = None
    delivery_pct: Optional[float] = None
    open_interest: Optional[int] = None


class DataQualityOut(BaseModel):
    """Data Quality Engine inspection summary attached to every OHLCV response."""

    validation_passed: bool
    is_stale: bool = False
    stale_reason: Optional[str] = None
    data_age_seconds: Optional[float] = None
    allow_signal_generation: bool = True
    dropped_rows: int = 0
    duplicate_rows_removed: int = 0
    missing_candles_estimated: int = 0
    abnormal_volume_bars: int = 0
    warnings: List[str] = Field(default_factory=list)


class OHLCVResponse(BaseModel):
    """Validated OHLCV series response with provenance & freshness metadata."""

    symbol: str
    exchange: str
    timeframe: str
    bars_count: int
    data_source: str
    freshness_status: str = "DELAYED"  # LIVE | DELAYED | HISTORICAL_EOD | UNAVAILABLE
    last_successful_update: Optional[str] = None
    validation_passed: bool
    validation_warnings: List[str]
    quality: Optional[DataQualityOut] = None
    candles: List[CandleOut]


class BenchmarkPulse(BaseModel):
    """Index benchmark pulse (e.g. NIFTY 50, BANKNIFTY, INDIAVIX)."""

    symbol: str
    name: str
    last_price: Optional[float] = None
    change_pct: Optional[float] = None


class SectorPerformanceOut(BaseModel):
    """Sectoral index performance snapshot."""

    symbol: str
    sector: str
    last_price: Optional[float] = None
    change_pct: Optional[float] = None


class IndiaDatasetStatusOut(BaseModel):
    """Availability & provenance metadata for an India-specific dataset."""

    dataset_key: str
    title: str
    source: str
    update_frequency: str
    availability_status: str
    last_updated: Optional[str] = None
    summary: Optional[Dict[str, Any]] = None
    notes: str


class MarketOverviewResponse(BaseModel):
    """Broad Indian market intelligence overview with explicit data provenance."""

    market_status: str
    ist_timestamp: str
    ict_killzone: str
    regime: str
    volatility_annualized_pct: float
    india_vix: Optional[float] = None
    india_vix_change_pct: Optional[float] = None
    trend_strength_adx: float
    breadth_advancing_pct: float
    advance_decline_ratio: Optional[float] = None
    risk_appetite_score: float
    data_source: str = "yfinance_delayed"
    freshness_status: str = "DELAYED"
    last_successful_update: Optional[str] = None
    failed_provider_warnings: List[str] = Field(default_factory=list)
    benchmarks: List[BenchmarkPulse]
    sector_performance: List[SectorPerformanceOut] = Field(default_factory=list)
    india_datasets: List[IndiaDatasetStatusOut] = Field(default_factory=list)
    notes: List[str]


class ProviderCapabilityOut(BaseModel):
    """Verified capability summary for an Indian market data provider."""

    provider_name: str
    display_name: str
    configured: bool
    freshness_class: str
    supported_timeframes: List[str]
    resampled_timeframes: List[str]
    max_days_per_request: Dict[str, int]
    rate_limit_per_sec: float
    rate_limit_per_min: int
    market_depth_levels: int
    supports_delivery_data: bool
    supports_open_interest: bool
    historical_depth_notes: str
    docs_reference: str


class RefreshRequest(BaseModel):
    """Request payload for incremental market data refresh."""

    symbols: Optional[List[str]] = Field(default=None, max_length=60)
    timeframes: List[str] = Field(default_factory=lambda: ["1d"], max_length=8)
    exchange: str = Field("NSE", pattern="^(NSE|BSE)$")
    recalculate_signals: bool = True


class RefreshSymbolResult(BaseModel):
    """Incremental refresh result for a single symbol/timeframe pair."""

    symbol: str
    timeframe: str
    bars_fetched: int
    bars_persisted: int
    resampled_timeframes: List[str] = Field(default_factory=list)
    data_source: str
    freshness_status: str
    is_stale: bool
    data_age_seconds: Optional[float] = None
    warnings: List[str] = Field(default_factory=list)


class RefreshResponse(BaseModel):
    """Summary returned by POST /api/v1/market/refresh."""

    last_successful_update: str
    market_status: str
    data_source: str
    freshness_status: str
    cache_keys_invalidated: int
    signals_recalculated: int
    failed_provider_warnings: List[str] = Field(default_factory=list)
    results: List[RefreshSymbolResult] = Field(default_factory=list)
