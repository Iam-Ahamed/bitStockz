"""Pydantic contracts for Watchlists, Saved Screeners, Paper Portfolio, Performance & Dashboard."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.schemas.market_data import MarketOverviewResponse, ProviderCapabilityOut
from app.schemas.screener import ScreenerItem
from app.schemas.signal import HorizonType, SignalAction, SignalOut


class WatchlistStockItem(BaseModel):
    symbol: str
    exchange: str = "NSE"
    name: Optional[str] = None
    sector: Optional[str] = None
    last_price: Optional[float] = None
    change_pct: Optional[float] = None
    added_at: str


class WatchlistOut(BaseModel):
    id: str
    name: str
    stocks: List[WatchlistStockItem] = Field(default_factory=list)
    created_at: str


class WatchlistCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)


class WatchlistStockRequest(BaseModel):
    watchlist_id: str = "default"
    symbol: str = Field(..., min_length=1, max_length=32)
    exchange: str = Field("NSE", pattern="^(NSE|BSE)$")


class SavedScreenerOut(BaseModel):
    id: str
    name: str
    filters: Dict[str, Any]
    created_at: str


class SavedScreenerCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    filters: Dict[str, Any] = Field(default_factory=dict)


class PaperTradeOpenRequest(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=32, pattern=r"^[A-Za-z0-9._&-]{1,32}$")
    exchange: str = Field("NSE", pattern="^(NSE|BSE)$")
    side: str = Field("BUY", pattern="^(BUY|SELL)$")
    horizon: HorizonType = HorizonType.SHORT_TERM
    strategy_name: str = Field("MANUAL_PAPER_ENTRY", max_length=80)
    signal_id: Optional[str] = Field(None, max_length=100)
    entry_price: float = Field(..., gt=0, le=10_000_000)
    quantity: int = Field(..., ge=1, le=1_000_000)
    stop_loss: Optional[float] = Field(None, gt=0, le=10_000_000)
    target_1: Optional[float] = Field(None, gt=0, le=10_000_000)
    notes: str = Field("", max_length=300)


class PaperTradeCloseRequest(BaseModel):
    exit_price: Optional[float] = Field(None, gt=0)
    exit_reason: str = "MANUAL_CLOSE"


class PaperTradeOut(BaseModel):
    trade_id: str
    signal_id: Optional[str] = None
    symbol: str
    exchange: str
    side: str
    horizon: str
    strategy_name: str
    regime_at_entry: str
    entry_price: float
    current_price: Optional[float] = None
    exit_price: Optional[float] = None
    quantity: int
    stop_loss: Optional[float] = None
    target_1: Optional[float] = None
    allocated_capital_inr: float
    risk_to_stop_inr: float
    entry_cost_inr: float = 0.0
    exit_cost_inr: float = 0.0
    total_execution_cost_inr: float = 0.0
    gross_pnl_inr: Optional[float] = None
    unrealized_pnl_inr: Optional[float] = None
    realized_pnl_inr: Optional[float] = None
    return_pct: Optional[float] = None
    status: str  # OPEN | CLOSED
    exit_reason: Optional[str] = None
    opened_at: str
    closed_at: Optional[str] = None
    notes: str = ""


class PortfolioExposureOut(BaseModel):
    initial_capital_inr: float
    available_cash_inr: float
    invested_capital_inr: float
    exposure_pct: float
    total_risk_to_stops_inr: float
    risk_allocation_pct: float
    open_positions_count: int
    closed_trades_count: int
    unrealized_pnl_inr: float
    realized_pnl_inr: float
    sector_exposure: Dict[str, float] = Field(default_factory=dict)


class PortfolioSummaryResponse(BaseModel):
    watchlists: List[WatchlistOut] = Field(default_factory=list)
    saved_stocks: List[WatchlistStockItem] = Field(default_factory=list)
    open_trades: List[PaperTradeOut] = Field(default_factory=list)
    closed_trades: List[PaperTradeOut] = Field(default_factory=list)
    exposure: PortfolioExposureOut
    signal_history: List[SignalOut] = Field(default_factory=list)


class MonthlyPerfRow(BaseModel):
    month: str
    trades: int
    win_rate_pct: float
    return_pct: float
    pnl: float


class StrategyPerfRow(BaseModel):
    strategy_name: str
    trades: int
    win_rate_pct: float
    avg_return_pct: float
    profit_factor: float
    total_pnl: float


class RegimePerfRow(BaseModel):
    regime: str
    trades: int
    win_rate_pct: float
    avg_return_pct: float
    pnl: float


class PerformanceMetricsBlock(BaseModel):
    source_label: str  # "Historical Walk-Forward Backtest" | "Live Paper Trading Ledger"
    bars_evaluated: int = 0
    total_trades: int = 0
    win_rate_pct: float = 0.0
    profit_factor: float = 0.0
    expectancy_pct: float = 0.0
    max_drawdown_pct: float = 0.0
    avg_return_pct: float = 0.0
    avg_loss_pct: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    avg_winning_trade_pct: float = 0.0
    avg_holding_bars: float = 0.0
    max_consecutive_losses: int = 0
    independent_trades: int = 0
    gross_return_pct: float = 0.0
    total_execution_costs_inr: float = 0.0
    cost_breakdown: Dict[str, float] = Field(default_factory=dict)
    gap_through_stop_count: int = 0
    total_return_pct: float = 0.0
    monthly_performance: List[MonthlyPerfRow] = Field(default_factory=list)
    strategy_performance: List[StrategyPerfRow] = Field(default_factory=list)
    regime_performance: List[RegimePerfRow] = Field(default_factory=list)
    note: str = ""


class PerformanceSummaryResponse(BaseModel):
    symbol: str
    horizon: HorizonType
    generated_at_iso: str
    backtested: PerformanceMetricsBlock
    paper_trading: PerformanceMetricsBlock
    live_vs_backtest_comparison: Dict[str, Any] = Field(default_factory=dict)


class PositionSizeRequest(BaseModel):
    capital_inr: float = Field(..., gt=0)
    risk_pct: float = Field(..., gt=0, le=10.0)
    entry_price: float = Field(..., gt=0)
    stop_loss: float = Field(..., gt=0)
    symbol: str = "RELIANCE"
    exchange: str = Field("NSE", pattern="^(NSE|BSE)$")
    mode: str = Field("DELIVERY", pattern="^(DELIVERY|INTRADAY)$")


class ValidationRunRequest(BaseModel):
    symbol: str = Field("RELIANCE", pattern=r"^[A-Za-z0-9._&-]{1,32}$")
    exchange: str = Field("NSE", pattern="^(NSE|BSE)$")
    horizon: HorizonType = HorizonType.SHORT_TERM
    timeframe: str = Field("1d", pattern="^(1m|3m|5m|15m|30m|1h|1d|1wk)$")
    strategy_name: Optional[str] = Field(None, max_length=80)
    min_net_expectancy_pct: float = Field(0.05, ge=-10.0, le=20.0)
    min_oos_return_pct: float = Field(0.0, ge=-50.0, le=100.0)
    max_drawdown_pct: float = Field(18.0, ge=1.0, le=90.0)
    min_regime_stability_ratio: float = Field(0.40, ge=0.0, le=1.0)
    min_independent_trades: int = Field(12, ge=1, le=200)
    max_top2_trade_profit_share: float = Field(0.55, ge=0.1, le=1.0)
    require_paper_confirmation: bool = False
    cost_mode: Optional[str] = Field(None, pattern="^(DELIVERY|INTRADAY)$")
    brokerage_pct: float = Field(0.0003, ge=0.0, le=0.05)
    brokerage_cap_inr: float = Field(20.0, ge=0.0, le=500.0)
    half_spread_bps: float = Field(2.0, ge=0.0, le=200.0)
    base_slippage_bps: float = Field(3.0, ge=0.0, le=200.0)


class OptimizeRunRequest(ValidationRunRequest):
    n_trials: int = Field(16, ge=5, le=60)


class DashboardSummaryResponse(BaseModel):
    overview: MarketOverviewResponse
    providers: List[ProviderCapabilityOut]
    top_bullish: List[ScreenerItem] = Field(default_factory=list)
    top_bearish: List[ScreenerItem] = Field(default_factory=list)
    short_term_signals: List[ScreenerItem] = Field(default_factory=list)
    intraday_opportunities: List[ScreenerItem] = Field(default_factory=list)
    swing_opportunities: List[ScreenerItem] = Field(default_factory=list)
    unusual_volume_stocks: List[ScreenerItem] = Field(default_factory=list)
    recent_alerts: List[Dict[str, Any]] = Field(default_factory=list)
    # True while the background intraday and swing scans are still running.
    horizons_pending: bool = False
    # True while the background short-term preview scan is still running.
    signals_pending: bool = False
    generated_at_iso: str


class DashboardHorizonsResponse(BaseModel):
    """Light dashboard response for polling the intraday and swing lists."""

    universe: str
    intraday_opportunities: List[ScreenerItem] = Field(default_factory=list)
    swing_opportunities: List[ScreenerItem] = Field(default_factory=list)
    horizons_pending: bool = False
    generated_at_iso: str


class DashboardSignalsResponse(BaseModel):
    """Light dashboard response for polling the short-term preview lists."""

    universe: str
    top_bullish: List[ScreenerItem] = Field(default_factory=list)
    top_bearish: List[ScreenerItem] = Field(default_factory=list)
    short_term_signals: List[ScreenerItem] = Field(default_factory=list)
    unusual_volume_stocks: List[ScreenerItem] = Field(default_factory=list)
    signals_pending: bool = False
    generated_at_iso: str
