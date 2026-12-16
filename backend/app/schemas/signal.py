"""Signal, Risk, MTF, Backtest, and Full Analysis Pydantic schemas."""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

# Attached to every signal payload: this system is decision support, never an order router.
SIGNAL_DISCLAIMER = (
    "Decision-support research only. Not investment advice and not an execution instruction; "
    "signals are generated from historical/EOD data, carry model and data risk, and "
    "automated trading is disabled in this platform."
)


class HorizonType(str, Enum):
    SCALPING = "scalping"
    INTRADAY = "intraday"
    SHORT_TERM = "short_term"
    SWING = "swing"


class SignalAction(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    WAIT = "WAIT"


class RiskPlanOut(BaseModel):
    """Capital-protection-first risk & position sizing plan."""

    approved: bool
    rejection_reason: Optional[str] = None
    risk_reasons: List[str] = Field(default_factory=list)
    risk_warnings: List[str] = Field(default_factory=list)
    position_size_multiplier: float = 1.0
    strategy_id: Optional[str] = None
    entry_type: Optional[str] = None  # BREAKOUT | PULLBACK | WATCH
    limit_entry_price: Optional[float] = None
    capped_at_htf_level: Optional[float] = None
    entry_price: float
    entry_zone: List[float] = Field(default_factory=list)
    stop_loss: Optional[float] = None
    target_1: Optional[float] = None
    target_2: Optional[float] = None
    target_3: Optional[float] = None
    risk_reward_ratio: Optional[float] = None
    expected_return_pct: Optional[float] = None
    risk_pct_to_stop: Optional[float] = None
    suggested_quantity: int = 0
    capital_allocated_inr: float = 0.0
    max_loss_inr: float = 0.0


class MTFAlignmentItem(BaseModel):
    """Single timeframe trend, role & structure alignment state."""

    timeframe: str
    role: Optional[str] = None
    bias: str  # BULLISH | BEARISH | NEUTRAL
    structure: Optional[str] = None
    rsi_14: Optional[float] = None
    adx_14: Optional[float] = None
    volume_state: Optional[str] = None
    above_ema_21: Optional[bool] = None
    weight: Optional[float] = None
    score: float


class SignalOut(BaseModel):
    """Explainable trading signal with duplicate control, calibration & component attribution."""

    signal_id: Optional[str] = None
    symbol: str
    company_name: Optional[str] = None
    exchange: str
    horizon: HorizonType
    timeframe: str
    action: SignalAction
    decision_tier: str = "WAIT"  # BUY | SELL | IDEA | WAIT
    idea_direction: Optional[str] = None
    strategy_id: Optional[str] = None
    strategy_name: Optional[str] = None
    blocking_reasons: List[str] = Field(default_factory=list)
    entry_type: Optional[str] = None  # BREAKOUT | PULLBACK | WATCH
    entry_quality_gates: List[Dict[str, Any]] = Field(default_factory=list)
    beta_adjusted_alpha_pct: Optional[float] = None
    market_beta: Optional[float] = None
    quality_level: str = "Moderate-quality setup"
    confidence_score: float = Field(..., ge=0.0, le=100.0)
    composite_score: float = Field(..., ge=-100.0, le=100.0)
    ml_probability: Optional[float] = Field(None, ge=0.0, le=1.0)
    prob_target1_before_sl: Optional[float] = Field(None, ge=0.0, le=1.0)
    prediction_uncertainty: Optional[float] = None
    model_agreement: Optional[float] = None
    evidence_sample_size: Optional[int] = None
    evidence_ci_low_pct: Optional[float] = None
    evidence_ci_high_pct: Optional[float] = None
    model_version: Optional[str] = None
    model_scope: Optional[str] = None
    expected_holding_period: Optional[str] = None
    sector_strength_pct: Optional[float] = None
    relative_strength_pct: Optional[float] = None
    mtf_alignment_summary: Optional[str] = None
    regime: str
    risk_plan: RiskPlanOut
    rationale: List[str]
    component_scores: Dict[str, float]
    shap_drivers: Dict[str, float]
    invalidation_condition: Optional[str] = None
    signal_status: str = "ACTIVE"
    # Arbitration audit: the one adjudicated decision plus every stage that passed or blocked.
    reasons_pass: List[str] = Field(default_factory=list)
    reasons_block: List[str] = Field(default_factory=list)
    stage_trace: List[Dict[str, Any]] = Field(default_factory=list)
    lifecycle_state: Optional[str] = None
    lifecycle_history: List[str] = Field(default_factory=list)
    disclaimer: str = SIGNAL_DISCLAIMER
    is_duplicate: bool = False
    is_delayed_data: bool = False
    is_stale: bool = False
    data_freshness_label: str = "LIVE"
    last_data_update: Optional[str] = None
    expires_at: Optional[datetime] = None
    generated_at: datetime


class BacktestSummaryOut(BaseModel):
    """Empirical backtest performance summary on actual historical bars."""

    bars_evaluated: int
    total_trades: int
    win_rate_pct: float
    total_return_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    profit_factor: float


class ChartMarkerOut(BaseModel):
    """Confirmed BOS/CHoCH/MSS marker for TradingView Lightweight Charts."""

    time: int
    price: float
    label: str
    direction: str  # BULLISH | BEARISH
    confirmed: bool = True


class ChartZoneOut(BaseModel):
    """Confirmed FVG or Order Block zone bounds."""

    low: float
    high: float
    midpoint: Optional[float] = None
    label: str
    direction: str
    time: int
    confirmed: bool = True


class ChartLevelOut(BaseModel):
    """Confirmed Support/Resistance or Liquidity price level."""

    price: float
    label: str
    level_type: str
    touches: int = 1
    role_reversal: bool = False
    confirmed: bool = True


class ChartPointOut(BaseModel):
    """Time-value point for indicator line overlays (e.g. Anchored VWAP)."""

    time: int
    value: float


class ChartOverlaysOut(BaseModel):
    """Strictly confirmed chart overlays rendered on TradingView Lightweight Charts."""

    bos_choch_markers: List[ChartMarkerOut] = Field(default_factory=list)
    liquidity_zones: List[ChartLevelOut] = Field(default_factory=list)
    fvg_zones: List[ChartZoneOut] = Field(default_factory=list)
    order_blocks: List[ChartZoneOut] = Field(default_factory=list)
    support_resistance: List[ChartLevelOut] = Field(default_factory=list)
    anchored_vwap: List[ChartPointOut] = Field(default_factory=list)


class StrategySetupOut(BaseModel):
    """Scored strategy detection output with empirical historical performance."""

    strategy_name: str
    detection_timestamp: str
    timeframe: str
    direction: str
    confirmed: bool
    confidence_score: float
    entry_condition: str
    entry_price: float
    invalidating_condition: str
    stop_loss_reference: float
    target_reference: float
    target_2_reference: float
    volume_confirmation: bool
    higher_timeframe_confirmation: bool
    historical_performance: Dict[str, Any] = Field(default_factory=dict)
    horizon: str = "general"
    expected_holding_period: str = "2-7 trading days"
    expected_return_pct: float = 0.0
    risk_reward_ratio: float = 0.0
    stop_loss_distance_pct: float = 0.0
    target_probability: Optional[float] = None
    execution_feasibility: Optional[Dict[str, Any]] = None
    short_term_evaluation: Optional[Dict[str, Any]] = None
    selection_score: float = 0.0


class StockAnalysisResponse(BaseModel):
    """Complete multi-engine quantitative intelligence report for a stock."""

    symbol: str
    exchange: str
    horizon: HorizonType
    timeframe: str
    last_price: float
    data_bars: int
    technical: Dict[str, Any]
    price_action: Dict[str, Any]
    smc: Dict[str, Any]
    ict: Dict[str, Any]
    ml_prediction: Dict[str, Any]
    mtf_alignment: List[MTFAlignmentItem]
    full_mtf_alignment: List[MTFAlignmentItem] = Field(default_factory=list)
    mtf_weighted_score: float = 0.0
    mtf_alignment_quality: str = "NEUTRAL_CONSOLIDATION"
    signal: SignalOut
    selected_strategy: Optional[StrategySetupOut] = None
    strategy_selection_rationale: List[str] = Field(default_factory=list)
    confirmed_strategies: List[StrategySetupOut] = Field(default_factory=list)
    unconfirmed_watch: List[StrategySetupOut] = Field(default_factory=list)
    chart_overlays: Optional[ChartOverlaysOut] = None
    backtest_summary: Optional[BacktestSummaryOut] = None
    catalyst_analysis: Optional[Dict[str, Any]] = None
