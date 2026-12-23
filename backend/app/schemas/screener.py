"""Stock screener Pydantic schemas covering 16 categories, filters, ranking & final signals."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.schemas.signal import SIGNAL_DISCLAIMER, HorizonType, SignalAction


class ScreenerScanRequest(BaseModel):
    """POST request supporting custom watchlists and multi-criteria filtering."""

    horizon: HorizonType = HorizonType.SHORT_TERM
    universe: str = "ALL"  # ALL | NIFTY50 | NIFTY100 | NIFTY200 | NIFTY500 | MIDCAP | SMALLCAP | BSE | CUSTOM
    custom_symbols: Optional[List[str]] = None
    category: Optional[str] = None
    action: Optional[SignalAction] = None
    sector: Optional[str] = None
    market_cap: Optional[str] = None  # LARGE_CAP | MID_CAP | SMALL_CAP
    strategy: Optional[str] = None
    holding_period: Optional[str] = None
    regime: Optional[str] = None
    min_expected_return: Optional[float] = None
    min_rr: Optional[float] = None
    min_reliability: Optional[float] = None
    min_rel_volume: Optional[float] = None
    preset: Optional[str] = None  # INTRADAY_MOMENTUM | BREAKOUT_WATCH | PULLBACK_BUYS | MEAN_REVERSION | SWING_LEADERS | HIGH_PROBABILITY_ONLY
    limit: int = Field(16, ge=1, le=30)


class ExcludedStockOut(BaseModel):
    """Stock filtered out by eligibility / liquidity / data-quality checks."""

    symbol: str
    exchange: str
    reason: str


class ScreenerItem(BaseModel):
    """Full explainable AI stock recommendation & signal record."""

    signal_id: str
    symbol: str
    name: str
    exchange: str
    sector: Optional[str] = None
    market_cap_tier: str = "LARGE_CAP"
    last_price: float
    change_pct: float
    action: SignalAction
    decision_tier: str = "WAIT"  # BUY | SELL | IDEA | WAIT
    near_miss_score: int = 0
    failed_gate: Optional[str] = None
    horizon: HorizonType
    strategy_name: str
    quality_level: str

    # Risk-adjusted ranking score (explicitly distinct from calibrated probabilities)
    ranking_score: float
    expected_value_pct: Optional[float] = None  # EV = p*reward - (1-p)*risk - costs, % of entry
    confidence_score: float
    composite_score: float

    # Trade levels & return expectation
    entry_price: float
    entry_zone: List[float] = Field(default_factory=list)
    stop_loss: Optional[float] = None
    target_1: Optional[float] = None
    target_2: Optional[float] = None
    target_3: Optional[float] = None
    expected_return_pct: Optional[float] = None
    risk_reward_ratio: Optional[float] = None
    expected_holding_period: str

    # Calibrated probabilities & uncertainty
    calibrated_ml_probability: Optional[float] = None
    prob_target1_before_sl: Optional[float] = None
    prediction_uncertainty: Optional[float] = None
    model_agreement: Optional[float] = None
    prediction_reliability: Optional[float] = None
    model_version: Optional[str] = None
    model_scope: Optional[str] = None
    ml_production_ready: Optional[bool] = None
    evidence_sample_size: Optional[int] = None
    evidence_ci_low_pct: Optional[float] = None
    evidence_ci_high_pct: Optional[float] = None

    # Context & MTF
    regime: str
    mtf_alignment_summary: str
    entry_type: Optional[str] = None
    entry_quality_gates: List[Dict[str, Any]] = Field(default_factory=list)
    beta_adjusted_alpha_pct: Optional[float] = None
    sector_strength_pct: float = 0.0
    relative_strength_pct: float = 0.0
    relative_volume: float = 1.0
    rsi_14: Optional[float] = None
    avg_daily_turnover_cr: float = 0.0

    # Categories, explanation & duplicate lifecycle
    categories: List[str] = Field(default_factory=list)
    why_selected: List[str] = Field(default_factory=list)
    primary_driver: str
    created_at: str
    last_data_update: str
    expires_at: str
    invalidation_condition: str
    signal_status: str = "ACTIVE"
    # Arbitration audit for the single adjudicated signal behind this row.
    reasons_pass: List[str] = Field(default_factory=list)
    reasons_block: List[str] = Field(default_factory=list)
    stage_trace: List[Dict[str, Any]] = Field(default_factory=list)
    lifecycle_state: Optional[str] = None
    disclaimer: str = SIGNAL_DISCLAIMER
    is_duplicate: bool = False
    is_delayed_data: bool = False
    is_stale: bool = False
    data_freshness_label: str = "LIVE"
    ai_rank: Optional[int] = None
    ai_conviction_score: Optional[float] = None
    ai_pick_rationale: Optional[str] = None
    catalyst_sentiment: Optional[float] = None
    catalyst_event_risk: Optional[str] = None
    expected_return_p10: Optional[float] = None
    expected_return_p50: Optional[float] = None
    expected_return_p90: Optional[float] = None
    uncertainty_width: Optional[float] = None
    calibration_regime_bucket: Optional[str] = None
    calibration_method: Optional[str] = None


class ScreenerValidationOut(BaseModel):
    """Post-scan self-consistency audit of every row the scan produced."""

    status: str
    items_checked: int
    checks_run: int
    checks_passed: int
    checks_failed: int
    issues: List[Dict[str, str]] = Field(default_factory=list)
    checked_at: str


class ScreenerResponse(BaseModel):
    """Ranked screener response with eligibility audit & category breakdown."""

    horizon: HorizonType
    timeframe: str
    universe: str = "ALL"
    category: Optional[str] = None
    scanned_count: int
    eligible_count: int = 0
    excluded_count: int = 0
    excluded_stocks: List[ExcludedStockOut] = Field(default_factory=list)
    category_counts: Dict[str, int] = Field(default_factory=dict)
    gate_histogram: Dict[str, int] = Field(default_factory=dict)
    generated_at_iso: str
    items: List[ScreenerItem]
    near_misses: List[ScreenerItem] = Field(default_factory=list)
    validation: Optional[ScreenerValidationOut] = None
    ai_market_summary: Optional[str] = None
    ai_top_picks: List[Dict[str, Any]] = Field(default_factory=list)
