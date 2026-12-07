"""Common Strategy Interface, Context, Setup Schema & Empirical Historical Evaluator."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class StrategyContext:
    """Shared deterministic market snapshot passed to every strategy module."""

    symbol: str
    timeframe: str
    enriched_df: pd.DataFrame
    technical: Dict[str, Any]
    price_action: Dict[str, Any]
    smc: Dict[str, Any]
    ict: Dict[str, Any]
    htf_bias: str = "NEUTRAL"  # BULLISH | BEARISH | NEUTRAL
    horizon: str = "short_term"  # scalping | intraday | short_term | swing
    market_regime: str = "SIDEWAYS_MARKET"
    sector_momentum_pct: float = 0.0
    ml_prob_t1_before_sl: Optional[float] = None
    event_risk_flags: List[str] = field(default_factory=list)
    tick_size: float = 0.05
    daily_df: Optional[pd.DataFrame] = None
    weekly_df: Optional[pd.DataFrame] = None


@dataclass
class StrategySetup:
    """Standardized scored strategy detection output across all horizons."""

    strategy_name: str
    detection_timestamp: str
    timeframe: str
    direction: str  # BULLISH | BEARISH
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
    historical_performance: Dict[str, Any] = field(default_factory=dict)
    horizon: str = "general"
    expected_holding_period: str = "2-7 trading days"
    expected_return_pct: float = 0.0
    risk_reward_ratio: float = 0.0
    stop_loss_distance_pct: float = 0.0
    target_probability: Optional[float] = None
    execution_feasibility: Optional[Dict[str, Any]] = None
    short_term_evaluation: Optional[Dict[str, Any]] = None
    selection_score: float = 0.0


class BaseStrategy(ABC):
    """Extensible strategy contract enabling zero-friction plugin registration."""

    strategy_name: str = "UnnamedStrategy"
    horizon: str = "general"
    holding_period: str = "2-7 trading days"

    @abstractmethod
    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        """Return vectorized bar-by-bar integer series (+1 bullish, -1 bearish, 0 none)."""

    @abstractmethod
    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        """Evaluate latest confirmed/candidate setup on ctx.enriched_df."""

    def evaluate_historical_performance(
        self,
        df: pd.DataFrame,
        signals: pd.Series,
        holding_bars: int = 5,
    ) -> Dict[str, Any]:
        """Measure empirical win rate, avg return & profit factor on historical bars."""
        if df is None or len(df) < 30 or signals is None or signals.empty:
            return {"trades": 0, "win_rate_pct": 0.0, "avg_return_pct": 0.0, "profit_factor": 0.0}

        closes = df["close"].to_numpy(dtype=float)
        sigs = signals.to_numpy(dtype=int)
        n = len(closes)
        returns: List[float] = []

        i = 20
        while i < n - holding_bars:
            if sigs[i] != 0:
                entry = closes[i]
                exit_p = closes[i + holding_bars]
                ret = ((exit_p / entry) - 1.0) * 100.0 * sigs[i]
                returns.append(ret)
                i += holding_bars
            else:
                i += 1

        if not returns:
            return {"trades": 0, "win_rate_pct": 0.0, "avg_return_pct": 0.0, "profit_factor": 0.0}

        wins = [r for r in returns if r > 0]
        losses = [abs(r) for r in returns if r < 0]
        win_rate = (len(wins) / len(returns)) * 100.0
        avg_ret = float(np.mean(returns))
        pf = (sum(wins) / sum(losses)) if losses else (99.99 if wins else 0.0)

        return {
            "trades": len(returns),
            "win_rate_pct": round(win_rate, 2),
            "avg_return_pct": round(avg_ret, 2),
            "profit_factor": round(float(pf), 2),
        }

    @staticmethod
    def _build_levels(
        direction: str,
        entry: float,
        atr: float,
        support: Optional[float] = None,
        resistance: Optional[float] = None,
        atr_mult: float = 1.6,
        rr_t1: float = 1.8,
        rr_t2: float = 2.8,
    ) -> tuple[float, float, float]:
        atr_safe = max(atr, entry * 0.004)
        if direction == "BULLISH":
            raw_sl = entry - atr_mult * atr_safe
            sl = round(
                max(raw_sl, (support * 0.996) if support and support < entry else raw_sl),
                2,
            )
            risk = max(entry - sl, entry * 0.003)
            t1 = round(entry + rr_t1 * risk, 2)
            t2 = round(entry + rr_t2 * risk, 2)
        else:
            raw_sl = entry + atr_mult * atr_safe
            sl = round(
                min(raw_sl, (resistance * 1.004) if resistance and resistance > entry else raw_sl),
                2,
            )
            risk = max(sl - entry, entry * 0.003)
            t1 = round(entry - rr_t1 * risk, 2)
            t2 = round(entry - rr_t2 * risk, 2)
        return sl, t1, t2

    @staticmethod
    def _risk_metrics(entry: float, sl: float, t1: float) -> tuple[float, float, float]:
        if entry <= 0:
            return 0.0, 0.0, 0.0
        risk = max(abs(entry - sl), 1e-6)
        reward = abs(t1 - entry)
        exp_ret = (reward / entry) * 100.0
        sl_dist = (risk / entry) * 100.0
        rr = reward / risk
        return round(exp_ret, 2), round(rr, 2), round(sl_dist, 2)
