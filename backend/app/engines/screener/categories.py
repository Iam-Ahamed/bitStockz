"""Sixteen Intelligent Screener Categories evaluated from actual engine outputs."""

from enum import Enum
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.engines.screener.ranking import SignalQualityLevel
from app.engines.strategies.base import StrategySetup
from app.schemas.signal import SignalAction


class ScreenerCategory(str, Enum):
    AI_STRONG_BULLISH = "AI_STRONG_BULLISH"
    AI_STRONG_BEARISH = "AI_STRONG_BEARISH"
    SHORT_TERM_2_7D = "SHORT_TERM_2_7D"
    SCALPING_OPPORTUNITIES = "SCALPING_OPPORTUNITIES"
    INTRADAY_BREAKOUTS = "INTRADAY_BREAKOUTS"
    SWING_MOMENTUM = "SWING_MOMENTUM"
    SMC_BULLISH = "SMC_BULLISH"
    LIQUIDITY_SWEEP_WATCH = "LIQUIDITY_SWEEP_WATCH"
    FVG_RETEST_WATCH = "FVG_RETEST_WATCH"
    VOLUME_EXPLOSION = "VOLUME_EXPLOSION"
    RELATIVE_STRENGTH_LEADERS = "RELATIVE_STRENGTH_LEADERS"
    REVERSAL_WATCH = "REVERSAL_WATCH"
    TWENTY_DAY_BREAKOUT = "TWENTY_DAY_BREAKOUT"
    FIFTY_TWO_WEEK_HIGH_WATCH = "FIFTY_TWO_WEEK_HIGH_WATCH"
    LOW_RISK_OPPORTUNITY_WATCH = "LOW_RISK_OPPORTUNITY_WATCH"
    HIGH_VOLATILITY_WARNING = "HIGH_VOLATILITY_WARNING"


def classify_screener_categories(
    df: pd.DataFrame,
    action: SignalAction,
    horizon: str,
    ranking_score: float,
    quality_level: str,
    regime: str,
    technical: Dict[str, Any],
    price_action: Dict[str, Any],
    smc: Dict[str, Any],
    ict: Dict[str, Any],
    selected_strategy: Optional[StrategySetup],
    risk_reward_ratio: Optional[float],
    expected_return_pct: Optional[float],
) -> List[str]:
    """Assign all factually triggered screener categories for an equity."""
    cats: List[str] = []

    if action == SignalAction.BUY and ranking_score >= 62.0:
        cats.append(ScreenerCategory.AI_STRONG_BULLISH.value)
    if action == SignalAction.SELL and ranking_score >= 62.0:
        cats.append(ScreenerCategory.AI_STRONG_BEARISH.value)

    if (
        horizon == "short_term"
        and expected_return_pct is not None
        and expected_return_pct >= 1.8
        and (risk_reward_ratio or 0.0) >= 1.5
        and selected_strategy is not None
    ):
        cats.append(ScreenerCategory.SHORT_TERM_2_7D.value)

    if (
        horizon == "scalping"
        and selected_strategy is not None
        and selected_strategy.execution_feasibility
        and selected_strategy.execution_feasibility.get("feasible")
    ):
        cats.append(ScreenerCategory.SCALPING_OPPORTUNITIES.value)

    bks = price_action.get("breakouts", [])
    if horizon == "intraday" and any(
        b in bks for b in ("ORB_BULL_BREAKOUT", "ORB_BEAR_BREAKDOWN", "VOLUME_CONFIRMED_BREAKOUT")
    ):
        cats.append(ScreenerCategory.INTRADAY_BREAKOUTS.value)

    if horizon == "swing" and selected_strategy is not None and selected_strategy.confirmed:
        cats.append(ScreenerCategory.SWING_MOMENTUM.value)

    if float(smc.get("smc_score", 0.0)) >= 20.0 or (
        smc.get("active_bullish_ob") is not None and "BULLISH_BOS" in smc.get("bos_events", [])
    ):
        cats.append(ScreenerCategory.SMC_BULLISH.value)

    if smc.get("liquidity_sweep", "NONE") != "NONE" or smc.get("previous_day_sweep", "NONE") != "NONE":
        cats.append(ScreenerCategory.LIQUIDITY_SWEEP_WATCH.value)

    if (smc.get("unfilled_bullish_fvg_count", 0) > 0) or (smc.get("unfilled_bearish_fvg_count", 0) > 0):
        cats.append(ScreenerCategory.FVG_RETEST_WATCH.value)

    if float(technical.get("relative_volume", 1.0)) >= 1.65:
        cats.append(ScreenerCategory.VOLUME_EXPLOSION.value)

    if float(technical.get("rs_vs_nifty_roc_10", 0.0)) >= 1.5:
        cats.append(ScreenerCategory.RELATIVE_STRENGTH_LEADERS.value)

    if (
        "CHOCH" in str(smc.get("choch_detected", ""))
        or ict.get("turtle_soup", "NONE") != "NONE"
        or ict.get("judas_swing", "NONE") != "NONE"
        or price_action.get("trend_reversal")
    ):
        cats.append(ScreenerCategory.REVERSAL_WATCH.value)

    if "20D_HIGH_BREAKOUT" in bks or "20D_LOW_BREAKDOWN" in bks:
        cats.append(ScreenerCategory.TWENTY_DAY_BREAKOUT.value)

    if len(df) >= 60:
        hi_52w = float(df["high"].tail(252).max())
        close = float(technical["close"])
        if close >= hi_52w * 0.96:
            cats.append(ScreenerCategory.FIFTY_TWO_WEEK_HIGH_WATCH.value)

    atr_pct = float(technical.get("atr_pct", 2.0))
    if (
        (risk_reward_ratio or 0.0) >= 1.9
        and atr_pct <= 2.4
        and quality_level in (
            SignalQualityLevel.HIGH_QUALITY.value,
            SignalQualityLevel.MODERATE_QUALITY.value,
            "HIGH_QUALITY",
            "MODERATE_QUALITY",
        )
    ):
        cats.append(ScreenerCategory.LOW_RISK_OPPORTUNITY_WATCH.value)

    if atr_pct >= 3.6 or regime in ("HIGH_VOLATILITY_MARKET", "UNUSUAL_MARKET_CONDITIONS"):
        cats.append(ScreenerCategory.HIGH_VOLATILITY_WARNING.value)

    return cats
