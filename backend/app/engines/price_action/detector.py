"""Unified Price Action Detection Engine."""

from typing import Any, Dict

import numpy as np
import pandas as pd

from app.engines.price_action.candlesticks import CandlestickPatternRecognizer
from app.engines.price_action.levels import SupportResistanceAndBreakoutAnalyzer
from app.engines.price_action.structure import MarketStructureAnalyzer


class PriceActionEngine:
    """Combines Market Structure, Horizontal/Dynamic S&R, Breakouts & Candlesticks."""

    def __init__(self, swing_window: int = 3) -> None:
        self.structure = MarketStructureAnalyzer(internal_window=2, external_window=max(3, swing_window))
        self.levels = SupportResistanceAndBreakoutAnalyzer()
        self.candles = CandlestickPatternRecognizer()

    def analyze(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Run deterministic multi-module price action analysis."""
        struct_res = self.structure.analyze(df)
        all_highs = struct_res["external_swing_highs"] + struct_res["internal_swing_highs"]
        all_lows = struct_res["external_swing_lows"] + struct_res["internal_swing_lows"]
        lvl_res = self.levels.analyze(df, all_highs, all_lows)
        candle_res = self.candles.detect(df)

        combined = (
            0.50 * struct_res["structure_score"]
            + 0.30 * lvl_res["level_score"]
            + 0.20 * candle_res["score"]
        )
        score = round(float(np.clip(combined, -100.0, 100.0)), 2)

        return {
            "market_structure": struct_res["market_structure"],
            "trend_direction": struct_res["trend_direction"],
            "trend_continuation": struct_res["trend_continuation"],
            "trend_reversal": struct_res["trend_reversal"],
            "mss_detected": struct_res["mss_detected"],
            "structure_events": struct_res["structure_events"],
            "nearest_support": lvl_res["nearest_support"],
            "nearest_resistance": lvl_res["nearest_resistance"],
            "recent_swing_highs": [s["price"] for s in struct_res["external_swing_highs"][-3:]],
            "recent_swing_lows": [s["price"] for s in struct_res["external_swing_lows"][-3:]],
            "horizontal_levels": lvl_res["horizontal_levels"],
            "supply_zones": lvl_res["supply_zones"],
            "demand_zones": lvl_res["demand_zones"],
            "role_reversals": lvl_res["role_reversals"],
            "breakouts": lvl_res["breakouts"],
            "breakout_and_retest": lvl_res["breakout_and_retest"],
            "pdh": lvl_res["pdh"],
            "pdl": lvl_res["pdl"],
            "pwh": lvl_res["pwh"],
            "pwl": lvl_res["pwl"],
            "candlestick_patterns": candle_res["patterns"],
            "price_action_score": score,
        }
