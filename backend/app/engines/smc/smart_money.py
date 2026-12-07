"""Smart Money Concepts (SMC) Unified Engine combining Liquidity, Blocks, FVGs & BOS/CHoCH."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from app.engines.smc.blocks_and_gaps import BlocksAndGapsAnalyzer
from app.engines.smc.liquidity import LiquidityAnalyzer


class SmartMoneyConceptsEngine:
    """Algorithmic Smart Money Concepts engine for institutional structure & imbalances."""

    def __init__(self) -> None:
        self.liquidity = LiquidityAnalyzer()
        self.blocks_gaps = BlocksAndGapsAnalyzer()

    def analyze(self, df: pd.DataFrame, lookback: int = 80) -> Dict[str, Any]:
        """Compute full SMC analysis over the recent lookback window."""
        liq_res = self.liquidity.analyze(df, lookback=lookback)
        bg_res = self.blocks_gaps.analyze(df, lookback=lookback)

        window = df.tail(lookback)
        n = len(window)
        bos_events: List[str] = []
        choch_detected = "NONE"
        bos_score = 0.0

        if n >= 15:
            highs = window["high"].to_numpy(dtype=float)
            lows = window["low"].to_numpy(dtype=float)
            closes = window["close"].to_numpy(dtype=float)
            last_close = float(closes[-1])
            prior_high = float(np.max(highs[:-5]))
            prior_low = float(np.min(lows[:-5]))

            if last_close > prior_high:
                bos_events.append("BULLISH_BOS")
                bos_score += 35.0
            if last_close < prior_low:
                bos_events.append("BEARISH_BOS")
                bos_score -= 35.0

            mid = n // 2
            first_half_slope = float(closes[mid] - closes[0])
            second_half_slope = float(closes[-1] - closes[mid])
            if first_half_slope < 0 and second_half_slope > 0 and last_close > float(np.max(highs[mid - 5 : mid + 5])):
                choch_detected = "BULLISH_CHOCH"
                bos_score += 25.0
            elif first_half_slope > 0 and second_half_slope < 0 and last_close < float(np.min(lows[mid - 5 : mid + 5])):
                choch_detected = "BEARISH_CHOCH"
                bos_score -= 25.0

        smc_score = round(
            float(
                np.clip(
                    0.40 * bos_score + 0.35 * liq_res["liquidity_score"] + 0.25 * bg_res["blocks_score"],
                    -100.0,
                    100.0,
                )
            ),
            2,
        )

        return {
            "bos_events": bos_events,
            "choch_detected": choch_detected,
            "smc_score": smc_score,
            **liq_res,
            **bg_res,
        }
