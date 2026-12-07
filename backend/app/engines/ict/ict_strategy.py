"""ICT Strategy Engine: Killzones, OTE, Judas Swing, Silver Bullet, PO3, Turtle Soup, MMBM/MMSM."""

from datetime import datetime
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

IST = ZoneInfo("Asia/Kolkata")


class ICTStrategyEngine:
    """Algorithmic ICT model detector tuned to Indian equity IST liquidity windows."""

    @staticmethod
    def detect_ist_killzone(now: Optional[datetime] = None) -> str:
        """Classify IST clock into NSE institutional killzones."""
        current = (now or datetime.now(tz=IST)).astimezone(IST)
        if current.weekday() >= 5:
            return "WEEKEND_INACTIVE"
        mins = current.hour * 60 + current.minute
        if 9 * 60 + 15 <= mins <= 11 * 60 + 30:
            return "IST_MORNING_KILLZONE"
        if 11 * 60 + 30 < mins < 13 * 60 + 30:
            return "IST_MIDDAY_CONSOLIDATION"
        if 13 * 60 + 30 <= mins <= 15 * 60 + 30:
            return "IST_CLOSING_KILLZONE"
        return "OUTSIDE_NSE_HOURS"

    @staticmethod
    def is_silver_bullet_window(now: Optional[datetime] = None) -> bool:
        """Return True during NSE AM (10:00-11:00 IST) or PM (14:00-15:00 IST) Silver Bullet hours."""
        current = (now or datetime.now(tz=IST)).astimezone(IST)
        if current.weekday() >= 5:
            return False
        mins = current.hour * 60 + current.minute
        return (10 * 60 <= mins <= 11 * 60) or (14 * 60 <= mins <= 15 * 60)

    def analyze(self, df: pd.DataFrame, lookback: int = 50) -> Dict[str, Any]:
        """Detect ICT Premium/Discount, OTE, Judas Swing, Silver Bullet, PO3, Turtle Soup & MMXM."""
        window = df.tail(lookback)
        n = len(window)
        if n < 12:
            return {
                "ist_killzone": self.detect_ist_killzone(),
                "dealing_range_high": 0.0,
                "dealing_range_low": 0.0,
                "equilibrium": 0.0,
                "dealing_position_pct": 50.0,
                "zone": "EQUILIBRIUM",
                "fibonacci_levels": {},
                "bullish_ote_zone": [0.0, 0.0],
                "bearish_ote_zone": [0.0, 0.0],
                "in_bullish_ote": False,
                "in_bearish_ote": False,
                "displacement": "NONE",
                "judas_swing": "NONE",
                "silver_bullet": "NONE",
                "power_of_three": "NONE",
                "turtle_soup": "NONE",
                "market_maker_model": "NONE",
                "ict_score": 0.0,
            }

        highs = window["high"].to_numpy(dtype=float)
        lows = window["low"].to_numpy(dtype=float)
        opens = window["open"].to_numpy(dtype=float)
        closes = window["close"].to_numpy(dtype=float)

        range_high = float(np.max(highs))
        range_low = float(np.min(lows))
        span = max(range_high - range_low, 1e-6)
        last_close = float(closes[-1])
        equilibrium = range_low + 0.5 * span
        dealing_position_pct = ((last_close - range_low) / span) * 100.0
        zone = "DISCOUNT" if last_close < equilibrium else "PREMIUM"

        fib_levels = {
            "0.236": round(range_high - 0.236 * span, 2),
            "0.382": round(range_high - 0.382 * span, 2),
            "0.500": round(equilibrium, 2),
            "0.618": round(range_high - 0.618 * span, 2),
            "0.705": round(range_high - 0.705 * span, 2),
            "0.786": round(range_high - 0.786 * span, 2),
        }

        bullish_ote_top = fib_levels["0.618"]
        bullish_ote_bottom = fib_levels["0.786"]
        bearish_ote_bottom = round(range_low + 0.618 * span, 2)
        bearish_ote_top = round(range_low + 0.786 * span, 2)

        in_bullish_ote = bullish_ote_bottom <= last_close <= bullish_ote_top
        in_bearish_ote = bearish_ote_bottom <= last_close <= bearish_ote_top

        # Displacement
        bodies = np.abs(closes - opens)
        avg_body = float(np.mean(bodies)) if n else 1.0
        last_body = float(closes[-1] - opens[-1])
        displacement = "NONE"
        score = 0.0
        if abs(last_body) > 1.75 * avg_body:
            if last_body > 0:
                displacement = "BULLISH_DISPLACEMENT"
                score += 25.0
            else:
                displacement = "BEARISH_DISPLACEMENT"
                score -= 25.0

        # Judas Swing: false push past prior 10-bar range followed by opposing displacement reversal
        judas_swing = "NONE"
        if n >= 12:
            pre_hi = float(np.max(highs[-12:-3]))
            pre_lo = float(np.min(lows[-12:-3]))
            if float(np.min(lows[-3:])) < pre_lo and last_close > pre_lo and last_body > 1.2 * avg_body:
                judas_swing = "BULLISH_JUDAS_SWEEP_LOW"
                score += 20.0
            elif float(np.max(highs[-3:])) > pre_hi and last_close < pre_hi and last_body < -1.2 * avg_body:
                judas_swing = "BEARISH_JUDAS_SWEEP_HIGH"
                score -= 20.0

        # Turtle Soup: false 20-bar breakout reversing back inside 20-bar channel
        turtle_soup = "NONE"
        if n >= 22:
            hi_20 = float(np.max(highs[-22:-2]))
            lo_20 = float(np.min(lows[-22:-2]))
            if lows[-2] < lo_20 and last_close > lo_20:
                turtle_soup = "BULLISH_TURTLE_SOUP"
                score += 18.0
            elif highs[-2] > hi_20 and last_close < hi_20:
                turtle_soup = "BEARISH_TURTLE_SOUP"
                score -= 18.0

        # Power of Three (AMD): Accumulation (tight range) -> Manipulation sweep -> Distribution expansion
        power_of_three = "NONE"
        if n >= 15:
            acc_range = float(np.max(highs[-15:-5]) - np.min(lows[-15:-5]))
            acc_hi = float(np.max(highs[-15:-5]))
            acc_lo = float(np.min(lows[-15:-5]))
            if acc_range < 0.65 * span:
                if float(np.min(lows[-5:-1])) < acc_lo and last_close > acc_hi:
                    power_of_three = "BULLISH_PO3_AMD"
                    score += 20.0
                elif float(np.max(highs[-5:-1])) > acc_hi and last_close < acc_lo:
                    power_of_three = "BEARISH_PO3_AMD"
                    score -= 20.0

        # Silver Bullet: FVG + Displacement during IST Silver Bullet bar timestamp
        silver_bullet = "NONE"
        bar_ts = window.index[-1]
        bar_ist = bar_ts.tz_convert(IST) if bar_ts.tz is not None else bar_ts.tz_localize("UTC").tz_convert(IST)
        if self.is_silver_bullet_window(bar_ist.to_pydatetime()) and n >= 3:
            if lows[-1] > highs[-3] and displacement == "BULLISH_DISPLACEMENT":
                silver_bullet = "BULLISH_SILVER_BULLET"
                score += 15.0
            elif highs[-1] < lows[-3] and displacement == "BEARISH_DISPLACEMENT":
                silver_bullet = "BEARISH_SILVER_BULLET"
                score -= 15.0

        # Market Maker Buy/Sell Model (MMBM / MMSM)
        mm_model = "NONE"
        mid_idx = n // 2
        leg1 = float(closes[mid_idx] - closes[0])
        leg2 = float(closes[-1] - closes[mid_idx])
        if leg1 < 0 and leg2 > abs(leg1) * 0.6 and displacement == "BULLISH_DISPLACEMENT":
            mm_model = "MMBM_BUY_MODEL"
            score += 15.0
        elif leg1 > 0 and leg2 < -abs(leg1) * 0.6 and displacement == "BEARISH_DISPLACEMENT":
            mm_model = "MMSM_SELL_MODEL"
            score -= 15.0

        score += 15.0 if zone == "DISCOUNT" else -15.0
        if in_bullish_ote:
            score += 22.0
        if in_bearish_ote:
            score -= 22.0

        return {
            "ist_killzone": self.detect_ist_killzone(),
            "dealing_range_high": round(range_high, 2),
            "dealing_range_low": round(range_low, 2),
            "equilibrium": round(equilibrium, 2),
            "dealing_position_pct": round(dealing_position_pct, 2),
            "zone": zone,
            "fibonacci_levels": fib_levels,
            "bullish_ote_zone": [bullish_ote_bottom, bullish_ote_top],
            "bearish_ote_zone": [bearish_ote_bottom, bearish_ote_top],
            "in_bullish_ote": in_bullish_ote,
            "in_bearish_ote": in_bearish_ote,
            "displacement": displacement,
            "judas_swing": judas_swing,
            "silver_bullet": silver_bullet,
            "power_of_three": power_of_three,
            "turtle_soup": turtle_soup,
            "market_maker_model": mm_model,
            "ict_score": round(float(np.clip(score, -100.0, 100.0)), 2),
        }
