"""Candlestick Pattern Recognition Engine using quantitative body/wick ratios."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd


class CandlestickPatternRecognizer:
    """Detects single-, two-, and three-bar Japanese candlestick reversal & continuation patterns."""

    def detect(self, df: pd.DataFrame) -> Dict[str, Any]:
        n = len(df)
        if n < 3:
            return {"patterns": [], "score": 0.0, "latest_timestamp_iso": None}

        o = df["open"].to_numpy(dtype=float)
        h = df["high"].to_numpy(dtype=float)
        l = df["low"].to_numpy(dtype=float)
        c = df["close"].to_numpy(dtype=float)

        patterns: List[str] = []
        score = 0.0

        b1 = c[-1] - o[-1]
        r1 = max(h[-1] - l[-1], 1e-9)
        uw1 = h[-1] - max(o[-1], c[-1])
        lw1 = min(o[-1], c[-1]) - l[-1]

        b2 = c[-2] - o[-2]
        r2 = max(h[-2] - l[-2], 1e-9)

        # 1. Bullish & Bearish Engulfing
        if b2 < 0 and b1 > 0 and c[-1] > o[-2] and o[-1] <= c[-2]:
            patterns.append("BULLISH_ENGULFING")
            score += 25.0
        elif b2 > 0 and b1 < 0 and c[-1] < o[-2] and o[-1] >= c[-2]:
            patterns.append("BEARISH_ENGULFING")
            score -= 25.0

        # 2. Pin Bar, Hammer, Shooting Star
        if lw1 >= 2.0 * max(abs(b1), r1 * 0.05) and uw1 <= 0.25 * r1:
            patterns.append("BULLISH_PIN_BAR")
            if min(o[-1], c[-1]) >= l[-1] + 0.65 * r1:
                patterns.append("HAMMER")
            score += 20.0
        elif uw1 >= 2.0 * max(abs(b1), r1 * 0.05) and lw1 <= 0.25 * r1:
            patterns.append("BEARISH_PIN_BAR")
            if max(o[-1], c[-1]) <= l[-1] + 0.35 * r1:
                patterns.append("SHOOTING_STAR")
            score -= 20.0

        # 3. Inside Bar
        if h[-1] <= h[-2] and l[-1] >= l[-2]:
            patterns.append("INSIDE_BAR")

        # 4. Morning Star & Evening Star (3-bar)
        b3 = c[-3] - o[-3]
        r3 = max(h[-3] - l[-3], 1e-9)
        mid3 = (o[-3] + c[-3]) / 2.0
        if (
            b3 < -0.45 * r3
            and abs(b2) < 0.3 * r2
            and max(o[-2], c[-2]) < o[-3]
            and b1 > 0.45 * r1
            and c[-1] > mid3
        ):
            patterns.append("MORNING_STAR")
            score += 30.0
        elif (
            b3 > 0.45 * r3
            and abs(b2) < 0.3 * r2
            and min(o[-2], c[-2]) > o[-3]
            and b1 < -0.45 * r1
            and c[-1] < mid3
        ):
            patterns.append("EVENING_STAR")
            score -= 30.0

        # 5. Three White Soldiers & Three Black Crows
        if (
            b3 > 0.5 * r3
            and b2 > 0.5 * r2
            and b1 > 0.5 * r1
            and c[-1] > c[-2] > c[-3]
            and o[-2] >= min(o[-3], c[-3])
            and o[-1] >= min(o[-2], c[-2])
        ):
            patterns.append("THREE_WHITE_SOLDIERS")
            score += 30.0
        elif (
            b3 < -0.5 * r3
            and b2 < -0.5 * r2
            and b1 < -0.5 * r1
            and c[-1] < c[-2] < c[-3]
            and o[-2] <= max(o[-3], c[-3])
            and o[-1] <= max(o[-2], c[-2])
        ):
            patterns.append("THREE_BLACK_CROWS")
            score -= 30.0

        return {
            "patterns": patterns,
            "score": round(float(np.clip(score, -100.0, 100.0)), 2),
            "latest_timestamp_iso": df.index[-1].isoformat(),
        }
