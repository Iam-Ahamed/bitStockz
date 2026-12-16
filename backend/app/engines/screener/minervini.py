"""Minervini Trend Template & Relative Strength filter (adapted from xang1234/stock-screener, Apache-2.0)."""

from __future__ import annotations

from typing import Dict, Optional

import pandas as pd


def evaluate_minervini_trend_template(
    df: pd.DataFrame,
    rs_rank: Optional[float] = None,
    min_rs_rank: float = 70.0,
) -> Dict[str, object]:
    """Check Mark Minervini's Stage-2 Trend Template criteria on daily OHLCV bars."""
    if df is None or len(df) < 220 or "close" not in df.columns:
        return {"passed": False, "reason": "insufficient_bars_for_200sma", "criteria": {}}

    close = pd.to_numeric(df["close"], errors="coerce").dropna()
    if len(close) < 220:
        return {"passed": False, "reason": "insufficient_bars_for_200sma", "criteria": {}}

    last = float(close.iloc[-1])
    sma50 = float(close.rolling(50).mean().iloc[-1])
    sma150 = float(close.rolling(150).mean().iloc[-1])
    sma200_series = close.rolling(200).mean()
    sma200 = float(sma200_series.iloc[-1])
    sma200_20d_ago = float(sma200_series.iloc[-21])

    high_52w = float(close.tail(252).max())
    low_52w = float(close.tail(252).min())

    criteria = {
        "price_above_sma150": last > sma150,
        "price_above_sma200": last > sma200,
        "sma150_above_sma200": sma150 > sma200,
        "sma200_trending_up": sma200 > sma200_20d_ago,
        "price_above_sma50": last > sma50,
        "above_52w_low_25pct": low_52w > 0 and last >= 1.25 * low_52w,
        "within_52w_high_25pct": high_52w > 0 and last >= 0.75 * high_52w,
    }
    if rs_rank is not None:
        criteria["rs_rank_ok"] = float(rs_rank) >= float(min_rs_rank)

    passed = all(criteria.values())
    failed = [k for k, ok in criteria.items() if not ok]
    return {
        "passed": passed,
        "reason": "ok" if passed else f"failed:{','.join(failed)}",
        "criteria": criteria,
    }
