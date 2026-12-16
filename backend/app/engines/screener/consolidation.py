"""Consolidation & Breakout Scanner Filter (adapted from pranjal-joshi/Screeni-py, MIT)."""

from __future__ import annotations

from typing import Dict

import pandas as pd


def detect_consolidation_breakout(
    df: pd.DataFrame,
    lookback: int = 15,
    max_range_pct: float = 6.0,
) -> Dict[str, float | bool | None]:
    """Detect tight price consolidation and whether the latest close breaks above the prior range."""
    if df is None or len(df) < lookback + 2 or not {"high", "low", "close"}.issubset(df.columns):
        return {
            "is_consolidating": False,
            "is_breakout": False,
            "range_pct": None,
            "breakout_level": None,
            "breakdown_level": None,
        }

    prior = df.iloc[-(lookback + 1) : -1]
    prior_high = float(pd.to_numeric(prior["high"], errors="coerce").max())
    prior_low = float(pd.to_numeric(prior["low"], errors="coerce").min())
    last_close = float(pd.to_numeric(df["close"], errors="coerce").iloc[-1])

    if last_close <= 0 or pd.isna(prior_high) or pd.isna(prior_low):
        return {
            "is_consolidating": False,
            "is_breakout": False,
            "range_pct": None,
            "breakout_level": None,
            "breakdown_level": None,
        }

    range_pct = ((prior_high - prior_low) / last_close) * 100.0
    is_consolidating = range_pct <= float(max_range_pct)
    is_breakout = is_consolidating and last_close > prior_high
    return {
        "is_consolidating": bool(is_consolidating),
        "is_breakout": bool(is_breakout),
        "range_pct": round(range_pct, 2),
        "breakout_level": round(prior_high, 2),
        "breakdown_level": round(prior_low, 2),
    }
