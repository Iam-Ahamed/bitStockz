"""StockBee-style Market Breadth Indicators (adapted from xang1234/stock-screener, Apache-2.0)."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def compute_universe_breadth(datasets: Dict[str, pd.DataFrame]) -> Dict[str, float | int]:
    """Compute cross-sectional breadth metrics on the latest bar across a universe of OHLCV frames."""
    total = 0
    above_20 = 0
    above_50 = 0
    above_200 = 0
    up_4pct = 0
    down_4pct = 0

    for df in datasets.values():
        if df is None or len(df) < 2 or "close" not in df.columns:
            continue
        close = pd.to_numeric(df["close"], errors="coerce").dropna()
        if len(close) < 2:
            continue
        total += 1
        last = float(close.iloc[-1])
        prev = float(close.iloc[-2])
        if prev > 0:
            ret_1d = (last / prev) - 1.0
            if ret_1d >= 0.04:
                up_4pct += 1
            elif ret_1d <= -0.04:
                down_4pct += 1

        if len(close) >= 20 and last > float(close.tail(20).mean()):
            above_20 += 1
        if len(close) >= 50 and last > float(close.tail(50).mean()):
            above_50 += 1
        if len(close) >= 200 and last > float(close.tail(200).mean()):
            above_200 += 1

    if total == 0:
        return {
            "universe_count": 0,
            "pct_above_sma20": 0.0,
            "pct_above_sma50": 0.0,
            "pct_above_sma200": 0.0,
            "up_4pct_count": 0,
            "down_4pct_count": 0,
            "up_down_4pct_ratio": 0.0,
        }

    return {
        "universe_count": total,
        "pct_above_sma20": round((above_20 / total) * 100.0, 2),
        "pct_above_sma50": round((above_50 / total) * 100.0, 2),
        "pct_above_sma200": round((above_200 / total) * 100.0, 2),
        "up_4pct_count": up_4pct,
        "down_4pct_count": down_4pct,
        "up_down_4pct_ratio": round(up_4pct / max(1, down_4pct), 3),
    }


def compute_historical_breadth_series(datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute a historical daily breadth DataFrame (pct_above_sma50, up_4pct_count, down_4pct_count)."""
    if not datasets:
        return pd.DataFrame(columns=["pct_above_sma50", "up_4pct_count", "down_4pct_count"])

    closes = {}
    for sym, df in datasets.items():
        if df is not None and not df.empty and "close" in df.columns:
            closes[sym] = pd.to_numeric(df["close"], errors="coerce")
    if not closes:
        return pd.DataFrame(columns=["pct_above_sma50", "up_4pct_count", "down_4pct_count"])

    panel = pd.DataFrame(closes).sort_index()
    sma50 = panel.rolling(50, min_periods=50).mean()
    ret1d = panel.pct_change()

    valid = panel.notna()
    denom = valid.sum(axis=1).replace(0, np.nan)
    pct_above_50 = ((panel > sma50) & valid).sum(axis=1) / denom * 100.0
    up_4 = (ret1d >= 0.04).sum(axis=1).astype(int)
    down_4 = (ret1d <= -0.04).sum(axis=1).astype(int)

    return pd.DataFrame(
        {
            "pct_above_sma50": pct_above_50.fillna(0.0).round(2),
            "up_4pct_count": up_4,
            "down_4pct_count": down_4,
        },
        index=panel.index,
    )
