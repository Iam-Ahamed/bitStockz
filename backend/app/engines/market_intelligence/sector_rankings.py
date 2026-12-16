"""Cross-sectional Industry / Sector Group Rankings (adapted from xang1234/stock-screener, Apache-2.0)."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def _pct_return(close: pd.Series, bars: int) -> Optional[float]:
    if len(close) <= bars:
        return None
    prev = float(close.iloc[-1 - bars])
    last = float(close.iloc[-1])
    if prev <= 0:
        return None
    return ((last / prev) - 1.0) * 100.0


def compute_sector_group_rankings(
    datasets: Dict[str, pd.DataFrame],
    sector_map: Dict[str, str],
    benchmark_df: Optional[pd.DataFrame] = None,
) -> List[Dict[str, object]]:
    """Rank sectors cross-sectionally by 5d/20d/60d returns, % > 50 SMA, and RS vs benchmark."""
    bench_20d = 0.0
    if benchmark_df is not None and "close" in benchmark_df.columns:
        b_close = pd.to_numeric(benchmark_df["close"], errors="coerce").dropna()
        b_ret = _pct_return(b_close, 20)
        if b_ret is not None:
            bench_20d = b_ret

    grouped: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    for sym, df in datasets.items():
        sector = sector_map.get(sym)
        if not sector or df is None or "close" not in df.columns:
            continue
        close = pd.to_numeric(df["close"], errors="coerce").dropna()
        if len(close) < 21:
            continue
        r5 = _pct_return(close, 5) or 0.0
        r20 = _pct_return(close, 20) or 0.0
        r60 = _pct_return(close, 60) if len(close) > 60 else r20
        above_50 = 1.0 if len(close) >= 50 and float(close.iloc[-1]) > float(close.tail(50).mean()) else 0.0
        grouped[sector].append(
            {
                "r5": r5,
                "r20": r20,
                "r60": float(r60 or 0.0),
                "above_50": above_50,
            }
        )

    rows: List[Dict[str, object]] = []
    for sector, items in grouped.items():
        avg_5d = float(np.mean([x["r5"] for x in items]))
        avg_20d = float(np.mean([x["r20"] for x in items]))
        avg_60d = float(np.mean([x["r60"] for x in items]))
        pct_above_50 = float(np.mean([x["above_50"] for x in items])) * 100.0
        rs_20d = avg_20d - bench_20d
        composite = 0.25 * avg_5d + 0.45 * avg_20d + 0.30 * avg_60d
        rows.append(
            {
                "sector": sector,
                "stock_count": len(items),
                "avg_return_5d_pct": round(avg_5d, 2),
                "avg_return_20d_pct": round(avg_20d, 2),
                "avg_return_60d_pct": round(avg_60d, 2),
                "rs_vs_benchmark_20d_pct": round(rs_20d, 2),
                "pct_above_sma50": round(pct_above_50, 1),
                "composite_score": round(composite, 3),
            }
        )

    rows.sort(key=lambda r: float(r["composite_score"]), reverse=True)
    for idx, row in enumerate(rows, start=1):
        row["rank"] = idx
    return rows
