"""Historical Pattern Matching Diagnostic (research-only, adapted from pranjal-joshi/Screeni-py, MIT)."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


def _z_norm(arr: np.ndarray) -> np.ndarray:
    std = float(np.std(arr))
    if std < 1e-9:
        return np.zeros_like(arr, dtype=float)
    return (arr - float(np.mean(arr))) / std


def find_similar_historical_windows(
    df: pd.DataFrame,
    window_bars: int = 20,
    forward_bars: int = 5,
    top_k: int = 5,
) -> List[Dict[str, object]]:
    """Find top-k non-overlapping historical windows most similar to the latest close-return pattern."""
    if df is None or "close" not in df.columns or len(df) < (window_bars * 2 + forward_bars + 2):
        return []

    close = pd.to_numeric(df["close"], errors="coerce").dropna()
    rets = close.pct_change().dropna()
    if len(rets) < window_bars * 2 + forward_bars:
        return []

    vals = rets.to_numpy(dtype=float)
    idx = rets.index
    target_vec = _z_norm(vals[-window_bars:])
    target_norm = float(np.linalg.norm(target_vec))
    if target_norm < 1e-9:
        return []

    candidates: List[Dict[str, object]] = []
    max_start = len(vals) - (window_bars * 2) - forward_bars
    for start in range(0, max_start + 1):
        end = start + window_bars
        cand_vec = _z_norm(vals[start:end])
        cand_norm = float(np.linalg.norm(cand_vec))
        if cand_norm < 1e-9:
            continue
        sim = float(np.dot(target_vec, cand_vec) / (target_norm * cand_norm))
        entry_px = float(close.loc[idx[end - 1]])
        fwd_px = float(close.loc[idx[end - 1 + forward_bars]])
        fwd_ret = ((fwd_px / entry_px) - 1.0) * 100.0 if entry_px > 0 else 0.0
        candidates.append(
            {
                "start_idx": start,
                "start_date": str(idx[start])[:10],
                "end_date": str(idx[end - 1])[:10],
                "similarity": round(sim, 4),
                "forward_return_pct": round(fwd_ret, 2),
            }
        )

    candidates.sort(key=lambda r: float(r["similarity"]), reverse=True)
    selected: List[Dict[str, object]] = []
    for cand in candidates:
        s = int(cand["start_idx"])
        if any(abs(s - int(prev["start_idx"])) < window_bars for prev in selected):
            continue
        selected.append(cand)
        if len(selected) >= top_k:
            break

    for row in selected:
        row.pop("start_idx", None)
    return selected
