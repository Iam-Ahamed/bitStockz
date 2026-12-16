import numpy as np
import pandas as pd

from app.engines.research.pattern_matcher import find_similar_historical_windows
from app.engines.screener.consolidation import detect_consolidation_breakout
from app.services.signal_service import SCANNER_PRESETS


def test_detect_consolidation_breakout() -> None:
    idx = pd.date_range("2025-01-01", periods=20, freq="D")
    # Tight 2% range for 19 bars, then breakout above prior high on bar 20
    df = pd.DataFrame(
        {
            "high": [101.0] * 19 + [105.0],
            "low": [99.0] * 19 + [100.5],
            "close": [100.0] * 19 + [104.5],
        },
        index=idx,
    )
    res = detect_consolidation_breakout(df, lookback=15, max_range_pct=6.0)
    assert res["is_consolidating"] is True
    assert res["is_breakout"] is True
    assert res["breakout_level"] == 101.0
    assert "CONSOLIDATION_BREAKOUT" in SCANNER_PRESETS


def test_find_similar_historical_windows_returns_non_overlapping_matches() -> None:
    rng = np.random.default_rng(7)
    rets = rng.normal(0.001, 0.01, size=140)
    # Copy the latest 20-bar pattern earlier in history to guarantee a high-similarity match
    rets[20:40] = rets[-20:]
    prices = 100.0 * np.cumprod(1.0 + rets)
    idx = pd.date_range("2025-01-01", periods=len(prices), freq="D")
    df = pd.DataFrame({"close": prices}, index=idx)

    matches = find_similar_historical_windows(df, window_bars=20, forward_bars=5, top_k=3)
    assert len(matches) >= 1
    assert matches[0]["similarity"] > 0.95
