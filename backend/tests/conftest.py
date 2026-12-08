"""Pytest shared fixtures generating deterministic synthetic OHLCV market series."""

import os

# Unit tests must not share arbiter direction memory through the on-disk state store;
# persistence is covered explicitly via injected stores in test_phase5_6_remaining.py.
os.environ.setdefault("ARBITER_STATE_BACKEND", "off")

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_uptrend_df() -> pd.DataFrame:
    """Create 120 realistic daily OHLCV bars exhibiting a clean uptrend."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-01-01", periods=120, freq="B", tz="UTC")
    base = 1000.0 + np.cumsum(rng.normal(loc=2.5, scale=8.0, size=120))
    opens = base + rng.normal(0.0, 2.5, size=120)
    closes = base + rng.normal(1.2, 2.5, size=120)
    highs = np.maximum(opens, closes) + np.abs(rng.normal(4.0, 2.0, size=120))
    lows = np.minimum(opens, closes) - np.abs(rng.normal(4.0, 2.0, size=120))
    volumes = rng.integers(500_000, 3_000_000, size=120)

    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        },
        index=dates,
    )
