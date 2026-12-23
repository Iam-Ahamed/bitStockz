"""Pytest shared fixtures generating deterministic synthetic OHLCV market series."""

import os

# Isolate all tests from live Postgres, Redis, and on-disk arbiter state regardless of
# container environment variables (e.g., docker-compose sets STATE_STORE_BACKEND=postgres).
os.environ["STATE_STORE_BACKEND"] = "json"
os.environ["ARBITER_STATE_BACKEND"] = "off"
os.environ["REQUIRE_DB_PERSISTENCE"] = "false"
os.environ["REDIS_URL"] = "redis://127.0.0.1:1/0"
os.environ["REDIS_HOST"] = "127.0.0.1"
os.environ["REDIS_PORT"] = "1"
os.environ["DATABASE_URL"] = "postgresql+asyncpg://test:test@127.0.0.1:1/bitstockz_test"
os.environ["DATABASE_SYNC_URL"] = "postgresql+psycopg2://test:test@127.0.0.1:1/bitstockz_test"
os.environ["POSTGRES_HOST"] = "127.0.0.1"
os.environ["POSTGRES_PORT"] = "1"

import numpy as np
import pandas as pd
import pytest

from app.core.config import get_settings

get_settings.cache_clear()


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
