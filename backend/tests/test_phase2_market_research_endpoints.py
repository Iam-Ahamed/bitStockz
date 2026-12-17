"""Regression tests for Phase 2: /market breadth, sector-rankings, /research pattern-match, and _parse_period_days."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.engines.data_ingestion.indian_stock_data import IndianStockDataEngine
from app.engines.data_ingestion.validator import ValidationReport
from app.main import app


def _make_ohlcv(n: int = 260, seed: int = 1, trend: float = 0.001) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2026-12-15", periods=n, tz="Asia/Kolkata")
    rets = rng.normal(trend, 0.012, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    open_ = np.roll(close, 1)
    open_[0] = close[0] * 0.995
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    vol = rng.integers(100_000, 1_000_000, size=n)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )


def test_parse_period_days_rejects_non_str_with_value_error():
    with pytest.raises(ValueError, match="period must be a string"):
        IndianStockDataEngine._parse_period_days(500)  # type: ignore[arg-type]

    assert IndianStockDataEngine._parse_period_days("2y") == 730
    assert IndianStockDataEngine._parse_period_days("6mo") == 180
    assert IndianStockDataEngine._parse_period_days("30d") == 30


def test_market_breadth_and_sector_rankings_return_200_with_mocked_data(monkeypatch):
    from app.api.v1 import market as market_api

    fake_insts = [
        SimpleNamespace(symbol="TCS", instrument_type="EQUITY", sector="IT"),
        SimpleNamespace(symbol="INFY", instrument_type="EQUITY", sector="IT"),
        SimpleNamespace(symbol="HDFCBANK", instrument_type="EQUITY", sector="Banking"),
    ]
    captured_calls = []

    def _fake_fetch_batch_ohlcv(items, timeframe="1d", period=None, min_bars=60):
        captured_calls.append((items, timeframe, period, min_bars))
        assert all(isinstance(it, tuple) and len(it) == 2 for it in items)
        assert isinstance(period, str)
        out = {}
        for i, (sym, exch) in enumerate(items):
            out[(sym, exch)] = ValidationReport(
                passed=True,
                cleaned_df=_make_ohlcv(260, seed=10 + i),
            )
        return out

    fake_engine = SimpleNamespace(
        list_universe=lambda exchange="NSE", index_filter=None: fake_insts,
        fetch_batch_ohlcv=_fake_fetch_batch_ohlcv,
    )
    monkeypatch.setattr(market_api._market_service, "data_engine", fake_engine)

    with TestClient(app) as client:
        r_breadth = client.get("/api/v1/market/breadth?universe=NIFTY50")
        assert r_breadth.status_code == 200
        body_b = r_breadth.json()
        assert body_b["universe"] == "NIFTY50"
        assert body_b["universe_count"] == 3
        assert "pct_above_sma20" in body_b

        r_sectors = client.get("/api/v1/market/sector-rankings?universe=NIFTY100")
        assert r_sectors.status_code == 200
        body_s = r_sectors.json()
        assert body_s["universe"] == "NIFTY100"
        assert isinstance(body_s["rankings"], list)
        assert len(body_s["rankings"]) >= 1

    assert len(captured_calls) == 2
    assert ("NIFTY50", "NSE") in captured_calls[1][0]


def test_research_pattern_match_returns_200_with_mocked_data(monkeypatch):
    from app.api.v1 import research as research_api

    captured = {}

    def _fake_fetch_ohlcv(symbol, timeframe="1d", exchange="NSE", period=None):
        captured["args"] = (symbol, timeframe, exchange, period)
        assert isinstance(period, str)
        return ValidationReport(passed=True, cleaned_df=_make_ohlcv(260, seed=42))

    monkeypatch.setattr(
        research_api,
        "get_shared_data_engine",
        lambda: SimpleNamespace(fetch_ohlcv=_fake_fetch_ohlcv),
    )

    with TestClient(app) as client:
        resp = client.get("/api/v1/research/pattern-match/RELIANCE?window_bars=20&forward_bars=5&top_k=3")
        assert resp.status_code == 200
        data = resp.json()
        assert data["symbol"] == "RELIANCE"
        assert data["window_bars"] == 20
        assert data["forward_bars"] == 5
        assert isinstance(data["matches"], list)
        assert len(data["matches"]) == 3
    assert captured["args"][3] == "2y"
