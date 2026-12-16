"""Comprehensive E2E Production Readiness, Security, Leakage Audit, Pipeline & Paper-Trade Tests."""

from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.engines.data_ingestion.providers.base import FreshnessStatus
from app.engines.data_ingestion.resampler import MultiTimeframeResampler
from app.engines.data_ingestion.universe import InstrumentMasterRegistry
from app.engines.data_ingestion.validator import ValidationReport
from app.engines.ml.features import FeatureEngineer
from app.engines.ml.model_manager import ModelManager
from app.engines.risk.manager import RiskManagementEngine
from app.engines.signals.deduplicator import SignalDuplicateController
from app.engines.technical.indicators import TechnicalAnalysisEngine
from app.main import app
from app.schemas.signal import HorizonType, SignalAction
from app.schemas.terminal import PaperTradeOpenRequest
from app.services.portfolio_service import PortfolioStateService
from app.services.signal_service import SignalService

IST = ZoneInfo("Asia/Kolkata")


def _make_ohlcv(bars: int = 160, seed: int = 7, base: float = 1500.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01 15:30:00", periods=bars, freq="B", tz=IST)
    closes = base * np.cumprod(1.0 + rng.normal(0.0012, 0.011, size=bars))
    opens = closes * (1.0 + rng.normal(0.0, 0.0025, size=bars))
    highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.004, 0.002, size=bars)))
    lows = np.minimum(opens, closes) - np.abs(rng.normal(0.004, 0.002, size=bars)) * opens
    vols = rng.integers(900_000, 3_500_000, size=bars)
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols}, index=idx)


def test_zero_lookahead_in_anchored_vwap_and_ml_features() -> None:
    df_short = _make_ohlcv(100, seed=10)
    df_ext = pd.concat([df_short, _make_ohlcv(20, seed=99, base=400.0)])
    # Ensure future timestamps strictly follow df_short
    df_ext.index = pd.date_range(df_short.index[0], periods=120, freq="B", tz=IST)

    tech = TechnicalAnalysisEngine()
    enr_short = tech.compute_dataframe(df_short)
    enr_ext = tech.compute_dataframe(df_ext)

    # Historical anchored_vwap at bars 0..99 must remain invariant to extreme future lows
    np.testing.assert_allclose(
        enr_short["anchored_vwap"].to_numpy(),
        enr_ext["anchored_vwap"].iloc[:100].to_numpy(),
        rtol=1e-6,
    )

    # FeatureEngineer must NOT broadcast current regime snapshot across historical rows
    # and must NOT emit removed placeholder context columns.
    fe = FeatureEngineer()
    f1 = fe.build_features(enr_short, context_meta={"regime_code": 3.0})
    f2 = fe.build_features(enr_short, context_meta={"regime_code": -3.0})
    assert "india_vix_level" not in f1.columns
    assert np.allclose(f1["regime_code"].iloc[:-1], f2["regime_code"].iloc[:-1])
    assert float(f2["regime_code"].iloc[-1]) == -3.0

    # Weekly resampler must never emit future-dated candle timestamps
    wk = MultiTimeframeResampler().resample(df_short.iloc[:62], "1d", "1wk")
    assert wk.index.max() <= df_short.iloc[:62].index.max()


def test_bse_universe_lookup_and_wait_deduplication_and_risk_side() -> None:
    reg = InstrumentMasterRegistry()
    bse_rel = reg.get("RELIANCE", "BSE")
    assert bse_rel.exchange == "BSE"
    assert bse_rel.yahoo_symbol == "RELIANCE.BO"

    dedup = SignalDuplicateController()
    st1, dup1 = dedup.register_or_deduplicate(
        "RELIANCE", "NSE", "ST_EMA20_PULLBACK", SignalAction.BUY, HorizonType.SHORT_TERM, 1500.0, 1460.0, "Close < 1460"
    )
    assert not dup1 and st1.status == "ACTIVE"
    _, dup2 = dedup.register_or_deduplicate(
        "RELIANCE", "NSE", "ST_EMA20_PULLBACK", SignalAction.BUY, HorizonType.SHORT_TERM, 1502.0, 1460.0, "Close < 1460"
    )
    assert dup2 is True

    # Transitioning to WAIT must invalidate the prior active directional record
    dedup.register_or_deduplicate(
        "RELIANCE", "NSE", "ST_EMA20_PULLBACK", SignalAction.WAIT, HorizonType.SHORT_TERM, 1500.0, None, "Reverted"
    )
    assert st1.status == "INVALIDATED"

    # SELL position sizing should calculate costs accurately using SELL opening leg
    rm = RiskManagementEngine()
    sell_sz = rm.calculate_position_size(
        capital_inr=500_000.0,
        risk_pct=1.0,
        entry_price=1500.0,
        stop_loss=1530.0,
        avg_daily_turnover_inr=200_000_000.0,
        mode="INTRADAY",
        direction="SELL",
    )
    assert sell_sz["final_quantity"] > 0
    assert sell_sz["est_execution_cost_inr"] > 0


def test_paper_portfolio_cash_and_stop_validation(tmp_path: Path) -> None:
    svc = PortfolioStateService(state_path=tmp_path / "state.json", initial_capital_inr=100_000.0)
    # Invalid stop loss >= entry on BUY rejected
    with pytest.raises(ValueError, match="stop_loss"):
        svc.open_paper_trade(
            PaperTradeOpenRequest(
                symbol="RELIANCE",
                exchange="NSE",
                side="BUY",
                entry_price=1500.0,
                quantity=10,
                stop_loss=1550.0,
                target_1=1600.0,
            )
        )

    # Exceeding available ₹1,00,000 capital rejected
    with pytest.raises(ValueError, match="Insufficient available paper capital"):
        svc.open_paper_trade(
            PaperTradeOpenRequest(
                symbol="RELIANCE",
                exchange="NSE",
                side="BUY",
                entry_price=1500.0,
                quantity=100,
                stop_loss=1450.0,
                target_1=1600.0,
            )
        )

    opened = svc.open_paper_trade(
        PaperTradeOpenRequest(
            symbol="RELIANCE",
            exchange="NSE",
            side="BUY",
            entry_price=1500.0,
            quantity=10,
            stop_loss=1450.0,
            target_1=1560.0,
        )
    )
    assert opened.status == "OPEN"
    assert opened.allocated_capital_inr == 15_000.0


def test_security_auth_ssrf_path_traversal_and_compliance(monkeypatch, tmp_path: Path) -> None:
    # Path traversal check in ModelManager
    mgr = ModelManager(artifacts_root=tmp_path)
    with pytest.raises(ValueError):
        mgr._model_dir("../escape", "short_term")

    # Enforce auth & SSRF protections on live API endpoints
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("API_AUTH_KEY", "test-prod-api-key-999")
    get_settings.cache_clear()

    try:
        client = TestClient(app)

        # Compliance & health endpoints remain inspectable
        comp = client.get("/api/v1/monitoring/compliance")
        assert comp.status_code == 200
        assert comp.json()["auto_trading_enabled"] is False
        assert comp.headers.get("x-content-type-options") == "nosniff"
        assert comp.headers.get("x-frame-options") == "DENY"

        # Unauthenticated mutation blocked with 401
        unauth = client.post("/api/v1/portfolio/watchlists", json={"name": "Unauthorized"})
        assert unauth.status_code == 401

        # Token exchange via /api/v1/auth/token succeeds
        tok_resp = client.post("/api/v1/auth/token", json={"api_key": "test-prod-api-key-999"})
        assert tok_resp.status_code == 200
        bearer = tok_resp.json()["access_token"]
        headers = {"Authorization": f"Bearer {bearer}"}

        # SSRF webhook host rejected cleanly (422) even when authenticated
        ssrf = client.put(
            "/api/v1/monitoring/alert-preferences",
            json={"web_push_webhook_url": "http://169.254.169.254/latest/meta-data"},
            headers=headers,
        )
        assert ssrf.status_code == 422
    finally:
        get_settings.cache_clear()


def test_screener_scans_beyond_limit_and_filters_afterwards() -> None:
    sig_svc = SignalService()
    # Explicit capability injection replaced the old bound-method sniffing.
    sig_svc.data_engine.supports_live_batch_fetch = False
    df_rel = _make_ohlcv(140, seed=1)
    df_hal = _make_ohlcv(140, seed=2)

    def _mock_batch(items, timeframe="1d", period=None, min_bars=20, enforce_freshness=False, max_workers=6):
        out = {}
        for sym, exch in items:
            d = df_hal if sym == "HAL" else df_rel
            out[(sym, exch)] = ValidationReport(
                passed=True,
                cleaned_df=d,
                warnings=[],
                is_stale=False,
                allow_signal_generation=True,
                data_age_seconds=5.0,
            )
        return out

    with (
        patch.object(sig_svc.data_engine, "fetch_batch_ohlcv", side_effect=_mock_batch),
        patch.object(sig_svc, "_get_cached_nifty_df", return_value=df_rel),
        patch.object(
            sig_svc.data_engine,
            "fetch_ohlcv",
            return_value=ValidationReport(passed=True, cleaned_df=df_rel, allow_signal_generation=True),
        ),
    ):
        sig_svc.data_engine.last_fetch_meta = {"provider_name": "mock_live", "freshness_status": FreshnessStatus.LIVE.value}
        res = sig_svc._run_screener_sync(
            horizon=HorizonType.SHORT_TERM,
            universe="ALL",
            sector_filter="Defence",
            limit=2,
        )
    # HAL is late in INDIAN_EQUITIES (#16); previously [:limit] truncated to top-2 before filtering!
    assert any(item.symbol == "HAL" for item in res.items)
