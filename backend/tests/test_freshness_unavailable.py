"""Tests ensuring UNAVAILABLE market data is treated as stale and never generates actionable signals."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.engines.analysis.snapshot import build_analysis_snapshot
from app.engines.data_ingestion.indian_stock_data import IndianStockDataEngine
from app.engines.data_ingestion.providers.base import FreshnessStatus, ProviderFetchResult
from app.engines.data_ingestion.validator import ValidationReport
from app.main import app
from app.services.signal_presets import freshness_state


def _sample_df(n: int = 80) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="B", tz="Asia/Kolkata")
    close = np.linspace(1000.0, 1100.0, n)
    return pd.DataFrame(
        {
            "open": close * 0.998,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(n, 1_000_000.0),
        },
        index=idx,
    )


def test_freshness_state_marks_unavailable_as_stale_blocked() -> None:
    rep = SimpleNamespace(source_provider="none", freshness_status="UNAVAILABLE", is_stale=False)
    is_stale, is_delayed, label = freshness_state(rep)
    assert is_stale is True
    assert is_delayed is True
    assert label == "STALE_BLOCKED"

    is_stale2, is_delayed2, label2 = freshness_state(None, {"freshness_status": "UNAVAILABLE"})
    assert is_stale2 is True
    assert is_delayed2 is True
    assert label2 == "STALE_BLOCKED"


def test_fetch_ohlcv_marks_unavailable_provider_result_stale_and_blocks_signals() -> None:
    engine = IndianStockDataEngine()
    df = _sample_df(80)

    class _UnavailableRouter:
        providers = []

        def fetch_candles(self, **kwargs):  # noqa: ANN003
            return ProviderFetchResult(
                success=True,
                provider_name="stub_unavailable",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                df=df,
            )

    engine.router = _UnavailableRouter()  # type: ignore[assignment]
    engine._bhavcopy_ohlcv_result = lambda *a, **kw: None  # type: ignore[method-assign]

    rep = engine.fetch_ohlcv("RELIANCE", timeframe="1d", exchange="NSE", period="6mo", min_bars=20)
    assert rep.freshness_status == "UNAVAILABLE"
    assert rep.is_stale is True
    assert rep.allow_signal_generation is False


def test_build_analysis_snapshot_blocks_signals_on_unavailable_report() -> None:
    df = _sample_df(80)
    rep = ValidationReport(
        passed=True,
        cleaned_df=df,
        is_stale=False,
        allow_signal_generation=True,
        freshness_status="UNAVAILABLE",
        fetch_meta={"freshness_status": "UNAVAILABLE"},
    )
    stub_engine = SimpleNamespace(
        get_instrument_meta=lambda sym, exch: SimpleNamespace(
            symbol=sym, exchange=exch, sector="Energy", tick_size=0.05, fno_ban_active=False, surveillance_tier="NONE"
        ),
        last_fetch_meta={"freshness_status": "UNAVAILABLE"},
    )
    snap = build_analysis_snapshot(
        stub_engine,
        "RELIANCE",
        "short_term",
        exchange="NSE",
        preloaded_report=rep,
        benchmark_df=df,
    )
    assert snap.is_stale is True
    assert snap.allow_signal_generation is False


def test_signals_generate_endpoint_creates_no_actionable_signal_when_unavailable(monkeypatch) -> None:
    from app.api.v1 import signals as signals_mod
    from app.db.session import get_db

    df = _sample_df(80)
    unavail_rep = ValidationReport(
        passed=True,
        cleaned_df=df,
        is_stale=False,
        allow_signal_generation=True,
        freshness_status="UNAVAILABLE",
        fetch_meta={"freshness_status": "UNAVAILABLE"},
    )
    svc = signals_mod._signal_service
    monkeypatch.setattr(svc.data_engine, "fetch_ohlcv", lambda *a, **kw: unavail_rep)
    monkeypatch.setattr(svc, "_get_sector_momentum_pct", lambda *a, **kw: 0.0)

    class _NoopDB:
        async def execute(self, *a, **kw):
            return SimpleNamespace(scalar_one_or_none=lambda: None)
        def add(self, *a, **kw):
            pass
        async def commit(self):
            pass
        async def rollback(self):
            pass

    async def _override_db():
        yield _NoopDB()

    app.dependency_overrides[get_db] = _override_db
    try:
        client = TestClient(app)
        resp = client.get("/api/v1/signals/generate/RELIANCE?horizon=short_term")
        assert resp.status_code == 200
        body = resp.json()
        assert body["action"] == "WAIT"
        assert body["is_stale"] is True
        assert body["risk_plan"]["approved"] is False
    finally:
        app.dependency_overrides.pop(get_db, None)


def test_celery_incremental_refresh_creates_no_actionable_signal_when_unavailable(monkeypatch) -> None:
    from app.workers import tasks as tasks_mod
    from app.services import refresh_service as refresh_mod
    from app.services import signal_service as sig_mod

    df = _sample_df(80)
    unavail_rep = ValidationReport(
        passed=True,
        cleaned_df=df,
        is_stale=False,
        allow_signal_generation=True,
        source_provider="none",
        freshness_status="UNAVAILABLE",
        fetch_meta={"provider_name": "none", "freshness_status": "UNAVAILABLE"},
    )
    svc = sig_mod.get_shared_signal_service()
    monkeypatch.setattr(svc.data_engine, "fetch_ohlcv", lambda *a, **kw: unavail_rep)
    monkeypatch.setattr(svc, "_get_sector_momentum_pct", lambda *a, **kw: 0.0)

    recorded_actions: list[str] = []
    orig_analyze = svc.analyze_stock

    async def _spy_analyze(*args, **kwargs):
        res = await orig_analyze(*args, **kwargs)
        recorded_actions.append(res.signal.action.value)
        return res

    monkeypatch.setattr(svc, "analyze_stock", _spy_analyze)
    monkeypatch.setattr(refresh_mod.IncrementalRefreshService, "_resolve_active_db", lambda self, db: _async_val(db))
    monkeypatch.setattr(refresh_mod.IncrementalRefreshService, "_upsert_bars", lambda *a, **kw: _async_val(0))
    monkeypatch.setattr(refresh_mod.IncrementalRefreshService, "_invalidate_symbol_caches", lambda *a, **kw: _async_val(0))
    orig_irs_cls = refresh_mod.IncrementalRefreshService
    monkeypatch.setattr(refresh_mod, "IncrementalRefreshService", lambda: orig_irs_cls(data_engine=svc.data_engine))

    class _NoopWorkerDB:
        async def execute(self, *a, **kw):
            return SimpleNamespace(scalar_one_or_none=lambda: None)
        def add(self, *a, **kw):
            pass
        async def commit(self):
            pass
        async def rollback(self):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *a):
            return False

    class _FakeEngine:
        async def dispose(self):
            pass

    monkeypatch.setattr("app.db.session.create_worker_session_factory", lambda: (_FakeEngine(), lambda: _NoopWorkerDB()))

    res = tasks_mod.scheduled_incremental_refresh(timeframes=["1d"])
    assert res["freshness_status"] == "UNAVAILABLE"
    assert recorded_actions and all(a == "WAIT" for a in recorded_actions)


async def _async_val(v):
    return v
