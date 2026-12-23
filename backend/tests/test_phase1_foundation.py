"""Phase 1 foundation: one analysis snapshot, one scheduler, shared state, hardening."""

import asyncio
import json
import uuid

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine, text

from app.core.concurrency import heavy_job_slot, reset_heavy_job_limits
from app.core.config import Settings, get_settings
from app.core.rate_limit import SlidingWindowLimiterMiddleware
from app.engines.analysis.snapshot import HORIZON_PROFILES, get_horizon_profile
from app.engines.data_ingestion.indian_stock_data import IndianStockDataEngine
from app.engines.data_ingestion.source import supports_live_batch_fetch
from app.engines.data_ingestion.validator import ValidationReport
from app.schemas.signal import HorizonType
from app.services.signal_service import SignalService
from app.services.state_store import JsonStateStore, PostgresStateStore, get_state_store
from app.workers.scan_schedule import SCAN_INTERVALS, build_beat_schedule

_ML_STUB = {
    "production_ready": True,
    "bullish_probability": 0.62,
    "bearish_probability": 0.38,
    "validation_roc_auc": 0.58,
    "ml_score": 18.0,
    "prob_target1_before_sl": 0.57,
    "prediction_uncertainty": 0.12,
    "model_agreement": 0.75,
    "prediction_reliability": 0.68,
    "per_model_metrics": {
        "xgboost": {"prob_calibrated": 0.61, "is_calibrated": True},
        "lightgbm": {"prob_calibrated": 0.63, "is_calibrated": True},
        "logistic_regression": {"prob_calibrated": 0.62, "is_calibrated": True},
    },
}


def _ohlcv_bars(n: int = 300, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n, freq="B", tz="UTC")
    base = 1200.0 + np.linspace(0.0, 60.0, n) + np.cumsum(rng.normal(0.0, 3.0, n))
    opens = base + rng.normal(0.0, 1.2, n)
    closes = base + rng.normal(0.0, 1.2, n)
    highs = np.maximum(opens, closes) + np.abs(rng.normal(3.0, 1.0, n))
    lows = np.minimum(opens, closes) - np.abs(rng.normal(3.0, 1.0, n))
    vols = rng.integers(800_000, 2_500_000, n)
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols}, index=idx
    )


def test_horizon_profile_is_the_single_source_of_lookback_and_timeframes() -> None:
    short = get_horizon_profile("short_term")
    assert short["period"] == "2y"
    assert short["scoring_timeframes"] == ("1d", "1wk")
    assert get_horizon_profile("not-a-horizon")["timeframe"] == "1d"
    assert set(HORIZON_PROFILES) == {"scalping", "intraday", "short_term", "swing"}


def test_screener_and_detail_agree_on_direction_score_and_levels(monkeypatch) -> None:
    """Acceptance: identical inputs must yield identical decision, score, MTF label & levels."""
    df = _ohlcv_bars()
    report = ValidationReport(
        passed=True,
        cleaned_df=df,
        warnings=[],
        is_stale=False,
        allow_signal_generation=True,
        data_age_seconds=5.0,
    )

    svc = SignalService()
    engine = IndianStockDataEngine()
    engine.supports_live_batch_fetch = False
    monkeypatch.setattr(engine, "fetch_ohlcv", lambda *a, **k: report)
    monkeypatch.setattr(engine, "fetch_batch_ohlcv", lambda *a, **k: {("RELIANCE", "NSE"): report})
    engine.last_fetch_meta = {"provider_name": "mock_live", "freshness_status": "LIVE"}
    svc.data_engine = engine
    svc.ml_engine.predict_next = lambda **kw: dict(_ML_STUB)

    class _NoopLedger:
        def record_decision(self, signal, data_source=""):
            return {}

        def get_strategy_feedback_multiplier(self, **kwargs):
            return 1.0, {}

        def get_strategy_evidence_context(self, **kwargs):
            return 0, None, None

    svc.decision_ledger = _NoopLedger()
    monkeypatch.setattr(
        "app.services.mlops_service.get_shared_mlops_service",
        lambda: type("_M", (), {"record_prediction": lambda self, **kw: {}})(),
    )

    detail, allow_gen, _is_dup = svc._analyze_stock_sync(
        "RELIANCE", HorizonType.SHORT_TERM, "1d", "NSE", False, False
    )
    assert allow_gen is True
    screener = svc._run_screener_sync(
        horizon=HorizonType.SHORT_TERM,
        universe="ALL",
        custom_symbols=["RELIANCE"],
        limit=5,
    )

    assert screener.items, f"no screener rows; excluded={screener.excluded_stocks}"
    item = screener.items[0]

    assert detail.signal.action == item.action
    assert detail.signal.strategy_id == item.strategy_name
    assert detail.signal.composite_score == item.composite_score
    assert detail.signal.risk_plan.entry_price == item.entry_price
    assert detail.signal.risk_plan.stop_loss == item.stop_loss
    assert detail.signal.risk_plan.target_1 == item.target_1
    assert detail.mtf_alignment_quality == item.mtf_alignment_summary.split(" (")[0]
    # The scoring panel is now the canonical 2-timeframe set, not an accidental 1-TF or 7-TF slice
    assert [i.timeframe for i in detail.mtf_alignment] == ["1d", "1wk"]


def test_single_scheduler_mode_and_shared_interval_table() -> None:
    assert Settings().SCHEDULER_MODE == "celery"
    with pytest.raises(ValidationError):
        Settings(SCHEDULER_MODE="both")

    from app.main import inprocess_scheduler_enabled

    assert inprocess_scheduler_enabled() is False

    beat = build_beat_schedule()
    scan_entries = [k for k, v in beat.items() if v["task"] == "app.workers.tasks.scheduled_interval_scan"]
    # Only intervals enabled by default are scheduled; disabled 1m/3m/30m scans must not
    # flood the worker every few seconds.
    assert len(scan_entries) == sum(
        1 for c in SCAN_INTERVALS.values() if c["task"] == "scan" and c.get("default_enabled", True)
    )
    for interval, cfg in SCAN_INTERVALS.items():
        key = f"scan-{interval}-{cfg['horizon']}"
        if cfg["task"] == "scan" and not cfg.get("default_enabled", True):
            assert key not in beat
    assert "scan-1m-scalping" not in beat
    assert "scan-3m-scalping" not in beat
    assert "scan-30m-intraday" not in beat
    assert "scan-5m-scalping" in beat
    assert "scan-15m-intraday" in beat

    from app.services.automation_service import INTERVAL_SECONDS as service_seconds

    assert service_seconds == {k: int(v["seconds"]) for k, v in SCAN_INTERVALS.items()}


def test_state_store_json_fallback_roundtrip(tmp_path) -> None:
    path = tmp_path / "ledger_state.json"
    store = get_state_store("signal_decision_ledger", path)
    assert isinstance(store, JsonStateStore)
    assert store.read() is None
    store.write({"entries": [{"signal_id": "S1"}]})
    assert JsonStateStore(path).read()["entries"][0]["signal_id"] == "S1"


def test_postgres_state_store_versions_payloads(tmp_path) -> None:
    url = f"sqlite:///{(tmp_path / 'state.db').as_posix()}"
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE signal_state ("
                "domain VARCHAR(64) PRIMARY KEY, payload JSON NOT NULL, "
                "version INTEGER NOT NULL DEFAULT 1, updated_at DATETIME)"
            )
        )
    store = PostgresStateStore("automation_state", sync_url=url)
    store.write({"automation_enabled": True})
    assert store.read() == {"automation_enabled": True}
    store.write({"automation_enabled": False})
    assert store.read() == {"automation_enabled": False}
    with engine.connect() as conn:
        version = conn.execute(
            text("SELECT version FROM signal_state WHERE domain = 'automation_state'")
        ).scalar()
    assert int(version) == 2


def test_decision_ledger_persists_through_state_store(tmp_path) -> None:
    from app.services.decision_ledger import SignalDecisionLedgerService

    path = tmp_path / "ledger.json"
    ledger = SignalDecisionLedgerService(state_path=path)
    ledger._save(
        {
            "entries": [{"signal_id": "S1"}],
            "disabled_strategies": {},
            "strategy_rolling_metrics": {},
            "last_health_check_at": None,
        }
    )
    assert json.loads(path.read_text(encoding="utf-8"))["entries"][0]["signal_id"] == "S1"
    assert SignalDecisionLedgerService(state_path=path)._load()["entries"][0]["signal_id"] == "S1"


def test_decision_ledger_caches_reads_but_sees_external_writes(tmp_path) -> None:
    from app.services.decision_ledger import SignalDecisionLedgerService

    path = tmp_path / "ledger.json"
    ledger = SignalDecisionLedgerService(state_path=path)
    ledger._save(
        {
            "entries": [],
            "disabled_strategies": {},
            "strategy_rolling_metrics": {},
            "last_health_check_at": None,
        }
    )
    assert ledger.list_entries() == []
    assert ledger.list_entries() == []  # served from the parse cache

    # Another process writes the same file: the next read must not return the stale copy.
    JsonStateStore(path).write(
        {
            "entries": [{"signal_id": "S2"}],
            "disabled_strategies": {},
            "strategy_rolling_metrics": {},
            "last_health_check_at": None,
        }
    )
    assert ledger.list_entries()[0]["signal_id"] == "S2"


def test_rate_limiter_enforces_a_true_sliding_window() -> None:
    middleware = SlidingWindowLimiterMiddleware(app=lambda scope, receive, send: None)
    key = f"sliding-{uuid.uuid4().hex[:8]}"

    async def _run():
        return [await middleware._check_limit(key, 2, 60) for _ in range(3)]

    results = asyncio.run(_run())
    assert results[0][0] is True and results[1][0] is True
    assert results[2][0] is False
    assert results[2][2] >= 1


def test_heavy_job_slot_rejects_when_queue_is_full(monkeypatch) -> None:
    from fastapi import HTTPException

    reset_heavy_job_limits()
    monkeypatch.setenv("HEAVY_JOB_QUEUE_TIMEOUT_SECONDS", "0.05")
    get_settings.cache_clear()

    async def _run() -> int:
        async with heavy_job_slot("user-1", "optuna"):
            with pytest.raises(HTTPException) as exc:
                async with heavy_job_slot("user-1", "optuna"):
                    pass
            return exc.value.status_code

    try:
        assert asyncio.run(_run()) == 429
    finally:
        get_settings.cache_clear()
        reset_heavy_job_limits()


def test_heavy_post_routes_require_authentication(monkeypatch) -> None:
    from fastapi.testclient import TestClient

    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("API_AUTH_KEY", "phase1-test-api-key-123")
    get_settings.cache_clear()
    try:
        from app.main import app

        client = TestClient(app)
        assert client.post("/api/v1/screener/scan", json={}).status_code == 401
        assert client.post("/api/v1/performance/validate", json={"symbol": "RELIANCE"}).status_code == 401
        assert client.post("/api/v1/performance/optimize", json={"symbol": "RELIANCE"}).status_code == 401
    finally:
        get_settings.cache_clear()


def test_data_source_capability_replaces_bound_method_sniffing() -> None:
    engine = IndianStockDataEngine()
    assert supports_live_batch_fetch(engine) is True
    engine.supports_live_batch_fetch = False
    assert supports_live_batch_fetch(engine) is False


def test_sequence_models_fail_with_actionable_message_without_torch(monkeypatch) -> None:
    from app.engines.ml import models_sequence

    monkeypatch.setattr(models_sequence, "TORCH_AVAILABLE", False)
    monkeypatch.setattr(models_sequence, "TORCH_IMPORT_ERROR", "install torch")
    with pytest.raises(RuntimeError, match="install torch"):
        models_sequence.require_torch()
