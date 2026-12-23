"""Regression tests for Phase 3: path traversal, auth enforcement, heavy_job_slot, and WS tickets."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.core.security import (
    create_access_token,
    create_ws_ticket,
    verify_ws_credentials,
)
from app.engines.ml.model_manager import ModelManager
from app.main import app


def _set_auth(monkeypatch, enabled: bool) -> None:
    monkeypatch.setenv("AUTH_ENABLED", "true" if enabled else "false")
    monkeypatch.setenv("SECRET_KEY", "test-secret-key-at-least-32-chars-long")
    monkeypatch.setenv("API_AUTH_KEY", "test-api-key-at-least-24-chars")
    monkeypatch.setenv("WS_ALLOW_QUERY_TOKEN", "false")
    get_settings.cache_clear()


def test_monitoring_rollback_rejects_bad_version_and_symbol(monkeypatch):
    _set_auth(monkeypatch, enabled=False)
    with TestClient(app) as client:
        r_bad_ver = client.post(
            "/api/v1/monitoring/mlops/rollback",
            json={"symbol": "RELIANCE", "horizon": "short_term", "target_version": "v1/../../x"},
        )
        assert r_bad_ver.status_code == 422

        r_bad_sym = client.post(
            "/api/v1/monitoring/mlops/rollback",
            json={"symbol": "../../etc", "horizon": "short_term", "target_version": "v1"},
        )
        assert r_bad_sym.status_code == 422


@pytest.mark.parametrize("bad_version", ["../../etc", "/etc/passwd", "v1/../../x", "."])
def test_model_manager_rollback_blocks_path_traversal(tmp_path, bad_version):
    mm = ModelManager(artifacts_root=tmp_path)
    with pytest.raises(ValueError, match="Invalid target_version path"):
        mm.rollback_to_version("RELIANCE", "short_term", bad_version)


def test_dashboard_and_outcome_eval_require_auth_when_enabled(monkeypatch):
    _set_auth(monkeypatch, enabled=True)
    with TestClient(app) as client:
        r_dash = client.get("/api/v1/dashboard/summary")
        assert r_dash.status_code == 401

        r_eval = client.post("/api/v1/performance/outcomes/evaluate")
        assert r_eval.status_code == 401


def test_dashboard_and_outcome_eval_succeed_when_auth_disabled_or_token_valid(monkeypatch):
    from app.api.v1 import dashboard as dashboard_api
    from app.api.v1 import performance as perf_api

    monkeypatch.setattr(
        dashboard_api._market_service,
        "get_market_overview",
        lambda db=None: _async_val(
            {
                "ist_timestamp": "2026-12-18T15:30:00+05:30",
                "market_status": "CLOSED",
                "ict_killzone": "NONE",
                "regime": "SIDEWAYS_MARKET",
                "regime_confidence": 0.6,
                "volatility_annualized_pct": 14.0,
                "trend_strength_adx": 20.0,
                "breadth_advancing_pct": 50.0,
                "risk_appetite_score": 50.0,
                "benchmarks": [],
                "notes": [],
            }
        ),
    )
    monkeypatch.setattr(
        dashboard_api._signal_service,
        "run_screener",
        lambda **kwargs: _async_val(SimpleNamespace(items=[])),
    )
    monkeypatch.setattr(
        perf_api._signal_service,
        "decision_ledger",
        SimpleNamespace(
            evaluate_outcomes_against_market=lambda data_engine=None: {"newly_resolved": 0},
            evaluate_rolling_auto_disable=lambda: {"newly_disabled": []},
            compute_rolling_outcome_analytics=lambda windows=(30, 60), persist=True: {
                "windows": {"30d": {"total_resolved": 0}}
            },
            check_degradation_and_alert=lambda analytics=None, alert_engine=None: {
                "retrain_recommended": False
            },
        ),
    )

    _set_auth(monkeypatch, enabled=True)
    token = create_access_token("tester")
    headers = {"Authorization": f"Bearer {token}"}
    with TestClient(app) as client:
        assert client.get("/api/v1/dashboard/summary", headers=headers).status_code == 200
        assert client.post("/api/v1/performance/outcomes/evaluate", headers=headers).status_code == 200

    _set_auth(monkeypatch, enabled=False)
    with TestClient(app) as client:
        assert client.get("/api/v1/dashboard/summary").status_code == 200
        assert client.post("/api/v1/performance/outcomes/evaluate").status_code == 200


async def _async_val(v):
    return v


def test_heavy_job_slot_wraps_dashboard_walkforward_and_ml_train():
    import inspect
    from app.api.v1 import dashboard, ml, performance

    assert "run_screener(" not in inspect.getsource(dashboard.get_dashboard_summary)
    assert "heavy_job_slot(" in inspect.getsource(performance.get_walkforward_comparison)
    assert "heavy_job_slot(" in inspect.getsource(ml.train_and_register_model)


def test_ws_ticket_endpoint_and_single_use_expiry_enforcement(monkeypatch):
    _set_auth(monkeypatch, enabled=True)
    token = create_access_token("ws-browser-user")

    with TestClient(app) as client:
        assert client.post("/api/v1/auth/ws-ticket").status_code == 401
        r_ok = client.post(
            "/api/v1/auth/ws-ticket",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert r_ok.status_code == 200
        ticket = r_ok.json()["ticket"]
        assert ticket

    # Valid ticket works once, then rejected on reuse
    assert verify_ws_credentials(SimpleNamespace(headers={}, query_params={"ticket": ticket})) is True
    assert verify_ws_credentials(SimpleNamespace(headers={}, query_params={"ticket": ticket})) is False

    # Missing/unknown ticket rejected
    assert verify_ws_credentials(SimpleNamespace(headers={}, query_params={})) is False
    assert verify_ws_credentials(SimpleNamespace(headers={}, query_params={"ticket": "invalid"})) is False

    # Expired ticket rejected
    expired_ticket, _ = create_ws_ticket("ws-browser-user", ttl_seconds=-1.0)
    assert verify_ws_credentials(SimpleNamespace(headers={}, query_params={"ticket": expired_ticket})) is False

    # Query token/api_key still rejected when WS_ALLOW_QUERY_TOKEN=false
    assert verify_ws_credentials(SimpleNamespace(headers={}, query_params={"token": token})) is False
    assert verify_ws_credentials(SimpleNamespace(headers={}, query_params={"api_key": "test-api-key-at-least-24-chars"})) is False

    # Auth disabled allows WS without ticket
    _set_auth(monkeypatch, enabled=False)
    assert verify_ws_credentials(SimpleNamespace(headers={}, query_params={})) is True
