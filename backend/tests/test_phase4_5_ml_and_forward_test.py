"""Phase 4 & Phase 5 Verification Tests: ML Null-Probability Policy & Forward-Test Dashboard."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

ROOT_DIR = Path(__file__).resolve().parents[2]


def test_phase4_ml_evaluation_artifact_enforces_null_probability_when_unreliable() -> None:
    p = ROOT_DIR / "docs" / "phase4_ml_evaluation_results.json"
    assert p.exists()
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["ml_improves_baseline"] is False
    assert data["probability_reliable"] is False
    assert data["ml_probability_display_policy"].startswith("NULL")


def test_phase5_frozen_config_safety_and_parameters() -> None:
    cfg_path = ROOT_DIR / "docs" / "phase5_frozen_strategy_config.json"
    assert cfg_path.exists()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["strategy_id"] == "R_XSEC_RS_MONTHLY_V3"
    assert cfg["auto_trading_enabled"] is False
    assert cfg["ml_enabled"] is False
    assert cfg["model_version"] is None
    assert cfg["promotion_eligible"] is False
    assert cfg["forward_test_duration_days"] == 90


def test_phase5_forward_test_monitoring_endpoint() -> None:
    client = TestClient(app)
    resp = client.get("/api/v1/monitoring/forward-test")
    assert resp.status_code == 200
    body = resp.json()
    assert body["auto_trading_enabled"] is False
    assert body["promotion_eligible"] is False
    assert body["model_calibration"] is None
    for key in (
        "total_signals",
        "executable_signals",
        "completed_trades",
        "winning_trades",
        "losing_trades",
        "net_expectancy_pct",
        "profit_factor",
        "max_drawdown_pct",
        "strategy_wise_performance",
        "market_regime_performance",
        "backtest_vs_forward_diff",
    ):
        assert key in body
