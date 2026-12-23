"""Regression tests for Phase 1 audit fixes (items 2, 4, 5, 6, 7, 8)."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pandas as pd

from app.engines.ml.features import FEATURE_COLUMNS
from app.engines.ml.predictor import MLPredictionEngine


def test_predictor_audit_shap_stability_runs_without_name_error(monkeypatch):
    class _FakeExplainer:
        def __init__(self, model):
            self.model = model

        def shap_values(self, sample_x):
            return np.ones((len(sample_x), len(FEATURE_COLUMNS)), dtype=float) * 0.05

    monkeypatch.setattr("app.engines.ml.predictor.shap.TreeExplainer", _FakeExplainer)
    X = pd.DataFrame(
        np.zeros((10, len(FEATURE_COLUMNS)), dtype=float),
        columns=FEATURE_COLUMNS,
    )
    fold_models = [
        (object(), np.array([0, 1, 2])),
        (object(), np.array([3, 4, 5])),
        (object(), np.array([6, 7, 8])),
    ]
    res = MLPredictionEngine._audit_shap_stability(fold_models, X)
    assert res["status"] == "evaluated"
    assert res["folds_evaluated"] == 3


def test_mlops_get_paper_trade_summary_uses_portfolio_service(monkeypatch, tmp_path):
    from app.services.mlops_service import ContinuousLearningService

    fake_perf = SimpleNamespace(
        total_trades=4,
        win_rate_pct=75.0,
        monthly_performance=[
            SimpleNamespace(pnl=1200.0),
            SimpleNamespace(pnl=-200.0),
        ],
        profit_factor=3.5,
        expectancy_pct=1.8,
        max_drawdown_pct=2.1,
    )
    fake_ps = SimpleNamespace(compute_paper_performance=lambda: fake_perf)
    monkeypatch.setattr(
        "app.services.portfolio_service.get_shared_portfolio_service",
        lambda: fake_ps,
    )

    svc = ContinuousLearningService(state_path=tmp_path / "mlops_state.json")
    summary = svc.get_paper_trade_summary()
    assert summary["available"] is True
    assert summary["total_closed_trades"] == 4
    assert summary["total_net_pnl_inr"] == 1000.0
    assert summary["expectancy_inr"] == 250.0
    assert summary["expectancy_pct"] == 1.8


def test_scheduled_outcome_evaluation_uses_real_alert_engine(monkeypatch):
    from app.workers import tasks

    sentinel_alert_engine = object()
    captured = {}

    class _FakeLedger:
        def evaluate_outcomes_against_market(self, data_engine=None):
            return {"evaluated": 0}

        def evaluate_rolling_auto_disable(self):
            return {"disabled": []}

        def compute_rolling_outcome_analytics(self, windows=(30, 60), persist=True):
            return {"windows": {"30d": {"total_resolved": 0}}}

        def check_degradation_and_alert(self, analytics=None, alert_engine=None):
            captured["alert_engine"] = alert_engine
            return {"retrain_recommended": False}

    monkeypatch.setattr("app.services.decision_ledger.get_shared_decision_ledger", lambda: _FakeLedger())
    monkeypatch.setattr("app.engines.data_ingestion.indian_stock_data.get_shared_data_engine", lambda: object())
    monkeypatch.setattr("app.engines.alerts.notifier.get_shared_alert_engine", lambda: sentinel_alert_engine)

    res = tasks.scheduled_outcome_evaluation()
    assert res["degradation"] == {"retrain_recommended": False}
    assert captured["alert_engine"] is sentinel_alert_engine


def test_automation_health_check_alert_failure_does_not_raise_name_error(monkeypatch, tmp_path):
    from app.services.automation_service import AutomationOrchestratorService

    svc = AutomationOrchestratorService(state_path=tmp_path / "auto_state.json")
    monkeypatch.setattr(
        "app.services.signal_service.get_shared_signal_service",
        lambda: SimpleNamespace(data_engine=object()),
    )
    monkeypatch.setattr(
        "app.services.mlops_service.get_shared_mlops_service",
        lambda: SimpleNamespace(verify_mature_outcomes=lambda: {"verified": 0}),
    )
    monkeypatch.setattr(
        "app.services.automation_service.get_shared_decision_ledger",
        lambda: SimpleNamespace(
            evaluate_outcomes_against_market=lambda data_engine=None: {"newly_resolved": 0},
            evaluate_rolling_auto_disable=lambda: {
                "newly_disabled": ["MOMENTUM_BREAKOUT"],
                "disabled_count": 1,
                "disabled_strategies": {"MOMENTUM_BREAKOUT": {"reason": "PF < 1.0"}},
            },
        ),
    )
    failing_alert_eng = SimpleNamespace(
        dispatch_event=AsyncMock(side_effect=RuntimeError("webhook down"))
    )
    monkeypatch.setattr(
        "app.services.automation_service.get_shared_alert_engine",
        lambda: failing_alert_eng,
    )
    monkeypatch.setattr(
        "app.services.automation_service.broadcast_ws_event",
        AsyncMock(),
    )

    out = asyncio.run(svc.run_daily_strategy_health_check())
    assert out["status"] == "COMPLETED"
    assert out["auto_disable"]["newly_disabled"] == ["MOMENTUM_BREAKOUT"]


def test_signal_service_uses_inst_meta_for_sector_in_ledger():
    import inspect
    from app.services import signal_service

    src = inspect.getsource(signal_service.SignalService._analyze_stock_sync)
    assert '"inst_meta" in locals()' in src
    assert '"inst" in locals()' not in src


def test_ablate_causal_smc_script_imports_cleanly():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "ablate_causal_smc.py"
    spec = importlib.util.spec_from_file_location("ablate_causal_smc", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "TechnicalAnalysisEngine")
