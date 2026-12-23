"""Tests for closed-loop outcome evaluation, rolling analytics, and adaptive feedback."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.engines.screener.ranking import RiskAdjustedRankingEngine
from app.main import app
from app.schemas.signal import HorizonType, RiskPlanOut, SignalAction, SignalOut
from app.services.decision_ledger import SignalDecisionLedgerService
from app.workers.scan_schedule import build_beat_schedule


def _make_signal(
    symbol: str,
    action: SignalAction = SignalAction.BUY,
    strategy_name: str = "EMA_PULLBACK_PRO",
    regime: str = "STRONG_BULLISH_TREND",
    entry: float = 100.0,
    stop: float = 95.0,
    t1: float = 108.0,
    t2: float = 115.0,
    ml_prob: float = 0.72,
    model_version: str = "pooled_short_term_v9",
    data_ts: str = "2026-12-01T15:30:00+05:30",
    gen_ts: str | None = None,
) -> SignalOut:
    return SignalOut(
        signal_id=f"SIG-{symbol}-{strategy_name}-{data_ts[:10]}",
        symbol=symbol,
        exchange="NSE",
        timeframe="1d",
        horizon=HorizonType.SHORT_TERM,
        action=action,
        entry_trigger_type="PULLBACK",
        entry_quality_gates=[],
        blocking_reasons=[],
        confidence_score=76.0,
        composite_score=65.0,
        ml_probability=ml_prob,
        strategy_name=strategy_name,
        model_version=model_version,
        model_scope="POOLED_UNIVERSE",
        regime=regime,
        risk_plan=RiskPlanOut(
            approved=True,
            risk_reasons=[],
            risk_warnings=[],
            position_size_multiplier=1.0,
            strategy_id=strategy_name,
            entry_price=entry,
            stop_loss=stop,
            target_1=t1,
            target_2=t2,
            risk_reward_ratio=2.0,
            expected_return_pct=8.0,
            suggested_quantity=10,
        ),
        rationale=["Test signal"],
        component_scores={"technical": 75.0},
        shap_drivers={},
        last_data_update=data_ts,
        is_delayed_data=False,
        data_freshness_label="LIVE",
        generated_at=gen_ts or datetime.now(timezone.utc).isoformat(),
    )


def _bars(rows: list[tuple[float, float, float, float]], start: str = "2026-12-02") -> pd.DataFrame:
    idx = pd.date_range(start, periods=len(rows), freq="B", tz="Asia/Kolkata")
    return pd.DataFrame(
        {
            "open": [r[0] for r in rows],
            "high": [r[1] for r in rows],
            "low": [r[2] for r in rows],
            "close": [r[3] for r in rows],
            "volume": np.full(len(rows), 500_000.0),
        },
        index=idx,
    )


def test_outcome_resolution_tp1_tp2_sl_and_expiry(tmp_path: Path) -> None:
    ledger = SignalDecisionLedgerService(state_path=tmp_path / "ledger.json")

    # 1. BUY hitting TP1 then SL before TP2 -> TARGET_HIT (first_event=TARGET_1)
    ledger.record_decision(_make_signal("INFY", entry=100.0, stop=95.0, t1=108.0, t2=115.0))
    # 2. BUY hitting TP1 and TP2 -> TARGET_2
    ledger.record_decision(_make_signal("TCS", entry=100.0, stop=95.0, t1=108.0, t2=115.0))
    # 3. BUY hitting SL first -> STOP_LOSS
    ledger.record_decision(_make_signal("WIPRO", entry=100.0, stop=95.0, t1=108.0, t2=115.0))
    # 4. SELL expiring at horizon (7 bars) -> TIME_EXIT
    ledger.record_decision(
        _make_signal("HDFCBANK", action=SignalAction.SELL, entry=100.0, stop=106.0, t1=90.0, t2=85.0)
    )

    dfs = {
        "INFY": _bars([(101, 109, 99, 107), (107, 108, 94, 96)]),
        "TCS": _bars([(101, 109, 99, 107), (108, 116, 106, 114)]),
        "WIPRO": _bars([(99, 101, 94, 95), (95, 102, 95, 101)]),
        "HDFCBANK": _bars([(100, 102, 98, 99)] * 6 + [(99, 101, 97, 98)]),
    }

    class _FakeBhavStore:
        def get_batch_dfs(self, symbols: list[str]) -> Dict[str, pd.DataFrame]:
            return {s: dfs[s] for s in symbols if s in dfs}

    class _FakeDataEngine:
        bhavcopy_store = _FakeBhavStore()

    res = ledger.evaluate_outcomes_against_market(data_engine=_FakeDataEngine())
    assert res["newly_resolved"] == 4
    assert res["pending_incomplete"] == 0

    infy = ledger.list_entries(symbol="INFY")[0]["realized_outcome"]
    assert infy["status"] == "TARGET_HIT"
    assert infy["first_event"] == "TARGET_1"
    assert infy["tp1_hit"] is True
    assert infy["tp2_hit"] is False
    assert infy["return_pct"] == 8.0
    assert infy["mfe_pct"] >= 9.0

    tcs = ledger.list_entries(symbol="TCS")[0]["realized_outcome"]
    assert tcs["status"] == "TARGET_2"
    assert tcs["first_event"] == "TARGET_2"
    assert tcs["tp1_hit"] is True
    assert tcs["tp2_hit"] is True
    assert tcs["return_pct"] == 15.0

    wipro = ledger.list_entries(symbol="WIPRO")[0]["realized_outcome"]
    assert wipro["status"] == "STOP_LOSS"
    assert wipro["first_event"] == "STOP_LOSS"
    assert wipro["return_pct"] == -5.0
    assert wipro["mae_pct"] <= -6.0

    hdfc = ledger.list_entries(symbol="HDFCBANK")[0]["realized_outcome"]
    assert hdfc["status"] == "TIME_EXIT"
    assert hdfc["bars_held"] == 7
    assert hdfc["return_pct"] == 2.0  # SELL 100 -> close 98 = +2%


def test_rolling_analytics_brier_and_feedback_downweight(tmp_path: Path, monkeypatch) -> None:
    from app.core.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "OUTCOME_FEEDBACK_MULTIPLIER_ENABLED", True)
    monkeypatch.setattr(settings, "OUTCOME_FEEDBACK_MIN_SAMPLES", 5)
    ledger = SignalDecisionLedgerService(state_path=tmp_path / "ledger.json")
    now_iso = datetime.now(timezone.utc).isoformat()
    old_iso = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat()

    # 6 losing trades in last 30d for STRAT_BAD in SIDEWAYS_CHOP with overconfident ml_prob=0.85
    for i in range(6):
        sig = _make_signal(
            f"BAD{i}",
            strategy_name="STRAT_BAD",
            regime="SIDEWAYS_CHOP",
            ml_prob=0.85,
            model_version="pooled_short_term_v9",
            gen_ts=now_iso,
        )
        ledger.record_decision(sig)
    # 1 winning trade 45 days ago (only in 60d window, not 30d)
    ledger.record_decision(
        _make_signal(
            "OLDWIN",
            strategy_name="STRAT_BAD",
            regime="SIDEWAYS_CHOP",
            ml_prob=0.70,
            model_version="pooled_short_term_v9",
            gen_ts=old_iso,
        )
    )

    dfs = {f"BAD{i}": _bars([(99, 100, 94, 95)]) for i in range(6)}
    dfs["OLDWIN"] = _bars([(101, 109, 99, 108)])
    ledger.evaluate_outcomes_against_market(df_by_symbol=dfs)

    # Backdate OLDWIN evaluated_at so it sits in 60d window but outside 30d window
    state = ledger._load()
    for e in state["entries"]:
        if e["symbol"] == "OLDWIN":
            e["realized_outcome"]["evaluated_at"] = old_iso
    ledger._save(state)

    analytics = ledger.compute_rolling_outcome_analytics(windows=(30, 60), persist=True)
    w30 = analytics["windows"]["30d"]
    w60 = analytics["windows"]["60d"]
    assert w30["total_resolved"] == 6
    assert w60["total_resolved"] == 7

    strat_30 = w30["by_strategy_regime"][0]
    assert strat_30["strategy_name"] == "STRAT_BAD"
    assert strat_30["win_rate_pct"] == 0.0
    assert strat_30["brier_score"] == round((0.85 - 0.0) ** 2, 4)

    model_30 = w30["by_model_version"][0]
    assert model_30["model_version"] == "pooled_short_term_v9"
    assert model_30["brier_score"] == round((0.85 - 0.0) ** 2, 4)

    # Feedback multiplier should down-weight STRAT_BAD in SIDEWAYS_CHOP
    mult, reason = ledger.get_strategy_feedback_multiplier(
        horizon="short_term",
        strategy_name="STRAT_BAD",
        regime="SIDEWAYS_CHOP",
        model_version="pooled_short_term_v9",
    )
    assert mult < 0.75
    assert "downweight" in reason

    # Verify RiskAdjustedRankingEngine applies feedback_multiplier
    ranker = RiskAdjustedRankingEngine()
    base = ranker.score(
        action=SignalAction.BUY,
        regime="SIDEWAYS_CHOP",
        technical={"atr_pct": 1.8},
        price_action={"pa_score": 15.0},
        smc={"smc_score": 15.0},
        mtf={"mtf_score": 40.0},
        ml={"bullish_probability": 0.65, "validation_roc_auc": 0.60, "production_ready": True},
        selected_strategy=None,
        expected_return_pct=4.0,
        risk_reward_ratio=2.2,
        avg_daily_turnover_cr=25.0,
        risk_approved=True,
        feedback_multiplier=1.0,
    )
    down = ranker.score(
        action=SignalAction.BUY,
        regime="SIDEWAYS_CHOP",
        technical={"atr_pct": 1.8},
        price_action={"pa_score": 15.0},
        smc={"smc_score": 15.0},
        mtf={"mtf_score": 40.0},
        ml={"bullish_probability": 0.65, "validation_roc_auc": 0.60, "production_ready": True},
        selected_strategy=None,
        expected_return_pct=4.0,
        risk_reward_ratio=2.2,
        avg_daily_turnover_cr=25.0,
        risk_approved=True,
        feedback_multiplier=mult,
    )
    assert down.ranking_score < base.ranking_score
    assert down.score_breakdown["feedback_multiplier"] == mult

    # Degradation alert check
    alerts: list[Dict[str, Any]] = []

    class _FakeAlertEngine:
        def record_in_app_event(self, ev: Dict[str, Any]) -> None:
            alerts.append(ev)

    deg = ledger.check_degradation_and_alert(analytics=analytics, alert_engine=_FakeAlertEngine())
    assert deg["retrain_recommended"] is True
    assert len(deg["degraded_strategies"]) == 1
    assert len(deg["degraded_models"]) == 1
    assert len(alerts) == 1
    assert alerts[0]["event_type"] == "MODEL_OR_STRATEGY_DEGRADATION"


def test_outcomes_api_and_beat_schedule() -> None:
    sched = build_beat_schedule()
    assert "outcome-evaluation-daily" in sched
    assert sched["outcome-evaluation-daily"]["task"] == "app.workers.tasks.scheduled_outcome_evaluation"

    client = TestClient(app)
    resp = client.get("/api/v1/performance/outcomes?limit=10")
    assert resp.status_code == 200
    body = resp.json()
    assert "summary" in body
    assert "rolling_analytics" in body
    assert "degradation" in body
    assert "recent_outcomes" in body
