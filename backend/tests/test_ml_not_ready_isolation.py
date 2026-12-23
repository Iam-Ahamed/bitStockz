"""Tests ensuring ML has zero effect unless production_ready is True (testing False, None, missing vs no model)
and that non-ready / historical v11/v7 probabilities are hidden in API responses.
"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.engines.arbitration.chain import ArbitrationChain, ArbitrationContext
from app.engines.screener.ranking import RiskAdjustedRankingEngine
from app.engines.signals.generator import SignalGenerationEngine
from app.main import app
from app.schemas.signal import HorizonType, RiskPlanOut, SignalAction, SignalOut
from app.services.mlops_service import ContinuousLearningService


def _signal_inputs() -> dict:
    return dict(
        symbol="RELIANCE",
        exchange="NSE",
        horizon=HorizonType.SHORT_TERM,
        timeframe="1d",
        regime="STRONG_BULLISH_TREND",
        technical={"technical_score": 82.0, "atr_14": 25.0, "close": 2500.0, "rsi_14": 58.0, "adx_14": 28.0, "ema_20": 2470.0, "ema_50": 2420.0},
        price_action={"price_action_score": 65.0, "market_structure": "UPTREND", "nearest_support": 2450.0, "nearest_resistance": 2650.0},
        smc={"smc_score": 55.0, "bos_events": ["BULLISH_BOS"], "liquidity_sweep": "NONE"},
        ict={"ict_score": 45.0, "zone": "DISCOUNT", "dealing_position_pct": 35.0, "ist_killzone": "MORNING"},
        mtf={"mtf_score": 60.0, "alignment_quality": "STRONG_CONFLUENCE"},
        best_setup={
            "strategy_name": "TEST_STRAT",
            "confirmed": True,
            "direction": "BULLISH",
            "entry_price": 2500.0,
            "stop_loss_reference": 2450.0,
            "target_reference": 2620.0,
            "target_2_reference": 2700.0,
        },
    )


@pytest.mark.parametrize("ready_val", [False, None, "MISSING"])
def test_generator_matches_no_model_when_not_ready(ready_val) -> None:
    gen = SignalGenerationEngine()
    base_inputs = _signal_inputs()
    sig_no_ml = gen.generate(**base_inputs, ml={})

    ml_payload = {
        "ml_score": -95.0,
        "bullish_probability": 0.05,
        "bearish_probability": 0.95,
        "positive_rate": 0.45,
        "shap_drivers": {"atr_pct": -0.5},
        "meta_label": {"status": "validated", "bullish_probability": 0.10, "positive_rate": 0.40},
    }
    if ready_val != "MISSING":
        ml_payload["production_ready"] = ready_val

    sig_not_ready = gen.generate(**base_inputs, ml=ml_payload)
    assert sig_not_ready.action == sig_no_ml.action
    assert sig_not_ready.composite_score == sig_no_ml.composite_score
    assert sig_not_ready.component_scores["ml"] == 0.0
    assert sig_not_ready.ml_probability is None
    assert sig_not_ready.shap_drivers == {}
    assert sig_not_ready.blocking_reasons == sig_no_ml.blocking_reasons


@pytest.mark.parametrize("ready_val", [False, None, "MISSING"])
def test_arbitration_matches_no_model_when_not_ready(ready_val) -> None:
    def _ctx(ml: dict) -> ArbitrationContext:
        plan = RiskPlanOut(
            approved=True,
            entry_price=2500.0,
            stop_loss=2450.0,
            target_1=2600.0,
            risk_reward_ratio=2.0,
            strategy_id="STRAT_A",
        )
        sig = SignalOut(
            symbol="RELIANCE",
            exchange="NSE",
            horizon=HorizonType.SHORT_TERM,
            timeframe="1d",
            action=SignalAction.BUY,
            strategy_id="STRAT_A",
            strategy_name="STRAT_A",
            entry_type="BREAKOUT",
            confidence_score=80.0,
            composite_score=55.0,
            regime="STRONG_BULLISH_TREND",
            risk_plan=plan,
            rationale=["test"],
            component_scores={"technical": 80.0, "ml": 0.0},
            shap_drivers={},
            is_stale=False,
            data_freshness_label="LIVE",
            generated_at=datetime.now(timezone.utc),
        )
        return ArbitrationContext(
            symbol="RELIANCE",
            horizon="short_term",
            regime="STRONG_BULLISH_TREND",
            htf_bias="BULLISH",
            candidate_action=SignalAction.BUY,
            signal=sig,
            setup={"strategy_name": "STRAT_A", "direction": "BULLISH", "confirmed": True, "selection_score": 75.0},
            technical={"close": 2500.0},
            ml=ml,
            is_stale=False,
        )

    res_no_ml = ArbitrationChain().evaluate(_ctx({}))
    ml_payload = {
        "bullish_probability": 0.05,
        "positive_rate": 0.45,
        "meta_label": {"status": "validated", "bullish_probability": 0.05, "positive_rate": 0.45},
    }
    if ready_val != "MISSING":
        ml_payload["production_ready"] = ready_val

    res_not_ready = ArbitrationChain().evaluate(_ctx(ml_payload))
    assert res_not_ready.action == res_no_ml.action
    assert res_not_ready.blocked_at == res_no_ml.blocked_at
    assert res_not_ready.reasons_block == res_no_ml.reasons_block


@pytest.mark.parametrize("ready_val", [False, None, "MISSING"])
def test_ranking_matches_no_model_when_not_ready(ready_val) -> None:
    common = dict(
        action=SignalAction.BUY,
        regime="SIDEWAYS_MARKET",
        technical={"close": 100.0, "rsi_14": 50.0, "relative_volume": 1.2, "atr_pct": 1.5, "rs_vs_nifty_roc_10": 0.0},
        price_action={"price_action_score": 40.0},
        smc={"smc_score": 30.0},
        mtf={"mtf_score": 25.0},
        selected_strategy=None,
        expected_return_pct=2.5,
        risk_reward_ratio=2.0,
        avg_daily_turnover_cr=50.0,
    )
    r_no_ml = RiskAdjustedRankingEngine.score(**common, ml={})
    ml_payload = {
        "bullish_probability": 0.90,
        "prob_target1_before_sl": 0.85,
        "validation_roc_auc": 0.70,
        "prediction_uncertainty": 0.90,
        "expected_return_p10": -5.0,
        "expected_return_p50": 1.0,
        "uncertainty_width": 12.0,
        "meta_label": {"status": "validated", "bullish_probability": 0.85},
    }
    if ready_val != "MISSING":
        ml_payload["production_ready"] = ready_val

    r_not_ready = RiskAdjustedRankingEngine.score(**common, ml=ml_payload)
    assert r_not_ready.ranking_score == r_no_ml.ranking_score
    assert r_not_ready.quality_level == r_no_ml.quality_level
    assert r_not_ready.expected_value_pct is None


def test_mlops_summary_hides_v11_and_v7_probabilities(tmp_path) -> None:
    svc = ContinuousLearningService(state_path=tmp_path / "mlops.json", artifacts_root=tmp_path / "artifacts")
    state = svc._load()
    state["predictions"] = [
        {"symbol": "RELIANCE", "horizon": "short_term", "model_version": "v11", "bullish_prob": 0.3607},
        {"symbol": "TCS", "horizon": "swing", "model_version": "v7", "bullish_prob": 0.412},
        {"symbol": "INFY", "horizon": "short_term", "model_version": "v8", "bullish_prob": 0.61},
    ]
    svc._save(state)
    summary = svc.get_monitoring_summary("RELIANCE", "short_term")
    probs_by_sym = {p["symbol"]: p["bullish_prob"] for p in summary["recent_predictions"]}
    assert probs_by_sym["RELIANCE"] is None
    assert probs_by_sym["TCS"] is None
    assert probs_by_sym["INFY"] == 0.61


def test_signals_history_hides_historical_v11_rows_777_to_781() -> None:
    from app.db.session import get_db

    fake_sig = SimpleNamespace(
        id=777,
        signal_id="SIG-RELIANCE-777",
        horizon="short_term",
        timeframe="1d",
        action="WAIT",
        strategy_name="TEST",
        signal_status="ACTIVE",
        invalidation_condition="",
        expires_at=None,
        confidence_score=40.0,
        composite_score=10.0,
        ml_probability=0.3607,
        regime="WEAK_BULLISH_TREND",
        stop_loss=2450.0,
        entry_price=2500.0,
        entry_zone={"range": [2495.0, 2505.0]},
        target_1=2600.0,
        target_2=2650.0,
        risk_reward_ratio=2.0,
        expected_return_pct=4.0,
        suggested_position_qty=0,
        rationale="test",
        component_scores={"technical": 50.0},
        shap_drivers={},
        generated_at=datetime.now(timezone.utc),
    )
    fake_inst = SimpleNamespace(id=1, symbol="RELIANCE", exchange="NSE")

    class _FakeRes:
        def all(self):
            return [(fake_sig, fake_inst)]

    class _FakeDB:
        async def execute(self, stmt):
            return _FakeRes()

    async def _override_db():
        yield _FakeDB()

    app.dependency_overrides[get_db] = _override_db
    try:
        client = TestClient(app)
        resp = client.get("/api/v1/signals/history?limit=5")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1
        assert data[0]["ml_probability"] is None
    finally:
        app.dependency_overrides.pop(get_db, None)
