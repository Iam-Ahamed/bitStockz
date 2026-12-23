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
    from app.engines.ml.model_manager import POOLED_SYMBOL

    svc = ContinuousLearningService(state_path=tmp_path / "mlops.json", artifacts_root=tmp_path / "artifacts")
    v8_dir = svc.model_manager._model_dir(POOLED_SYMBOL, "short_term") / "v8"
    v8_dir.mkdir(parents=True, exist_ok=True)
    (v8_dir / "metadata.json").write_text('{"production_ready": true}', encoding="utf-8")
    v11_dir = svc.model_manager._model_dir(POOLED_SYMBOL, "short_term") / "v11"
    v11_dir.mkdir(parents=True, exist_ok=True)
    (v11_dir / "metadata.json").write_text('{"production_ready": false}', encoding="utf-8")
    v7_dir = svc.model_manager._model_dir(POOLED_SYMBOL, "swing") / "v7"
    v7_dir.mkdir(parents=True, exist_ok=True)
    (v7_dir / "metadata.json").write_text('{"production_ready": false}', encoding="utf-8")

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


def test_signals_history_hides_non_ready_and_keeps_ready_probabilities(tmp_path, monkeypatch) -> None:
    from app.api.v1 import signals as signals_mod
    from app.db.session import get_db
    from app.engines.ml.model_manager import ModelManager, POOLED_SYMBOL

    mm = ModelManager(artifacts_root=tmp_path / "artifacts")
    # Record v99 as production_ready=True, v11 as production_ready=False
    v99_dir = mm._model_dir(POOLED_SYMBOL, "short_term") / "v99"
    v99_dir.mkdir(parents=True, exist_ok=True)
    (v99_dir / "metadata.json").write_text('{"production_ready": true}', encoding="utf-8")
    v11_dir = mm._model_dir(POOLED_SYMBOL, "short_term") / "v11"
    v11_dir.mkdir(parents=True, exist_ok=True)
    (v11_dir / "metadata.json").write_text('{"production_ready": false}', encoding="utf-8")

    monkeypatch.setattr(signals_mod._signal_service.ml_engine, "model_manager", mm)
    fake_ledger = SimpleNamespace(
        _load=lambda: {
            "entries": [
                {"signal_id": "SIG-REL-1", "model_version": "v11", "model_scope": "pooled"},
                {"signal_id": "SIG-REL-2", "model_version": "v99", "model_scope": "pooled"},
            ]
        }
    )
    monkeypatch.setattr(signals_mod, "get_shared_decision_ledger", lambda: fake_ledger)

    def _mk_sig(sid: str, prob: float):
        return SimpleNamespace(
            id=1,
            signal_id=sid,
            horizon="short_term",
            timeframe="1d",
            action="WAIT",
            strategy_name="TEST",
            signal_status="ACTIVE",
            invalidation_condition="",
            expires_at=None,
            confidence_score=40.0,
            composite_score=10.0,
            ml_probability=prob,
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
            return [(_mk_sig("SIG-REL-1", 0.3607), fake_inst), (_mk_sig("SIG-REL-2", 0.64), fake_inst)]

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
        by_id = {r["signal_id"]: r["ml_probability"] for r in resp.json()}
        assert by_id["SIG-REL-1"] is None
        assert by_id["SIG-REL-2"] == 0.64
    finally:
        app.dependency_overrides.pop(get_db, None)


def test_ledger_and_dashboard_redact_unless_model_recorded_production_ready(tmp_path, monkeypatch) -> None:
    from app.api.v1 import dashboard as dash_mod
    from app.engines.ml.model_manager import ModelManager, POOLED_SYMBOL
    from app.schemas.screener import ScreenerItem
    from app.services import decision_ledger as dl_mod

    mm = ModelManager(artifacts_root=tmp_path / "artifacts")
    v99_dir = mm._model_dir(POOLED_SYMBOL, "short_term") / "v99"
    v99_dir.mkdir(parents=True, exist_ok=True)
    (v99_dir / "metadata.json").write_text('{"production_ready": true}', encoding="utf-8")
    v11_dir = mm._model_dir(POOLED_SYMBOL, "short_term") / "v11"
    v11_dir.mkdir(parents=True, exist_ok=True)
    (v11_dir / "metadata.json").write_text('{"production_ready": false}', encoding="utf-8")

    # Ledger test
    monkeypatch.setattr("app.engines.ml.model_manager.ModelManager", lambda *a, **kw: mm)
    ledger = dl_mod.SignalDecisionLedgerService(state_path=tmp_path / "ledger.json")
    ledger._save(
        {
            "entries": [
                {"signal_id": "S1", "symbol": "RELIANCE", "horizon": "short_term", "model_version": "v11", "model_scope": "pooled", "ml_probability": 0.36},
                {"signal_id": "S2", "symbol": "RELIANCE", "horizon": "short_term", "model_version": "v99", "model_scope": "pooled", "ml_probability": 0.64},
            ],
            "disabled_strategies": {},
            "strategy_rolling_metrics": {},
            "last_health_check_at": None,
            "rolling_outcome_analytics": {},
            "degradation_flags": [],
        }
    )
    entries = {e["signal_id"]: e["ml_probability"] for e in ledger.list_entries(limit=10)}
    assert entries["S1"] is None
    assert entries["S2"] == 0.64

    # Dashboard redaction test
    monkeypatch.setattr(dash_mod._signal_service.ml_engine, "model_manager", mm)
    common_item = dict(
        signal_id="SIG-1",
        symbol="RELIANCE",
        name="Reliance",
        exchange="NSE",
        last_price=2500.0,
        change_pct=0.5,
        action=SignalAction.WAIT,
        horizon=HorizonType.SHORT_TERM,
        strategy_name="TEST",
        quality_level="Moderate-quality setup",
        ranking_score=50.0,
        confidence_score=60.0,
        composite_score=20.0,
        entry_price=2500.0,
        expected_holding_period="2-7 trading days",
        regime="WEAK_BULLISH_TREND",
        mtf_alignment_summary="MODERATE",
        primary_driver="Technical",
        last_data_update="2026-12-23T10:00:00Z",
        created_at="2026-12-23T10:00:00Z",
        expires_at="2026-12-30T10:00:00Z",
        invalidation_condition="Close below 2450",
    )
    item_not_ready = ScreenerItem(
        **common_item,
        calibrated_ml_probability=0.36,
        prob_target1_before_sl=0.30,
        model_version="v11",
        model_scope="pooled",
        ml_production_ready=False,
    )
    item_ready = ScreenerItem(
        **{**common_item, "signal_id": "SIG-2"},
        calibrated_ml_probability=0.64,
        prob_target1_before_sl=0.58,
        model_version="v99",
        model_scope="pooled",
        ml_production_ready=True,
    )
    redacted = dash_mod._redact_non_ready_dashboard_items([item_not_ready, item_ready])
    assert redacted[0].calibrated_ml_probability is None
    assert redacted[0].prob_target1_before_sl is None
    assert redacted[1].calibrated_ml_probability == 0.64
    assert redacted[1].prob_target1_before_sl == 0.58


def test_analyze_stock_sync_records_mlops_prediction_without_resp_ml_pred_error(tmp_path, monkeypatch) -> None:
    import numpy as np
    import pandas as pd
    from app.services import decision_ledger as dl_mod
    from app.services import mlops_service as mlops_mod
    from app.services.signal_service import SignalService

    idx = pd.date_range("2026-01-01", periods=160, freq="B", tz="Asia/Kolkata")
    close = pd.Series(np.linspace(1000.0, 1200.0, len(idx)), index=idx)
    df = pd.DataFrame(
        {
            "open": close - 3.0,
            "high": close + 8.0,
            "low": close - 8.0,
            "close": close,
            "volume": np.full(len(idx), 1_500_000.0),
        },
        index=idx,
    )
    report = SimpleNamespace(
        symbol="RELIANCE",
        timeframe="1d",
        exchange="NSE",
        source_provider="upstox_v3",
        freshness_status="HISTORICAL_EOD",
        is_stale=False,
        data_age_seconds=3600.0,
        passed=True,
        bars_raw=len(df),
        bars_clean=len(df),
        cleaned_df=df,
        warnings=[],
        fetch_meta={"provider_name": "upstox_v3", "freshness_status": "HISTORICAL_EOD"},
    )

    svc = SignalService()
    monkeypatch.setattr(svc.data_engine, "fetch_ohlcv", lambda *a, **kw: report)
    monkeypatch.setattr(
        svc.ml_engine,
        "predict_next",
        lambda *a, **kw: {
            "production_ready": False,
            "model_version": "v11",
            "model_scope": "pooled",
            "bullish_probability": 0.42,
            "bearish_probability": 0.58,
            "positive_rate": 0.45,
            "model_agreement": 0.65,
            "ml_score": -10.0,
            "latest_feature_snapshot": {"rsi_14": 55.0},
        },
    )
    monkeypatch.setattr(
        svc.catalyst_engine,
        "analyze",
        lambda *a, **kw: {
            "catalyst_score": 0.0,
            "sentiment_label": "NEUTRAL",
            "event_risk_flag": False,
            "news_items": [],
        },
    )
    monkeypatch.setattr(dl_mod, "get_shared_decision_ledger", lambda: dl_mod.SignalDecisionLedgerService(state_path=tmp_path / "ledger.json"))
    from app.engines.arbitration import SignalArbiter
    monkeypatch.setattr(svc, "arbiter", SignalArbiter())

    mlops_svc = ContinuousLearningService(state_path=tmp_path / "mlops.json", artifacts_root=tmp_path / "artifacts")
    recorded_calls = []
    monkeypatch.setattr(mlops_svc, "record_opportunity", lambda **kw: recorded_calls.append(kw) or {"status": "ok"})
    monkeypatch.setattr(mlops_mod, "get_shared_mlops_service", lambda: mlops_svc)

    resp, _, _ = svc._analyze_stock_sync("RELIANCE", HorizonType.SHORT_TERM, "1d", "NSE", False, False)
    assert resp.ml_prediction["bullish_probability"] is None
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["symbol"] == "RELIANCE"
    assert recorded_calls[0]["model_version"] == "v11"
    assert recorded_calls[0]["bullish_prob"] is None
    assert recorded_calls[0]["base_rate"] is None
