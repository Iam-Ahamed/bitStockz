"""Tests ensuring ML has zero effect on signals, vetoes, arbitration, or ranking when production_ready=false."""

from __future__ import annotations

from datetime import datetime, timezone

from app.engines.arbitration.chain import ArbitrationChain, ArbitrationContext
from app.engines.screener.ranking import RiskAdjustedRankingEngine
from app.engines.signals.generator import SignalGenerationEngine
from app.schemas.signal import HorizonType, RiskPlanOut, SignalAction, SignalOut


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


def test_generator_ignores_ml_completely_when_production_ready_false() -> None:
    gen = SignalGenerationEngine()
    base_inputs = _signal_inputs()
    sig_no_ml = gen.generate(**base_inputs, ml={"production_ready": False})
    sig_extreme_bear_ml = gen.generate(
        **base_inputs,
        ml={
            "production_ready": False,
            "ml_score": -95.0,
            "bullish_probability": 0.05,
            "bearish_probability": 0.95,
            "positive_rate": 0.45,
            "shap_drivers": {"atr_pct": -0.5},
            "meta_label": {"status": "validated", "bullish_probability": 0.10, "positive_rate": 0.40},
        },
    )
    assert sig_extreme_bear_ml.action == sig_no_ml.action
    assert sig_extreme_bear_ml.composite_score == sig_no_ml.composite_score
    assert sig_extreme_bear_ml.component_scores["ml"] == 0.0
    assert sig_extreme_bear_ml.ml_probability is None
    assert sig_extreme_bear_ml.shap_drivers == {}
    assert sig_extreme_bear_ml.blocking_reasons == sig_no_ml.blocking_reasons


def test_arbitration_bypasses_ml_and_meta_vetoes_when_production_ready_false() -> None:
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
    ctx = ArbitrationContext(
        symbol="RELIANCE",
        horizon="short_term",
        regime="STRONG_BULLISH_TREND",
        htf_bias="BULLISH",
        candidate_action=SignalAction.BUY,
        signal=sig,
        setup={"strategy_name": "STRAT_A", "direction": "BULLISH", "confirmed": True, "selection_score": 75.0},
        technical={"close": 2500.0},
        ml={
            "production_ready": False,
            "bullish_probability": 0.05,
            "positive_rate": 0.45,
            "meta_label": {"status": "validated", "bullish_probability": 0.05, "positive_rate": 0.45},
        },
        is_stale=False,
    )
    res = ArbitrationChain().evaluate(ctx)
    assert res.action == SignalAction.BUY
    assert res.blocked_at is None
    assert res.reasons_block == []


def test_ranking_ignores_ml_completely_when_production_ready_false() -> None:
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
    r_empty = RiskAdjustedRankingEngine.score(**common, ml={"production_ready": False})
    r_noisy = RiskAdjustedRankingEngine.score(
        **common,
        ml={
            "production_ready": False,
            "bullish_probability": 0.90,
            "prob_target1_before_sl": 0.85,
            "validation_roc_auc": 0.70,
            "prediction_uncertainty": 0.90,
            "expected_return_p10": -5.0,
            "expected_return_p50": 1.0,
            "uncertainty_width": 12.0,
            "meta_label": {"status": "validated", "bullish_probability": 0.85},
        },
    )
    assert r_noisy.ranking_score == r_empty.ranking_score
    assert r_noisy.quality_level == r_empty.quality_level
    assert r_noisy.expected_value_pct is None
