"""Phase 1 Regression Tests reproducing every DOMS contradiction & enforcing single-truth invariants."""

import numpy as np
import pandas as pd

from app.engines.mtf.analyzer import MultiTimeframeEngine
from app.engines.risk.manager import RiskManagementEngine
from app.engines.screener.ranking import RiskAdjustedRankingEngine, SignalQualityLevel
from app.engines.signals.explainer import AIExplanationEngine
from app.engines.signals.generator import SignalGenerationEngine
from app.engines.strategies.base import (
    BaseStrategy,
    StrategyContext,
    StrategySetup,
    assess_historical_edge,
    wilson_confidence_interval,
)
from app.engines.strategies.registry import StrategyRegistry
from app.schemas.signal import HorizonType, SignalAction
from app.services.signal_service import classify_decision_tier
from types import SimpleNamespace


def test_positive_thin_sample_is_an_idea_but_negative_confidence_interval_is_rejected() -> None:
    thin_edge = assess_historical_edge(
        {
            "trades": 8,
            "win_rate_pct": 60.0,
            "wilson_lower_pct": 30.0,
            "wilson_upper_pct": 80.0,
            "breakeven_win_rate_pct": 50.0,
            "expectancy_pct": 0.2,
            "profit_factor": 1.5,
        }
    )
    assert thin_edge["idea_eligible"] is True
    assert thin_edge["statistically_valid"] is False
    assert any("Sample 8 < 12" in failure for failure in thin_edge["edge_failures"])
    assert not any("Wilson interval" in failure for failure in thin_edge["edge_failures"])

    negative_edge = assess_historical_edge(
        {
            "trades": 8,
            "win_rate_pct": 45.0,
            "wilson_lower_pct": 20.0,
            "wilson_upper_pct": 49.0,
            "breakeven_win_rate_pct": 50.0,
            "expectancy_pct": 0.2,
            "profit_factor": 1.5,
        }
    )
    # Positive point expectancy with an uncertain interval fails confirmation but remains
    # an IDEA; only a setup that also fails costs/profit factor is discarded outright.
    assert negative_edge["idea_eligible"] is True
    assert negative_edge["statistically_valid"] is False
    assert any("Wilson interval" in failure for failure in negative_edge["edge_failures"])


def test_idea_tier_needs_only_the_setup_stage_to_fail() -> None:
    setup = SimpleNamespace(direction="BULLISH", historical_performance={"idea_eligible": True})
    only_setup = [{"stage": "SETUP", "passed": False, "skipped": False}]

    assert classify_decision_tier(SignalAction.BUY, setup, [], []) == ("BUY", None)
    assert classify_decision_tier(SignalAction.WAIT, setup, [], only_setup) == ("IDEA", "BULLISH")

    # Any other failing gate, or a generator-level block, keeps the row a WAIT.
    also_risk = only_setup + [{"stage": "RISK_GATE", "passed": False, "skipped": False}]
    assert classify_decision_tier(SignalAction.WAIT, setup, [], also_risk) == ("WAIT", None)
    assert classify_decision_tier(SignalAction.WAIT, setup, ["Risk plan rejected"], only_setup) == ("WAIT", None)
    assert classify_decision_tier(SignalAction.WAIT, None, [], only_setup) == ("WAIT", None)

    thin = SimpleNamespace(direction="BULLISH", historical_performance={"idea_eligible": False})
    assert classify_decision_tier(SignalAction.WAIT, thin, [], only_setup) == ("WAIT", None)


def _scan_rationale_for_contradictions(
    action: SignalAction,
    ml_bull_prob: float | None,
    approved: bool,
    rationale: list[str],
) -> list[str]:
    """Scan explanation bullets for logical contradictions against finalized decision fields."""
    violations: list[str] = []
    joined = " | ".join(rationale).lower()
    if ml_bull_prob is not None and ml_bull_prob < 0.50:
        if "validated bullish" in joined or ("0/" in joined and "is validated" in joined):
            violations.append("Bearish ML (<50% bullish) was labeled as validated bullish reason.")
    if action == SignalAction.BUY and not approved:
        violations.append("BUY action emitted despite unapproved risk plan.")
    if action == SignalAction.BUY and ml_bull_prob is not None and ml_bull_prob < 0.55:
        violations.append(f"BUY action emitted despite ML bullish prob {ml_bull_prob:.2f} < 0.55.")
    return violations


def test_ml_bearish_contradiction_forces_wait_veto_and_clean_rationale() -> None:
    """DOMS reproduction: Technical=+95, PA=+73, MTF=+69.7, but ML=27% bullish (73% bearish) -> MUST veto BUY -> WAIT."""
    gen = SignalGenerationEngine()
    tech = {"close": 2349.5, "ema_20": 2177.27, "atr_14": 75.18, "atr_pct": 3.2, "rsi_14": 69.3, "adx_14": 35.6, "relative_volume": 1.51, "technical_score": 95.0, "rs_vs_nifty_roc_10": 8.67}
    pa = {"market_structure": "UPTREND_HH_HL", "price_action_score": 73.0, "nearest_support": 2180.0, "nearest_resistance": 2400.0}
    smc = {"smc_score": 34.3, "choch_detected": "BULLISH_CHOCH", "bos_events": ["BULLISH_BOS"], "liquidity_sweep": "NONE"}
    ict = {"ict_score": 25.0, "zone": "PREMIUM", "dealing_position_pct": 89.0, "ist_killzone": "OUTSIDE_NSE_HOURS"}
    mtf = {"mtf_score": 69.7, "alignment_quality": "STRONG_CONFLUENCE", "lower_tf_warnings": ["Lower entry timeframes (5m, 1m) currently bearish against higher-TF trend."]}
    ml = {
        "production_ready": True,
        "bullish_probability": 0.27,
        "bearish_probability": 0.73,
        "validation_roc_auc": 0.61,
        "ml_score": -46.0,
        "per_model_metrics": {
            "xgboost": {"prob_calibrated": 0.26, "is_calibrated": True},
            "lightgbm": {"prob_calibrated": 0.28, "is_calibrated": True},
            "logistic_regression": {"prob_calibrated": 0.27, "is_calibrated": True},
        },
    }
    confirmed_setup = {
        "strategy_name": "UNIFIED_MOCK_STRAT",
        "direction": "BULLISH",
        "confirmed": True,
        "entry_price": 2349.5,
        "stop_loss_reference": 2259.28,
        "target_reference": 2530.0,
        "target_2_reference": 2620.0,
        "invalidating_condition": "Close below EMA20 ₹2177.27",
    }

    sig = gen.generate(
        symbol="DOMS",
        exchange="NSE",
        horizon=HorizonType.SHORT_TERM,
        timeframe="1d",
        regime="STRONG_BULLISH_TREND",
        technical=tech,
        price_action=pa,
        smc=smc,
        ict=ict,
        mtf=mtf,
        ml=ml,
        best_setup=confirmed_setup,
        avg_daily_turnover_inr=400_000_000.0,
    )

    assert sig.action == SignalAction.WAIT
    assert sig.risk_plan.approved is False
    assert any("ML veto" in r for r in sig.blocking_reasons)
    assert sig.strategy_id == sig.risk_plan.strategy_id == "UNIFIED_MOCK_STRAT"

    why = AIExplanationEngine.build_why_selected(
        action=sig.action,
        regime=sig.regime,
        technical=tech,
        price_action=pa,
        smc=smc,
        mtf=mtf,
        ml=ml,
        risk_plan=sig.risk_plan,
        selected_strategy=None,
        blocking_reasons=sig.blocking_reasons,
    )
    assert _scan_rationale_for_contradictions(sig.action, ml["bullish_probability"], sig.risk_plan.approved, why) == []
    assert any("bearish" in b.lower() for b in why)


def test_losing_and_small_sample_strategies_demoted_to_unconfirmed_watch() -> None:
    """Strategies with PF < 1.3 or < 30 trades MUST fail confirmation and move to Unconfirmed Watch."""
    idx = pd.date_range("2025-01-01", periods=100, freq="B", tz="UTC")
    df = pd.DataFrame(
        {"open": 100.0, "high": 102.0, "low": 98.0, "close": 100.0, "volume": 1_000_000, "atr_14": 3.0},
        index=idx,
    )
    ctx = StrategyContext("DOMS", "1d", df, {"close": 2349.5, "atr_14": 75.18, "atr_pct": 3.2}, {}, {}, {})

    class LosingSmallSampleStrat(BaseStrategy):
        strategy_name = "LOSING_SMALL_STRAT"

        def signal_series(self, ctx: StrategyContext) -> pd.Series:
            return pd.Series(0, index=ctx.enriched_df.index)

        def evaluate(self, ctx: StrategyContext):
            # Tight 0.5% stop + only 14 trades + losing PF 0.64 (mirrors DOMS)
            return StrategySetup(
                strategy_name=self.strategy_name,
                detection_timestamp="2026-12-07T00:00:00Z",
                timeframe="1d",
                direction="BULLISH",
                confirmed=True,
                confidence_score=78.0,
                entry_condition="Test",
                entry_price=2349.5,
                invalidating_condition="Stop breach",
                stop_loss_reference=2336.52,
                target_reference=2372.86,
                target_2_reference=2400.0,
                volume_confirmation=True,
                higher_timeframe_confirmation=True,
                historical_performance={"trades": 8, "win_rate_pct": 35.71, "avg_return_pct": -0.79, "profit_factor": 0.64},
            )

    reg = StrategyRegistry(strategies=[LosingSmallSampleStrat()])
    out = reg.evaluate_all(ctx)
    assert len(out["confirmed"]) == 0
    assert len(out["unconfirmed"]) == 1
    setup = out["unconfirmed"][0]
    assert setup.confirmed is False
    # Stop floor enforced to >= 1.2 * ATR(14) = 2349.5 - 1.2 * 75.18 = 2259.28
    assert setup.stop_loss_reference <= round(2349.5 - 1.2 * 75.18 + 0.02, 2)
    assert setup.historical_performance["sample_adequate"] is False
    assert setup.historical_performance["statistically_valid"] is False


def test_stop_floor_and_unified_risk_gate_in_unusual_regime() -> None:
    """Enforce >= 1.2 * ATR stop floor, UNUSUAL_MARKET_CONDITIONS size halving/strict R:R, and consistent quality."""
    rm = RiskManagementEngine()
    # Structural support way too close (0.5% below entry on 3.2% ATR) -> MUST expand to >= 1.2 * ATR
    gate = rm.evaluate_risk_gate(
        action=SignalAction.BUY,
        entry_price=2349.5,
        atr_14=75.18,
        horizon=HorizonType.SHORT_TERM,
        nearest_support=2345.0,
        nearest_resistance=2700.0,
        regime="UNUSUAL_MARKET_CONDITIONS",
        strategy_setup={
            "strategy_name": "SINGLE_SOURCE_STRAT",
            "entry_price": 2349.5,
            "stop_loss_reference": 2336.52,
            "target_reference": 2620.0,
            "target_2_reference": 2720.0,
            "invalidating_condition": "Close below ₹2259",
        },
    )
    assert gate["position_size_multiplier"] == 0.50
    assert (2349.5 - gate["plan"].stop_loss) >= 1.2 * 75.18 - 0.05
    assert gate["plan"].strategy_id == "SINGLE_SOURCE_STRAT"

    # Never emit AVOID_HIGH_RISK alongside approved=True BUY
    rank = RiskAdjustedRankingEngine.score(
        action=SignalAction.BUY,
        regime="UNUSUAL_MARKET_CONDITIONS",
        technical={"atr_pct": 3.2, "relative_volume": 1.5, "rs_vs_nifty_roc_10": 3.0},
        price_action={"price_action_score": 60.0},
        smc={"smc_score": 40.0},
        mtf={"mtf_score": 70.0},
        ml={"production_ready": True, "validation_roc_auc": 0.62, "bullish_probability": 0.64},
        selected_strategy=None,
        expected_return_pct=5.0,
        risk_reward_ratio=2.2,
        avg_daily_turnover_cr=50.0,
        risk_approved=gate["approved"],
    )
    if gate["approved"]:
        assert rank.quality_level != SignalQualityLevel.AVOID_HIGH_RISK.value


def test_mtf_single_threshold_table_consistency() -> None:
    """Single-TF +87.3 and multi-TF +69.7 both use the same canonical threshold table without contradiction."""
    single_cls = MultiTimeframeEngine.classify_alignment(
        [{"timeframe": "1d", "bias": "BULLISH", "score": 87.3, "weight": 0.45}],
        horizon="short_term",
    )
    multi_cls = MultiTimeframeEngine.classify_alignment(
        [
            {"timeframe": "1wk", "bias": "BULLISH", "score": 37.0, "weight": 0.20},
            {"timeframe": "1d", "bias": "BULLISH", "score": 87.3, "weight": 0.45},
            {"timeframe": "1h", "bias": "BULLISH", "score": 70.0, "weight": 0.25},
            {"timeframe": "15m", "bias": "BULLISH", "score": 56.0, "weight": 0.10},
            {"timeframe": "5m", "bias": "BEARISH", "score": -17.0, "weight": 0.0},
        ],
        horizon="short_term",
    )
    assert single_cls["alignment_quality"] == "STRONG_CONFLUENCE"
    assert multi_cls["alignment_quality"] == "STRONG_CONFLUENCE"
    assert any("5m" in w for w in multi_cls["lower_tf_warnings"])

    lo, hi = wilson_confidence_interval(20, 30)
    assert 48.0 < lo < 66.7 < hi < 85.0
