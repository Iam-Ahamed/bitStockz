"""Phase 4 Tests: Full DOMS Regression Suite, Signal Decision Ledger & Daily Rolling 30-Trade Auto-Disable."""

import asyncio
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.core.security import create_access_token
from app.engines.mtf.analyzer import MultiTimeframeEngine
from app.engines.risk.manager import RiskManagementEngine
from app.engines.screener.ranking import RiskAdjustedRankingEngine, SignalQualityLevel
from app.engines.signals.explainer import AIExplanationEngine
from app.engines.signals.generator import SignalGenerationEngine
from app.engines.strategies.base import BaseStrategy, StrategyContext, StrategySetup
from app.engines.strategies.registry import StrategyRegistry
from app.engines.technical.indicators import TechnicalAnalysisEngine
from app.main import app
from app.schemas.signal import HorizonType, RiskPlanOut, SignalAction, SignalOut
from app.services.automation_service import AutomationOrchestratorService
from app.services.decision_ledger import SignalDecisionLedgerService


class _SyntheticCustomStrategy(BaseStrategy):
    """Test strategy allowing deterministic simulation of historical stats, tight SL, or disabled state."""

    def __init__(self, name: str, hist_perf: dict, tight_stop: float) -> None:
        self.strategy_name = name
        self.horizon = "short_term"
        self.holding_period = "2-7 trading days"
        self._hist_perf = hist_perf
        self._tight_stop = tight_stop

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        return pd.Series(1, index=ctx.enriched_df.index)

    def evaluate(self, ctx: StrategyContext) -> StrategySetup | None:
        c = float(ctx.technical["close"])
        return StrategySetup(
            strategy_name=self.strategy_name,
            detection_timestamp="2026-12-07T15:30:00+05:30",
            timeframe=ctx.timeframe,
            direction="BULLISH",
            confirmed=True,
            confidence_score=84.0,
            entry_condition="Synthetic DOMS test breakout",
            entry_price=c,
            invalidating_condition="Close below VWAP",
            stop_loss_reference=self._tight_stop,
            target_reference=round(c * 1.04, 2),
            target_2_reference=round(c * 1.07, 2),
            volume_confirmation=True,
            higher_timeframe_confirmation=True,
            historical_performance=dict(self._hist_perf),
            horizon=self.horizon,
        )


def test_doms_full_contradiction_regression_suite() -> None:
    """Reproduce full DOMS screenshot contradiction profile end-to-end and verify zero incoherence."""
    idx = pd.date_range("2026-06-01", periods=60, freq="B", tz="Asia/Kolkata")
    df = pd.DataFrame(
        {
            "open": np.linspace(2100.0, 2340.0, 60),
            "high": np.linspace(2120.0, 2370.0, 60),
            "low": np.linspace(2080.0, 2320.0, 60),
            "close": np.linspace(2110.0, 2349.5, 60),
            "volume": np.full(60, 1_500_000.0),
        },
        index=idx,
    )
    enriched = TechnicalAnalysisEngine().compute_dataframe(df)
    technical = {
        "close": 2349.50,
        "ema_9": 2250.07,
        "ema_20": 2177.27,
        "ema_50": 2120.95,
        "vwap": 2174.07,
        "atr_14": 75.18,
        "atr_pct": 3.20,
        "rsi_14": 69.3,
        "adx_14": 35.6,
        "relative_volume": 1.51,
        "ema_50_slope_pct": 0.9,
        "dist_ema20_atr": (2349.50 - 2177.27) / 75.18,  # 2.29 > 2.0
        "technical_score": 95.0,
        "rs_vs_nifty_roc_10": 8.67,
        "beta_vs_nifty": 0.99,
        "beta_adjusted_alpha_10_pct": 8.72,
    }
    price_action = {
        "market_structure": "UPTREND_HH_HL",
        "price_action_score": 73.0,
        "nearest_support": 2180.0,
        "nearest_resistance": 2366.8,
        "supply_zones": [],
        "demand_zones": [],
        "breakouts": [],
        "structure_events": [{"type": "BOS", "direction": "BULLISH"}],
    }
    smc = {
        "smc_score": 34.3,
        "choch_detected": "BULLISH_CHOCH",
        "bos_events": ["BULLISH_BOS"],
        "liquidity_sweep": "NONE",
        "fvgs": [{"direction": "BULLISH", "low": 2240.4, "high": 2255.0, "consequent_encroachment": 2247.7, "mitigated": False}],
    }
    ict = {
        "ict_score": 25.0,
        "zone": "PREMIUM",
        "dealing_range_low": 2100.0,
        "dealing_range_high": 2370.0,
        "dealing_position_pct": 92.4,
        "ist_killzone": "OUTSIDE_NSE_HOURS",
    }
    mtf_items = [
        {"timeframe": "1wk", "rsi_14": 55.0, "score": 37.0, "bias": "BULLISH", "nearest_resistance": 2366.8},
        {"timeframe": "1d", "rsi_14": 69.3, "score": 87.3, "bias": "BULLISH"},
        {"timeframe": "1h", "rsi_14": 70.0, "score": 70.0, "bias": "BULLISH"},
        {"timeframe": "30m", "rsi_14": 74.0, "score": 77.0, "bias": "BULLISH"},
        {"timeframe": "5m", "rsi_14": 48.0, "score": -17.0, "bias": "BEARISH"},
        {"timeframe": "1m", "rsi_14": 46.0, "score": -30.0, "bias": "BEARISH"},
    ]
    cls_mtf = MultiTimeframeEngine.classify_alignment(mtf_items, horizon="short_term")
    mtf = {
        "mtf_score": cls_mtf["mtf_score"],
        "alignment_quality": cls_mtf["alignment_quality"],
        "all_items": mtf_items,
        "lower_tf_warnings": cls_mtf["lower_tf_warnings"],
    }
    ml = {
        "production_ready": True,
        "bullish_probability": 0.27,
        "bearish_probability": 0.73,
        "validation_roc_auc": 0.61,
        "ml_score": -46.0,
        "model_agreement": 1.0,
        "per_model_metrics": {
            "xgboost": {"prob_calibrated": 0.26, "is_calibrated": True},
            "lightgbm": {"prob_calibrated": 0.28, "is_calibrated": True},
            "logistic_regression": {"prob_calibrated": 0.27, "is_calibrated": True},
        },
    }

    # 1. Strategy gate must reject losing PF < 1.3 and enforce 1.2x ATR stop floor on tight 0.5% stop
    losing_strat = _SyntheticCustomStrategy(
        "EMA_9_20_VWAP_RSI_MOCK",
        hist_perf={"trades": 79, "win_rate_pct": 45.57, "avg_return_pct": -0.48, "expectancy_pct": -0.48, "profit_factor": 0.74},
        tight_stop=2336.52,  # 0.55% stop on 3.2% ATR stock
    )
    reg_eval = StrategyRegistry([losing_strat]).evaluate_all(
        StrategyContext(
            symbol="DOMS",
            timeframe="1d",
            enriched_df=enriched,
            technical=technical,
            price_action=price_action,
            smc=smc,
            ict=ict,
            horizon="short_term",
            market_regime="UNUSUAL_MARKET_CONDITIONS",
        ),
        horizon="short_term",
    )
    assert len(reg_eval["confirmed"]) == 0
    assert len(reg_eval["unconfirmed"]) == 1
    floored_stop = reg_eval["unconfirmed"][0].stop_loss_reference
    assert (2349.50 - floored_stop) >= 1.2 * 75.18 - 0.05

    # 2. Signal generator + Entry Quality + Risk Gate must emit WAIT (never BUY) & unapproved risk plan
    sig = SignalGenerationEngine().generate(
        symbol="DOMS",
        exchange="NSE",
        horizon=HorizonType.SHORT_TERM,
        timeframe="1d",
        regime="UNUSUAL_MARKET_CONDITIONS",
        technical=technical,
        price_action=price_action,
        smc=smc,
        ict=ict,
        mtf=mtf,
        ml=ml,
        best_setup=None,
        avg_daily_turnover_inr=400_000_000.0,
        market_breadth_pct=80.0,
    )
    assert sig.action == SignalAction.WAIT
    assert sig.risk_plan.approved is False
    assert sig.risk_plan.suggested_quantity == 0
    assert any("ML veto" in r for r in sig.blocking_reasons)

    failed_eq = {g["gate"] for g in sig.entry_quality_gates if not g["passed"]}
    # Supply is still a hard block; premium and extension are advisory warnings.
    assert "SUPPLY_RESISTANCE_PROXIMITY" in failed_eq
    warn_eq = {g["gate"] for g in sig.entry_quality_gates if g.get("warning")}
    assert {"OVEREXTENSION", "PREMIUM_DISCOUNT"}.issubset(warn_eq)

    # 3. Ranking must stay consistent (Avoid / high risk) and Explainer must NEVER print "ML validated bullish" or "0/3 bullish"
    rank_res = RiskAdjustedRankingEngine().score(
        action=sig.action,
        regime="UNUSUAL_MARKET_CONDITIONS",
        technical=technical,
        price_action=price_action,
        smc=smc,
        mtf=mtf,
        ml=ml,
        selected_strategy=None,
        expected_return_pct=sig.risk_plan.expected_return_pct,
        risk_reward_ratio=sig.risk_plan.risk_reward_ratio,
        avg_daily_turnover_cr=40.0,
        risk_approved=sig.risk_plan.approved,
    )
    assert rank_res.quality_level == SignalQualityLevel.AVOID_HIGH_RISK.value

    why = AIExplanationEngine.build_why_selected(
        action=sig.action,
        regime=sig.regime,
        technical=technical,
        price_action=price_action,
        smc=smc,
        mtf=mtf,
        ml=ml,
        risk_plan=sig.risk_plan,
        selected_strategy=None,
        blocking_reasons=sig.blocking_reasons,
        entry_type=sig.entry_type,
        beta_adjusted_alpha_pct=sig.beta_adjusted_alpha_pct,
    )
    joined_why = " | ".join(why).lower()
    assert "0/3" not in joined_why
    assert "ml validated bullish" not in joined_why
    assert "wait" in joined_why and "bearish" in joined_why


def test_signal_decision_ledger_persists_gates_risk_timestamps_and_outcomes(tmp_path: Path) -> None:
    """Decision Ledger persists full signal metadata and resolves post-signal OHLCV outcomes without lookahead."""
    ledger_path = tmp_path / "ledger.json"
    ledger = SignalDecisionLedgerService(state_path=ledger_path)

    sig = SignalOut(
        signal_id="SIG-RELIANCE-001",
        symbol="RELIANCE",
        exchange="NSE",
        horizon=HorizonType.SHORT_TERM,
        timeframe="1d",
        action=SignalAction.BUY,
        strategy_id="EMA_PULLBACK_PRO",
        strategy_name="EMA_PULLBACK_PRO",
        entry_type="PULLBACK",
        entry_quality_gates=[
            {"gate": "PREMIUM_DISCOUNT", "passed": True, "reason": "DISCOUNT zone"},
            {"gate": "OVEREXTENSION", "passed": True, "reason": "Normal extension"},
        ],
        blocking_reasons=[],
        confidence_score=78.0,
        composite_score=64.0,
        ml_probability=0.66,
        regime="STRONG_BULLISH_TREND",
        risk_plan=RiskPlanOut(
            approved=True,
            risk_reasons=[],
            risk_warnings=[],
            position_size_multiplier=1.0,
            strategy_id="EMA_PULLBACK_PRO",
            entry_price=1400.0,
            stop_loss=1350.0,
            target_1=1500.0,
            target_2=1550.0,
            risk_reward_ratio=2.0,
            expected_return_pct=7.14,
            suggested_quantity=20,
        ),
        rationale=["Clean bullish PULLBACK"],
        component_scores={"technical": 75.0},
        shap_drivers={"ema_20_50_spread": 0.31},
        last_data_update="2026-12-01T15:30:00+05:30",
        is_delayed_data=True,
        data_freshness_label="DELAYED_EOD",
        generated_at="2026-12-07T10:00:00+05:30",
    )

    ledger.record_decision(sig, data_source="yfinance_delayed")

    # Re-instantiate from disk to confirm durable JSON persistence
    reloaded = SignalDecisionLedgerService(state_path=ledger_path)
    rows = reloaded.list_entries(symbol="RELIANCE")
    assert len(rows) == 1
    row = rows[0]
    assert row["strategy_id"] == "EMA_PULLBACK_PRO"
    assert row["gate_pass_fail_map"]["PREMIUM_DISCOUNT"]["passed"] is True
    assert row["risk_gate_audit"]["approved"] is True
    assert row["data_timestamp"] == "2026-12-01T15:30:00+05:30"
    assert row["data_freshness_label"] == "DELAYED_EOD"
    assert row["realized_outcome"]["status"] == "PENDING"

    # Evaluate outcome strictly against subsequent post-timestamp candles hitting target_1 (1500)
    fut_idx = pd.date_range("2026-12-02", periods=5, freq="B", tz="Asia/Kolkata")
    fut_df = pd.DataFrame(
        {
            "open": [1405.0, 1430.0, 1465.0, 1490.0, 1505.0],
            "high": [1425.0, 1460.0, 1510.0, 1520.0, 1525.0],
            "low": [1395.0, 1420.0, 1455.0, 1480.0, 1495.0],
            "close": [1420.0, 1455.0, 1502.0, 1510.0, 1515.0],
            "volume": np.full(5, 1_000_000.0),
        },
        index=fut_idx,
    )
    eval_res = reloaded.evaluate_outcomes_against_market(df_by_symbol={"RELIANCE": fut_df})
    assert eval_res["newly_resolved"] == 1
    updated = reloaded.list_entries(symbol="RELIANCE")[0]
    assert updated["realized_outcome"]["status"] == "TARGET_HIT"
    assert updated["realized_outcome"]["return_pct"] > 7.0


def test_daily_rolling_30_trade_auto_disable_demotes_strategy(tmp_path: Path) -> None:
    """Daily job computes rolling 30-trade PF, disables losing strategies, dispatches alert & blocks confirmation."""
    ledger = SignalDecisionLedgerService(state_path=tmp_path / "ledger.json")
    auto_svc = AutomationOrchestratorService(state_path=tmp_path / "auto.json")

    def _make_buy_sig(idx: int, strat_name: str) -> SignalOut:
        return SignalOut(
            signal_id=f"SIG-{strat_name}-{idx}",
            symbol="TCS",
            exchange="NSE",
            horizon=HorizonType.SHORT_TERM,
            timeframe="1d",
            action=SignalAction.BUY,
            strategy_id=strat_name,
            strategy_name=strat_name,
            confidence_score=75.0,
            composite_score=60.0,
            ml_probability=0.62,
            regime="WEAK_BULLISH_TREND",
            risk_plan=RiskPlanOut(approved=True, entry_price=100.0, stop_loss=95.0, target_1=110.0, suggested_quantity=10),
            rationale=["Test"],
            component_scores={},
            shap_drivers={},
            last_data_update="2026-12-01T15:30:00+05:30",
            generated_at="2026-12-01T15:30:00+05:30",
        )

    # Inject 30 losing-PF trades for LOSER_STRAT (PF ~ 0.42 < 1.0) and 30 winning trades for WINNER_STRAT (PF ~ 3.0)
    for i in range(30):
        s_lose = _make_buy_sig(i, "LOSER_STRAT")
        ledger.record_decision(s_lose)
        ret_lose = 1.0 if (i % 3 == 0) else -1.2
        ledger.record_realized_outcome(s_lose.signal_id, return_pct=ret_lose)

        s_win = _make_buy_sig(i, "WINNER_STRAT")
        ledger.record_decision(s_win)
        ret_win = 2.0 if (i % 2 == 0) else -0.66
        ledger.record_realized_outcome(s_win.signal_id, return_pct=ret_win)

    with patch("app.services.automation_service.get_shared_decision_ledger", return_value=ledger), patch(
        "app.services.automation_service.get_shared_mlops_service"
    ) as mock_mlops:
        mock_mlops.return_value.verify_mature_outcomes.return_value = {"newly_verified": 0, "pending_incomplete_horizon": 0, "total_verified": 0}
        health_res = asyncio.run(auto_svc.run_daily_strategy_health_check())
        auto_dis = health_res["auto_disable"]
        assert "LOSER_STRAT" in auto_dis["newly_disabled"]
        assert "LOSER_STRAT" in auto_dis["disabled_strategies"]
        assert "WINNER_STRAT" not in auto_dis["disabled_strategies"]

        # Verify StrategyRegistry immediately demotes LOSER_STRAT to Unconfirmed Watch even if its mock HP looks good
        loser_obj = _SyntheticCustomStrategy(
            "LOSER_STRAT",
            hist_perf={"trades": 80, "win_rate_pct": 68.0, "avg_return_pct": 1.35, "expectancy_pct": 1.35, "profit_factor": 2.2},
            tight_stop=95.0,
        )
        winner_obj = _SyntheticCustomStrategy(
            "WINNER_STRAT",
            hist_perf={"trades": 80, "win_rate_pct": 68.0, "avg_return_pct": 1.35, "expectancy_pct": 1.35, "profit_factor": 2.2},
            tight_stop=95.0,
        )
        idx = pd.date_range("2026-06-01", periods=50, freq="B", tz="Asia/Kolkata")
        df = pd.DataFrame(
            {"open": np.full(50, 100.0), "high": np.full(50, 102.0), "low": np.full(50, 98.0), "close": np.full(50, 100.0), "volume": np.full(50, 1_000_000.0)},
            index=idx,
        )
        # Patch imported lookup inside registry.evaluate_all cleanly
        import app.services.decision_ledger as dl_mod

        orig_getter = dl_mod.get_shared_decision_ledger
        dl_mod.get_shared_decision_ledger = lambda: ledger
        try:
            reg_out = StrategyRegistry([loser_obj, winner_obj]).evaluate_all(
                StrategyContext(
                    symbol="TCS",
                    timeframe="1d",
                    enriched_df=df,
                    technical={"close": 100.0, "atr_14": 2.0},
                    price_action={},
                    smc={},
                    ict={},
                    horizon="short_term",
                ),
                horizon="short_term",
            )
        finally:
            dl_mod.get_shared_decision_ledger = orig_getter

        assert [s.strategy_name for s in reg_out["confirmed"]] == ["WINNER_STRAT"]
        assert [s.strategy_name for s in reg_out["unconfirmed"]] == ["LOSER_STRAT"]
        assert any("Auto-disabled" in f for f in reg_out["unconfirmed"][0].historical_performance.get("edge_failures", []))


def test_phase4_ledger_and_strategy_health_api_endpoints() -> None:
    """Verify GET /signals/ledger, GET /monitoring/strategy-health, and POST /monitoring/strategy-health/run."""
    client = TestClient(app)
    r_ledger = client.get("/api/v1/signals/ledger?limit=10")
    assert r_ledger.status_code == 200
    assert "entries" in r_ledger.json() and "disabled_strategies" in r_ledger.json()

    r_health = client.get("/api/v1/monitoring/strategy-health")
    assert r_health.status_code == 200
    assert "disabled_strategies" in r_health.json()

    tok = create_access_token("quant-admin")
    r_run = client.post(
        "/api/v1/monitoring/strategy-health/run",
        headers={"Authorization": f"Bearer {tok}"},
    )
    assert r_run.status_code == 200
    assert r_run.json()["status"] == "COMPLETED"
