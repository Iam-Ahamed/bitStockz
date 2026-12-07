"""Tests for Indian Execution Costs, Gap-Through-Stop, Purged CV, Monte Carlo, Acceptance, Optuna & Risk Sizing."""

import numpy as np
import pandas as pd

from app.engines.backtesting.acceptance import (
    StrategyAcceptanceEvaluator,
    StrategyAcceptanceThresholds,
)
from app.engines.backtesting.costs import ExecutionCostCalculator, ExecutionCostConfig
from app.engines.backtesting.engine import BacktestingEngine, SimulatedTrade
from app.engines.backtesting.optimizer import OptunaStrategyOptimizer
from app.engines.backtesting.validation import PurgedTimeSeriesCV, StrategyValidationEngine
from app.engines.risk.manager import RiskManagementEngine
from app.engines.technical.indicators import TechnicalAnalysisEngine


def _trend_df(bars: int = 160, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-06-01", periods=bars, freq="B", tz="UTC")
    closes = 1000.0 * np.cumprod(1.0 + rng.normal(0.0014, 0.011, size=bars))
    opens = closes * (1.0 + rng.normal(0.0, 0.003, size=bars))
    highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.004, 0.002, size=bars)))
    lows = np.minimum(opens, closes) * (1.0 - np.abs(rng.normal(0.004, 0.002, size=bars)))
    vols = rng.integers(800_000, 3_000_000, size=bars)
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols}, index=idx)


def test_indian_execution_costs_and_gap_through_stop_fill() -> None:
    calc = ExecutionCostCalculator(ExecutionCostConfig(mode="DELIVERY"))
    buy_leg = calc.calculate_leg("BUY", 1000.0, 50, avg_bar_turnover_inr=50_000_000.0, is_opening=True)
    sell_leg = calc.calculate_leg("SELL", 1030.0, 50, avg_bar_turnover_inr=50_000_000.0, is_opening=False)
    assert buy_leg.stt_inr > 0
    assert buy_leg.stamp_duty_inr > 0
    assert sell_leg.dp_charges_inr > 0
    assert sell_leg.exchange_charges_inr > 0
    assert sell_leg.gst_inr > 0
    assert buy_leg.effective_price > buy_leg.gross_price
    assert sell_leg.effective_price < sell_leg.gross_price

    # Gap-through-stop simulation test
    df = _trend_df(60)
    tech = TechnicalAnalysisEngine()
    enriched = tech.compute_dataframe(df)
    # Trigger BUY at bar 30 so causal entry happens at bar 31 open, then crash bar 32 open -12%
    sigs = pd.Series(0, index=enriched.index)
    sigs.iloc[30] = 1
    entry_open = float(enriched.iloc[31]["open"])
    enriched.iloc[32, enriched.columns.get_loc("open")] = entry_open * 0.85
    enriched.iloc[32, enriched.columns.get_loc("low")] = entry_open * 0.83
    enriched.iloc[32, enriched.columns.get_loc("close")] = entry_open * 0.84

    bt = BacktestingEngine(tech)
    sim = bt.run_signal_series_backtest(enriched, sigs, "GapTest", horizon="short_term")
    assert len(sim["trades"]) >= 1
    t0: SimulatedTrade = sim["trades"][0]
    assert t0.gap_through_stop is True
    assert t0.exit_reason == "GAP_THROUGH_STOP"
    assert t0.pnl < t0.gross_pnl  # execution costs always reduce net profit


def test_purged_cv_validation_monte_carlo_and_acceptance_rules() -> None:
    cv = PurgedTimeSeriesCV(n_splits=4, purge_bars=5, embargo_bars=3)
    splits = list(cv.split(160))
    assert len(splits) >= 3
    for tr, te, purged in splits:
        assert int(np.max(tr)) + 5 <= int(np.min(te))
        assert purged >= 5

    df = _trend_df(180)
    tech = TechnicalAnalysisEngine()
    enriched = tech.compute_dataframe(df)
    sigs = pd.Series(np.where(enriched["ema_9"] > enriched["ema_21"], 1, 0), index=enriched.index)

    val = StrategyValidationEngine(BacktestingEngine(tech)).validate_strategy(
        enriched=enriched,
        signals=sigs,
        strategy_name="EMA_Cross_Check",
        horizon="short_term",
    )
    assert val["bias_audit"]["random_split_used"] is False
    assert val["bias_audit"]["lookahead_bias_prevented"] is True
    assert val["walk_forward_purged_cv"]["total_purged_embargo_bars"] >= 15
    assert val["parameter_sensitivity"]["grid_points"] == 9

    # Acceptance gate explicitly rejects outlier-dependent or negative expectancy strategies
    outlier_trades = [
        SimulatedTrade("BUY", "2026-01-01", "2026-01-05", 100, 140, 10, 400.0, 40.0, "TARGET_HIT"),
        SimulatedTrade("BUY", "2026-01-06", "2026-01-10", 100, 102, 10, 15.0, 1.5, "TIME_STOP"),
        SimulatedTrade("BUY", "2026-01-11", "2026-01-15", 100, 99, 10, -15.0, -1.5, "STOP_LOSS"),
        SimulatedTrade("BUY", "2026-01-16", "2026-01-20", 100, 99, 10, -15.0, -1.5, "STOP_LOSS"),
    ]
    rej = StrategyAcceptanceEvaluator.evaluate(
        strategy_name="OutlierStrategy",
        trades=outlier_trades,
        net_expectancy_pct=0.2,
        oos_return_pct=-1.2,
        max_drawdown_pct=5.0,
        regime_performance=[{"regime": "BULL", "trades": 4, "avg_return_pct": 1.0}],
        profit_factor=2.0,
        sortino_ratio=1.2,
        calmar_ratio=1.0,
        thresholds=StrategyAcceptanceThresholds(min_independent_trades=10, max_top2_trade_profit_share=0.55),
    )
    assert rej.accepted is False
    assert rej.validation_status == "REJECTED_UNVALIDATED"
    assert any("Out-of-sample" in r for r in rej.failed_rules)
    assert any("top 2 trades" in r for r in rej.failed_rules)


def test_optuna_walk_forward_optimizer_deployment_gate() -> None:
    df = _trend_df(160, seed=21)
    tech = TechnicalAnalysisEngine()
    enriched = tech.compute_dataframe(df)
    sigs = pd.Series(np.where(enriched["ema_9"] > enriched["ema_21"], 1, 0), index=enriched.index)

    opt = OptunaStrategyOptimizer(BacktestingEngine(tech))
    res = opt.optimize_walk_forward(
        enriched=enriched,
        signals=sigs,
        strategy_name="Optuna_EMA_Check",
        horizon="short_term",
        n_trials=8,
    )
    assert res["status"] == "completed"
    assert res["trials_run"] == 8
    assert "atr_stop_mult" in res["best_params"]
    assert isinstance(res["auto_deploy_approved"], bool)
    assert "deployment_gate_reason" in res


def test_position_sizing_example_and_institutional_risk_checks() -> None:
    rm = RiskManagementEngine()
    # Example from specification: Capital ₹1,00,000, Risk 0.5%, Entry 1000, Stop 990 -> Risk Budget ₹500, Raw Qty 50
    sizing = rm.calculate_position_size(
        capital_inr=100_000.0,
        risk_pct=0.5,
        entry_price=1000.0,
        stop_loss=990.0,
        avg_daily_turnover_inr=200_000_000.0,
        mode="DELIVERY",
    )
    assert sizing["risk_budget_inr"] == 500.0
    assert sizing["stop_loss_distance"] == 10.0
    assert sizing["raw_quantity"] == 50
    assert 0 < sizing["cost_adjusted_quantity"] <= 50
    assert sizing["final_quantity"] <= sizing["cost_adjusted_quantity"]
    assert sizing["est_execution_cost_inr"] > 0

    # Institutional risk checks verify daily loss limit & correlation blocks
    audit_block = rm.evaluate_institutional_risk_checks(
        capital_inr=100_000.0,
        new_allocation_inr=25_000.0,
        risk_to_stop_inr=500.0,
        rr_ratio=2.0,
        avg_daily_turnover_cr=20.0,
        daily_realized_loss_inr=-4_000.0,
        open_positions_count=8,
        max_open_positions=8,
        max_daily_loss_pct=3.0,
    )
    assert audit_block["approved"] is False
    assert any("Daily loss" in b for b in audit_block["blocks"])
    assert any("Maximum open positions" in b for b in audit_block["blocks"])
