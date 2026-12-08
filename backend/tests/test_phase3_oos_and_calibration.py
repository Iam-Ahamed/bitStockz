"""Phase 3 OOS Accuracy, Embargo, Calibration, Triple-Barrier, Regime & Event Guard Tests."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.core.config import get_settings
from app.engines.backtesting.costs import ExecutionCostCalculator, ExecutionCostConfig
from app.engines.backtesting.engine import BacktestingEngine
from app.engines.backtesting.validation import StrategyValidationEngine
from app.engines.backtesting.walkforward_report import WalkForwardComparisonRunner
from app.engines.data_ingestion.event_guard import EventAndCorporateActionGuard
from app.engines.market_intelligence.regime_models import QuantitativeRegimeDetector
from app.engines.ml.features import FeatureEngineer, REGIME_CODE_MAP
from app.engines.ml.models_tabular import calibrate_oof_probabilities, purged_embargoed_splits
from app.engines.ml.predictor import MLPredictionEngine
from app.engines.technical.indicators import TechnicalAnalysisEngine


def _make_ohlcv(bars: int = 240, seed: int = 77) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-03-01", periods=bars, freq="B", tz="UTC")
    rets = rng.normal(loc=0.0008, scale=0.013, size=bars)
    # Inject a genuine unusual market shock around bar 150
    if bars > 150:
        rets[150] = -0.095
    closes = 1000.0 * np.cumprod(1.0 + rets)
    opens = closes * (1.0 + rng.normal(0.0, 0.0025, size=bars))
    highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.005, 0.003, size=bars)))
    lows = np.minimum(opens, closes) * (1.0 - np.abs(rng.normal(0.005, 0.003, size=bars)))
    vols = rng.integers(900_000, 3_500_000, size=bars)
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols}, index=idx)


def test_strict_zero_lookahead_and_embargo_gte_holding_bars() -> None:
    """Items 1 & 2: Forbid execute_next_open=False and enforce embargo >= max_holding_bars."""
    df = _make_ohlcv(180)
    tech = TechnicalAnalysisEngine()
    enriched = tech.compute_dataframe(df)
    sigs = pd.Series(np.where(enriched["ema_9"] > enriched["ema_21"], 1, 0), index=enriched.index)

    bt = BacktestingEngine(tech)
    with pytest.raises(ValueError, match="Strict zero-lookahead policy"):
        bt.run_signal_series_backtest(enriched, sigs, "Test", execute_next_open=False)

    val = StrategyValidationEngine(bt).validate_strategy(
        enriched=enriched,
        signals=sigs,
        strategy_name="EmbargoCheck",
        max_holding_bars=9,
        purge_bars=2,
        embargo_bars=2,
    )
    assert val["chronological_split"]["purge_bars"] >= 9
    assert val["chronological_split"]["embargo_bars"] >= 9
    assert val["bias_audit"]["embargo_enforced_gte_holding"] is True

    # Tabular purged_embargoed_splits enforces both purge and embargo gaps
    for tr, va in purged_embargoed_splits(200, n_splits=4, purge_gap=5, embargo_gap=7):
        assert int(np.min(va)) - int(np.max(tr)) >= 5 + 7


def test_liquidity_scaled_costs_and_unified_causal_regime_classification() -> None:
    """Items 3 & 5: Liquidity-scaled impact + unified causal regime series emits UNUSUAL_MARKET_CONDITIONS."""
    calc = ExecutionCostCalculator(ExecutionCostConfig(mode="DELIVERY"))
    liquid = calc.calculate_leg("BUY", 1000.0, 100, avg_bar_turnover_inr=500_000_000.0)
    thin = calc.calculate_leg("BUY", 1000.0, 100, avg_bar_turnover_inr=500_000.0)
    assert thin.effective_slippage_bps > liquid.effective_slippage_bps
    assert thin.total_cost_inr > liquid.total_cost_inr

    df = _make_ohlcv(200)
    enriched = TechnicalAnalysisEngine().compute_dataframe(df)
    reg_series = QuantitativeRegimeDetector.classify_causal_regime_series(enriched)
    assert "UNUSUAL_MARKET_CONDITIONS" in set(reg_series.values)

    feat_df = FeatureEngineer().build_features(enriched)
    assert float(REGIME_CODE_MAP["UNUSUAL_MARKET_CONDITIONS"]) in set(feat_df["regime_code"].unique())


def test_aligned_triple_barrier_labels_and_platt_isotonic_calibration_curve() -> None:
    """Items 4 & 6: Triple barrier uses 1.5x/1.2x ATR multipliers; calibration emits method, ECE & reliability curve."""
    settings = get_settings()
    df = _make_ohlcv(220, seed=91)
    enriched = TechnicalAnalysisEngine().compute_dataframe(df)
    X, y_dir, y_t1_sl, _, _ = FeatureEngineer().prepare_supervised_dataset(enriched, horizon="short_term")
    assert settings.ML_TRIPLE_BARRIER_TP_ATR_MULT == 1.5
    assert settings.ML_TRIPLE_BARRIER_SL_ATR_MULT == 1.2
    assert len(X) > 150
    assert y_t1_sl.nunique() >= 2

    rng = np.random.default_rng(7)
    oof = np.clip(rng.beta(2, 2, size=120), 0.05, 0.95)
    y_true = (oof + rng.normal(0, 0.12, size=120) > 0.5).astype(int)
    mask = np.ones(120, dtype=bool)
    cal = calibrate_oof_probabilities(oof, y_true, mask, 0.72)
    assert cal["is_calibrated"] is True
    assert cal["method"] in ("platt", "isotonic")
    assert len(cal["reliability_curve"]) >= 1
    assert cal["ece"] >= 0.0

    pred = MLPredictionEngine().predict_next(enriched, horizon="short_term")
    assert pred["calibration_method"] in ("platt", "isotonic", "uncalibrated")
    assert isinstance(pred["reliability_curve"], list)
    assert isinstance(pred["regime_oof_metrics"], dict)
    assert "shap_stability" in pred


def test_earnings_exclusion_and_corporate_action_split_bonus_guard() -> None:
    """Item 7: Block directional signal inside +-3 trading days of earnings or unadjusted split jump."""
    df = _make_ohlcv(60)
    guard = EventAndCorporateActionGuard()
    ref_dt = df.index[-1].date()

    # Exact ref_dt earnings -> blocked
    ev_res = guard.evaluate(
        symbol="TESTCO",
        df=df,
        earnings_dates=[ref_dt.isoformat()],
        reference_date=ref_dt,
    )
    assert ev_res["blocked"] is True
    assert any("EARNINGS_WINDOW_" in f for f in ev_res["event_risk_flags"])

    # Far earnings date (30 days away) -> clear
    clear_res = guard.evaluate(
        symbol="TESTCO",
        df=df,
        earnings_dates=["2020-01-15"],
        reference_date=ref_dt,
    )
    assert clear_res["blocked"] is False

    # Inject unadjusted 1:2 split (-50% single-bar close drop) on final bar -> blocked
    df_split = df.copy()
    df_split.iloc[-1, df_split.columns.get_loc("close")] = df_split.iloc[-2]["close"] * 0.5
    split_res = guard.evaluate(symbol="SPLITCO", df=df_split, reference_date=ref_dt)
    assert split_res["blocked"] is True
    assert any("UNADJUSTED_SPLIT_BONUS_SUSPECT" in f for f in split_res["event_risk_flags"])


def test_walkforward_comparison_runner_produces_honest_before_after_metrics() -> None:
    """Item 9: Before vs After OOS comparison returns baseline, institutional, deltas & regime breakdown."""
    df1 = _make_ohlcv(240, seed=101)
    df2 = _make_ohlcv(240, seed=202)
    bench = _make_ohlcv(240, seed=303)

    runner = WalkForwardComparisonRunner()
    report = runner.run_on_datasets([("STK1", df1, bench), ("STK2", df2, bench)], horizon="short_term")

    assert report["stocks_evaluated"] == 2
    assert report["embargo_bars_enforced"] >= 7
    assert {"trades", "precision_win_rate_pct", "expectancy_pct", "profit_factor", "max_drawdown_pct", "sharpe_ratio"}.issubset(
        report["baseline_before"].keys()
    )
    assert {"trades", "precision_win_rate_pct", "expectancy_pct", "profit_factor", "max_drawdown_pct", "sharpe_ratio", "total_execution_costs_inr"}.issubset(
        report["institutional_after"].keys()
    )
    assert "signal_reduction_pct" in report["deltas"]
    assert isinstance(report["after_regime_breakdown"], list)
    assert report["honest_assessment"]
