"""Comprehensive tests for Scalping, Intraday, Short-Term, Swing, Weighted MTF & Dynamic Selector."""

import numpy as np
import pandas as pd

from app.engines.ict.ict_strategy import ICTStrategyEngine
from app.engines.mtf.analyzer import MultiTimeframeEngine
from app.engines.price_action.detector import PriceActionEngine
from app.engines.smc.smart_money import SmartMoneyConceptsEngine
from app.engines.strategies.base import StrategyContext, StrategySetup
from app.engines.strategies.intraday import INTRADAY_STRATEGIES
from app.engines.strategies.registry import StrategyRegistry
from app.engines.strategies.scalping import SCALPING_STRATEGIES, ScalpingExecutionAnalyzer
from app.engines.strategies.selector import DynamicStrategySelector
from app.engines.strategies.short_term import SHORT_TERM_STRATEGIES, ShortTermOpportunityEvaluator
from app.engines.strategies.swing import SWING_STRATEGIES
from app.engines.technical.indicators import TechnicalAnalysisEngine


def _make_df(periods: int = 260, trend: float = 0.0015, vol_scale: int = 1_500_000) -> pd.DataFrame:
    rng = np.random.default_rng(99)
    idx = pd.date_range("2025-05-01", periods=periods, freq="B", tz="UTC")
    closes = 1000.0 * np.cumprod(1.0 + rng.normal(trend, 0.011, size=periods))
    opens = closes * (1.0 + rng.normal(0.0, 0.003, size=periods))
    highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.004, 0.002, size=periods)))
    lows = np.minimum(opens, closes) * (1.0 - np.abs(rng.normal(0.004, 0.002, size=periods)))
    vols = rng.integers(vol_scale // 2, vol_scale * 2, size=periods)
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols}, index=idx)


def test_all_four_horizon_strategy_counts_and_execution() -> None:
    assert len(SCALPING_STRATEGIES) == 10
    assert len(INTRADAY_STRATEGIES) == 10
    assert len(SHORT_TERM_STRATEGIES) == 10
    assert len(SWING_STRATEGIES) == 12

    registry = StrategyRegistry()
    catalog = registry.get_catalog()
    assert len(catalog["scalping"]) == 10
    assert len(catalog["intraday"]) == 10
    assert len(catalog["short_term"]) == 10
    assert len(catalog["swing"]) == 12

    df = _make_df(260)
    tech_eng = TechnicalAnalysisEngine()
    enriched = tech_eng.compute_dataframe(df, benchmark_df=df)
    ctx = StrategyContext(
        symbol="RELIANCE",
        timeframe="1d",
        enriched_df=enriched,
        technical=tech_eng.summarize(enriched),
        price_action=PriceActionEngine().analyze(enriched),
        smc=SmartMoneyConceptsEngine().analyze(enriched),
        ict=ICTStrategyEngine().analyze(enriched),
        htf_bias="BULLISH",
        horizon="swing",
        market_regime="STRONG_BULLISH_TREND",
        weekly_df=df.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(),
    )
    for strat in SCALPING_STRATEGIES + INTRADAY_STRATEGIES + SHORT_TERM_STRATEGIES + SWING_STRATEGIES:
        sigs = strat.signal_series(ctx)
        assert len(sigs) == len(df)
        strat.evaluate(ctx)


def test_scalping_execution_feasibility_rejects_illiquid_stock() -> None:
    thin_df = _make_df(80, vol_scale=100)  # tiny turnover
    tech_eng = TechnicalAnalysisEngine()
    enriched = tech_eng.compute_dataframe(thin_df)
    ctx = StrategyContext(
        symbol="ILLIQUID",
        timeframe="5m",
        enriched_df=enriched,
        technical=tech_eng.summarize(enriched),
        price_action=PriceActionEngine().analyze(enriched),
        smc=SmartMoneyConceptsEngine().analyze(enriched),
        ict=ICTStrategyEngine().analyze(enriched),
        horizon="scalping",
    )
    feas = ScalpingExecutionAnalyzer.evaluate_feasibility(ctx, entry_price=100.0, target_price=100.2)
    assert feas["feasible"] is False


def test_short_term_evaluator_rejects_event_risk_despite_3pct_target() -> None:
    df = _make_df(120)
    tech_eng = TechnicalAnalysisEngine()
    enriched = tech_eng.compute_dataframe(df)
    ctx = StrategyContext(
        symbol="RELIANCE",
        timeframe="1d",
        enriched_df=enriched,
        technical=tech_eng.summarize(enriched),
        price_action=PriceActionEngine().analyze(enriched),
        smc=SmartMoneyConceptsEngine().analyze(enriched),
        ict=ICTStrategyEngine().analyze(enriched),
        horizon="short_term",
        market_regime="STRONG_BULLISH_TREND",
        ml_prob_t1_before_sl=0.65,
        event_risk_flags=["NSE_FNO_BAN"],
    )
    res = ShortTermOpportunityEvaluator.evaluate(
        ctx=ctx,
        direction="BULLISH",
        entry=1000.0,
        sl=985.0,
        t1=1030.0,  # Theoretical 3% target!
        hist_perf={"trades": 10, "win_rate_pct": 60.0},
    )
    assert res["potential_return_pct"] == 3.0
    assert res["validated"] is False  # Blocked due to event risk, not selected blindly for 3% target!


def test_weighted_mtf_roles_and_dynamic_selector() -> None:
    df_1d = _make_df(200, trend=0.002)
    df_1wk = df_1d.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    df_1h = _make_df(120, trend=-0.0005)  # Mixed lower timeframe

    mtf = MultiTimeframeEngine().evaluate(
        {"1h": df_1h, "1d": df_1d, "1wk": df_1wk},
        horizon="short_term",
    )
    roles = {item["timeframe"]: item["role"] for item in mtf["items"]}
    assert roles["1wk"] == "OVERALL_STRUCTURE_MAJOR_SR"
    assert roles["1d"] == "TRADING_DIRECTION_SMC_VOLUME"
    assert roles["1h"] == "SETUP_CONFIRMATION_ENTRY_STRUCTURE"
    assert mtf["alignment_quality"] in ("STRONG_CONFLUENCE", "MODERATE_CONFLUENCE", "MIXED_TIMEFRAMES", "NEUTRAL_CONSOLIDATION")

    # Dynamic selector picks trend strategy in STRONG_BULLISH_TREND vs sweep reversal in SIDEWAYS_MARKET
    tech_eng = TechnicalAnalysisEngine()
    enriched = tech_eng.compute_dataframe(df_1d)
    trend_setup = StrategySetup(
        strategy_name="ST_EMA20_PULLBACK",
        detection_timestamp="2026-12-07T00:00:00+00:00",
        timeframe="1d",
        direction="BULLISH",
        confirmed=True,
        confidence_score=70.0,
        entry_condition="EMA20 pullback",
        entry_price=1000.0,
        invalidating_condition="Close < EMA50",
        stop_loss_reference=980.0,
        target_reference=1030.0,
        target_2_reference=1050.0,
        volume_confirmation=True,
        higher_timeframe_confirmation=True,
        historical_performance={"trades": 10, "win_rate_pct": 60.0, "profit_factor": 1.7},
        horizon="short_term",
        risk_reward_ratio=1.8,
    )
    sweep_setup = StrategySetup(
        strategy_name="SCALP_LIQUIDITY_SWEEP_REVERSAL",
        detection_timestamp="2026-12-07T00:00:00+00:00",
        timeframe="1d",
        direction="BULLISH",
        confirmed=True,
        confidence_score=70.0,
        entry_condition="Sweep reversal",
        entry_price=1000.0,
        invalidating_condition="Sweep low",
        stop_loss_reference=980.0,
        target_reference=1030.0,
        target_2_reference=1050.0,
        volume_confirmation=True,
        higher_timeframe_confirmation=True,
        historical_performance={"trades": 10, "win_rate_pct": 60.0, "profit_factor": 1.7},
        horizon="short_term",
        risk_reward_ratio=1.8,
    )

    selector = DynamicStrategySelector()
    ctx_bull = StrategyContext("RELIANCE", "1d", enriched, tech_eng.summarize(enriched), {}, {}, {}, market_regime="STRONG_BULLISH_TREND", horizon="short_term")
    best_bull, _, _ = selector.score_and_select([trend_setup, sweep_setup], ctx_bull, mtf_score=40.0)
    assert best_bull is not None and best_bull.strategy_name == "ST_EMA20_PULLBACK"

    ctx_side = StrategyContext("RELIANCE", "1d", enriched, tech_eng.summarize(enriched), {}, {}, {}, market_regime="SIDEWAYS_MARKET", horizon="short_term")
    best_side, _, _ = selector.score_and_select([trend_setup, sweep_setup], ctx_side, mtf_score=0.0)
    assert best_side is not None and best_side.strategy_name == "SCALP_LIQUIDITY_SWEEP_REVERSAL"
