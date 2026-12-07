"""Comprehensive tests for Stage 6 AI Stock Screener, Ranking, Explanation & Duplicate Control."""

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from app.engines.alerts.notifier import AlertNotificationEngine
from app.engines.data_ingestion.universe import InstrumentMasterRegistry, UniverseInstrument
from app.engines.data_ingestion.validator import ValidationReport
from app.engines.screener.categories import ScreenerCategory, classify_screener_categories
from app.engines.screener.eligibility import StockEligibilityFilter
from app.engines.screener.ranking import RiskAdjustedRankingEngine, SignalQualityLevel
from app.engines.screener.screener import StockScreeningEngine
from app.engines.signals.deduplicator import SignalDuplicateController
from app.engines.signals.explainer import AIExplanationEngine
from app.engines.strategies.base import StrategySetup
from app.schemas.screener import ScreenerItem
from app.schemas.signal import HorizonType, RiskPlanOut, SignalAction, SignalOut


def _sample_df(bars: int = 80, close_base: float = 1500.0, vol: float = 1_500_000.0, wide_spread: bool = False) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=bars, freq="D", tz="UTC")
    closes = np.linspace(close_base * 0.92, close_base, bars)
    spread = close_base * (0.08 if wide_spread else 0.012)
    return pd.DataFrame(
        {
            "open": closes - spread * 0.25,
            "high": closes + spread * 0.6,
            "low": closes - spread * 0.6,
            "close": closes,
            "volume": np.full(bars, vol),
        },
        index=dates,
    )


def _sample_setup(
    name: str = "DailyBOSRetestStrategy",
    direction: str = "BULLISH",
    horizon: str = "short_term",
    feasible: bool = True,
) -> StrategySetup:
    return StrategySetup(
        strategy_name=name,
        detection_timestamp="2026-04-01T10:00:00Z",
        timeframe="1d",
        direction=direction,
        confirmed=True,
        confidence_score=74.0,
        entry_condition="Retest hold above BOS level",
        entry_price=1500.0,
        invalidating_condition="Daily close below ₹1,470.00",
        stop_loss_reference=1470.0,
        target_reference=1545.0,
        target_2_reference=1575.0,
        volume_confirmation=True,
        higher_timeframe_confirmation=True,
        historical_performance={"trades": 14, "win_rate_pct": 64.3, "avg_return_pct": 2.4, "profit_factor": 2.1},
        horizon=horizon,
        expected_holding_period="2-7 trading days",
        expected_return_pct=3.0,
        risk_reward_ratio=2.1,
        stop_loss_distance_pct=2.0,
        target_probability=0.63,
        execution_feasibility={"feasible": feasible},
        selection_score=76.5,
    )


def test_universe_presets_and_eligibility_exclusions() -> None:
    reg = InstrumentMasterRegistry()
    assert len(StockEligibilityFilter.select_universe(reg, "NIFTY50")) >= 5
    assert any(u.symbol == "CDSL" for u in StockEligibilityFilter.select_universe(reg, "MIDCAP"))
    assert any(u.symbol == "KEI" for u in StockEligibilityFilter.select_universe(reg, "SMALLCAP"))
    custom = StockEligibilityFilter.select_universe(reg, "CUSTOM", custom_symbols=["RELIANCE", "TCS"])
    assert [u.symbol for u in custom] == ["RELIANCE", "TCS"]

    good_df = _sample_df(bars=70, close_base=2000.0, vol=2_000_000.0)
    good_report = ValidationReport(passed=True, cleaned_df=good_df)
    ok_inst = UniverseInstrument("RELIANCE", "RELIANCE.NS", "Reliance", "NSE", "Oil & Gas")
    assert StockEligibilityFilter.check_eligibility(ok_inst, good_report).eligible is True

    # Suspended exclusion
    susp_inst = UniverseInstrument("SUSP", "SUSP.NS", "Suspended Co", "NSE", "IT", is_suspended=True)
    res_susp = StockEligibilityFilter.check_eligibility(susp_inst, good_report)
    assert res_susp.eligible is False and "Suspended" in (res_susp.reason or "")

    # Restricted surveillance tier exclusion
    gsm_inst = UniverseInstrument("GSMX", "GSMX.NS", "GSM Co", "NSE", "IT", surveillance_tier="GSM_STAGE_3")
    res_gsm = StockEligibilityFilter.check_eligibility(gsm_inst, good_report)
    assert res_gsm.eligible is False and "surveillance" in (res_gsm.reason or "").lower()

    # Tight circuit exclusion
    circ_inst = UniverseInstrument("CIRC", "CIRC.NS", "Tight Circuit", "NSE", "IT", circuit_limit_pct=2.0)
    res_circ = StockEligibilityFilter.check_eligibility(circ_inst, good_report)
    assert res_circ.eligible is False and "circuit" in (res_circ.reason or "").lower()

    # Inadequate historical bars exclusion
    short_report = ValidationReport(passed=True, cleaned_df=_sample_df(bars=15))
    res_short = StockEligibilityFilter.check_eligibility(ok_inst, short_report, min_bars=30)
    assert res_short.eligible is False and "Inadequate" in (res_short.reason or "")

    # Illiquid equity exclusion (low turnover & low volume)
    illiquid_report = ValidationReport(passed=True, cleaned_df=_sample_df(bars=60, close_base=40.0, vol=5000.0))
    res_ill = StockEligibilityFilter.check_eligibility(ok_inst, illiquid_report, min_turnover_cr=1.0)
    assert res_ill.eligible is False and "Illiquid" in (res_ill.reason or "")

    # Circuit-locked bar exclusion (zero range + large jump)
    locked_df = _sample_df(bars=60, close_base=1000.0, vol=1_000_000.0)
    locked_df.iloc[-1, locked_df.columns.get_loc("close")] = locked_df.iloc[-2]["close"] * 1.05
    locked_df.iloc[-1, locked_df.columns.get_loc("high")] = locked_df.iloc[-1]["close"]
    locked_df.iloc[-1, locked_df.columns.get_loc("low")] = locked_df.iloc[-1]["close"]
    res_lock = StockEligibilityFilter.check_eligibility(ok_inst, ValidationReport(passed=True, cleaned_df=locked_df))
    assert res_lock.eligible is False and "circuit-lock" in (res_lock.reason or "").lower()


def test_all_16_screener_categories_assignable() -> None:
    df = _sample_df(bars=80, close_base=1500.0, vol=2_500_000.0)
    tech: Dict[str, Any] = {
        "close": float(df["close"].iloc[-1]),
        "relative_volume": 2.1,
        "rs_vs_nifty_roc_10": 2.4,
        "atr_pct": 1.6,
    }
    pa: Dict[str, Any] = {
        "breakouts": ["ORB_BULL_BREAKOUT", "20D_HIGH_BREAKOUT"],
        "trend_reversal": True,
    }
    smc: Dict[str, Any] = {
        "smc_score": 32.0,
        "liquidity_sweep": "SELL_SIDE_SWEEP",
        "unfilled_bullish_fvg_count": 2,
        "choch_detected": "BULLISH_CHOCH",
    }
    ict: Dict[str, Any] = {"turtle_soup": "BULLISH_TURTLE_SOUP"}

    cats_short = classify_screener_categories(
        df=df,
        action=SignalAction.BUY,
        horizon="short_term",
        ranking_score=74.0,
        quality_level=SignalQualityLevel.HIGH_QUALITY.value,
        regime="STRONG_BULLISH_TREND",
        technical=tech,
        price_action=pa,
        smc=smc,
        ict=ict,
        selected_strategy=_sample_setup(horizon="short_term"),
        risk_reward_ratio=2.2,
        expected_return_pct=2.8,
    )
    for expected in (
        ScreenerCategory.AI_STRONG_BULLISH.value,
        ScreenerCategory.SHORT_TERM_2_7D.value,
        ScreenerCategory.SMC_BULLISH.value,
        ScreenerCategory.LIQUIDITY_SWEEP_WATCH.value,
        ScreenerCategory.FVG_RETEST_WATCH.value,
        ScreenerCategory.VOLUME_EXPLOSION.value,
        ScreenerCategory.RELATIVE_STRENGTH_LEADERS.value,
        ScreenerCategory.REVERSAL_WATCH.value,
        ScreenerCategory.TWENTY_DAY_BREAKOUT.value,
        ScreenerCategory.FIFTY_TWO_WEEK_HIGH_WATCH.value,
        ScreenerCategory.LOW_RISK_OPPORTUNITY_WATCH.value,
    ):
        assert expected in cats_short

    # Verify remaining categories across other horizon/regime triggers
    cats_scalp = classify_screener_categories(
        df=df,
        action=SignalAction.SELL,
        horizon="scalping",
        ranking_score=68.0,
        quality_level=SignalQualityLevel.MODERATE_QUALITY.value,
        regime="HIGH_VOLATILITY_MARKET",
        technical={**tech, "atr_pct": 4.2},
        price_action=pa,
        smc=smc,
        ict=ict,
        selected_strategy=_sample_setup(horizon="scalping", feasible=True),
        risk_reward_ratio=2.0,
        expected_return_pct=1.1,
    )
    assert ScreenerCategory.AI_STRONG_BEARISH.value in cats_scalp
    assert ScreenerCategory.SCALPING_OPPORTUNITIES.value in cats_scalp
    assert ScreenerCategory.HIGH_VOLATILITY_WARNING.value in cats_scalp

    cats_intraday = classify_screener_categories(
        df=df,
        action=SignalAction.BUY,
        horizon="intraday",
        ranking_score=65.0,
        quality_level=SignalQualityLevel.MODERATE_QUALITY.value,
        regime="STRONG_BULLISH_TREND",
        technical=tech,
        price_action=pa,
        smc=smc,
        ict=ict,
        selected_strategy=_sample_setup(horizon="intraday"),
        risk_reward_ratio=2.0,
        expected_return_pct=1.4,
    )
    assert ScreenerCategory.INTRADAY_BREAKOUTS.value in cats_intraday

    cats_swing = classify_screener_categories(
        df=df,
        action=SignalAction.BUY,
        horizon="swing",
        ranking_score=70.0,
        quality_level=SignalQualityLevel.HIGH_QUALITY.value,
        regime="STRONG_BULLISH_TREND",
        technical=tech,
        price_action=pa,
        smc=smc,
        ict=ict,
        selected_strategy=_sample_setup(horizon="swing"),
        risk_reward_ratio=2.5,
        expected_return_pct=5.5,
    )
    assert ScreenerCategory.SWING_MOMENTUM.value in cats_swing


def test_risk_adjusted_ranking_quality_levels_and_explainer() -> None:
    setup = _sample_setup()
    tech = {"close": 1500.0, "ema_20": 1465.0, "relative_volume": 1.85, "rs_vs_nifty_roc_10": 1.9, "atr_pct": 1.4}
    pa = {"market_structure": "BULLISH_HH_HL", "price_action_score": 55.0}
    smc = {"smc_score": 45.0, "liquidity_sweep": "SELL_SIDE_SWEEP", "bos_events": ["BULLISH_BOS"]}
    mtf = {"alignment_quality": "STRONG_BULLISH", "mtf_score": 68.0}
    ml_strong = {
        "production_ready": True,
        "validation_roc_auc": 0.61,
        "bullish_probability": 0.67,
        "prediction_uncertainty": 0.14,
        "per_model_metrics": {"xgboost": {"prob_calibrated": 0.68}, "lightgbm": {"prob_calibrated": 0.66}},
    }

    strong_rank = RiskAdjustedRankingEngine.score(
        action=SignalAction.BUY,
        regime="STRONG_BULLISH_TREND",
        technical=tech,
        price_action=pa,
        smc=smc,
        mtf=mtf,
        ml=ml_strong,
        selected_strategy=setup,
        expected_return_pct=3.0,
        risk_reward_ratio=2.1,
        avg_daily_turnover_cr=450.0,
        sector_momentum_pct=1.2,
    )
    assert strong_rank.quality_level == SignalQualityLevel.HIGH_QUALITY.value
    assert 68.0 <= strong_rank.ranking_score <= 100.0
    # Ranking score is distinct from ML calibrated probability (0-100 composite vs 0.67 probability)
    assert strong_rank.ranking_score != ml_strong["bullish_probability"]

    # High uncertainty lowers ranking_score; unusual regime triggers Avoid / high risk
    ml_uncertain = {**ml_strong, "prediction_uncertainty": 0.85}
    uncertain_rank = RiskAdjustedRankingEngine.score(
        action=SignalAction.BUY,
        regime="STRONG_BULLISH_TREND",
        technical=tech,
        price_action=pa,
        smc=smc,
        mtf=mtf,
        ml=ml_uncertain,
        selected_strategy=setup,
        expected_return_pct=3.0,
        risk_reward_ratio=2.1,
        avg_daily_turnover_cr=450.0,
        sector_momentum_pct=1.2,
    )
    assert uncertain_rank.ranking_score < strong_rank.ranking_score

    avoid_rank = RiskAdjustedRankingEngine.score(
        action=SignalAction.WAIT,
        regime="UNUSUAL_MARKET_CONDITIONS",
        technical={**tech, "atr_pct": 5.5},
        price_action=pa,
        smc=smc,
        mtf=mtf,
        ml=ml_strong,
        selected_strategy=None,
        expected_return_pct=None,
        risk_reward_ratio=None,
        avg_daily_turnover_cr=50.0,
    )
    assert avoid_rank.quality_level == SignalQualityLevel.AVOID_HIGH_RISK.value

    plan = RiskPlanOut(
        approved=True,
        entry_price=1500.0,
        entry_zone=[1495.0, 1503.0],
        stop_loss=1470.0,
        target_1=1545.0,
        target_2=1575.0,
        target_3=1605.0,
        risk_reward_ratio=2.1,
        expected_return_pct=3.0,
        risk_pct_to_stop=2.0,
        suggested_quantity=10,
        capital_allocated_inr=15000.0,
        max_loss_inr=300.0,
    )
    bullets = AIExplanationEngine.build_why_selected(
        action=SignalAction.BUY,
        regime="STRONG_BULLISH_TREND",
        technical=tech,
        price_action=pa,
        smc=smc,
        mtf=mtf,
        ml=ml_strong,
        risk_plan=plan,
        selected_strategy=setup,
        sector_momentum_pct=1.2,
    )
    joined = " ".join(bullets)
    assert "EMA 20" in joined
    assert "Relative volume (1.85x)" in joined
    assert "SELL_SIDE_SWEEP" in joined
    assert "DailyBOSRetestStrategy" in joined
    assert "OOF AUC=0.61" in joined


def test_signal_duplicate_controller_and_alert_suppression() -> None:
    ctrl = SignalDuplicateController()
    t0 = datetime(2026, 4, 1, 9, 30, tzinfo=timezone.utc)

    st1, dup1 = ctrl.register_or_deduplicate(
        symbol="RELIANCE",
        exchange="NSE",
        strategy_name="DailyBOSRetestStrategy",
        action=SignalAction.BUY,
        horizon=HorizonType.SHORT_TERM,
        entry_price=2500.0,
        stop_loss=2450.0,
        invalidation_condition="Close below 2450",
        now=t0,
    )
    assert dup1 is False
    assert st1.status == "ACTIVE"

    # Re-scanning the same setup 2 hours later returns is_duplicate=True with same signal_id
    t1 = t0 + timedelta(hours=2)
    st2, dup2 = ctrl.register_or_deduplicate(
        symbol="RELIANCE",
        exchange="NSE",
        strategy_name="DailyBOSRetestStrategy",
        action=SignalAction.BUY,
        horizon=HorizonType.SHORT_TERM,
        entry_price=2505.0,
        stop_loss=2450.0,
        invalidation_condition="Close below 2450",
        now=t1,
    )
    assert dup2 is True
    assert st2.signal_id == st1.signal_id
    assert st2.last_updated == t1

    # AlertNotificationEngine must suppress notifications when is_duplicate=True
    sig_dup = SignalOut(
        signal_id=st2.signal_id,
        symbol="RELIANCE",
        exchange="NSE",
        horizon=HorizonType.SHORT_TERM,
        timeframe="1d",
        action=SignalAction.BUY,
        confidence_score=78.0,
        composite_score=75.0,
        regime="STRONG_BULLISH_TREND",
        is_duplicate=True,
        rationale=["Daily BOS Retest confirmed"],
        component_scores={"ml": 75.0},
        shap_drivers={"rsi_14": 0.12},
        generated_at=t1.isoformat(),
        risk_plan=RiskPlanOut(approved=True, entry_price=2505.0, suggested_quantity=5, capital_allocated_inr=12525.0, max_loss_inr=275.0),
    )
    notifier = AlertNotificationEngine(min_confidence=60.0)
    assert notifier.should_notify(sig_dup) is False
    assert notifier.should_notify(sig_dup.model_copy(update={"is_duplicate": False})) is True

    # Stop-loss breach invalidates active signal and spawns a fresh non-duplicate signal
    st3, dup3 = ctrl.register_or_deduplicate(
        symbol="RELIANCE",
        exchange="NSE",
        strategy_name="DailyBOSRetestStrategy",
        action=SignalAction.BUY,
        horizon=HorizonType.SHORT_TERM,
        entry_price=2440.0,
        stop_loss=2410.0,
        invalidation_condition="Close below 2410",
        now=t1 + timedelta(hours=1),
    )
    assert dup3 is False
    assert st3.status == "ACTIVE"

    # Past expiry spawns a fresh signal
    st4, dup4 = ctrl.register_or_deduplicate(
        symbol="RELIANCE",
        exchange="NSE",
        strategy_name="DailyBOSRetestStrategy",
        action=SignalAction.BUY,
        horizon=HorizonType.SHORT_TERM,
        entry_price=2510.0,
        stop_loss=2460.0,
        invalidation_condition="Close below 2460",
        now=st3.expires_at + timedelta(minutes=1),
    )
    assert dup4 is False


def test_screener_engine_multi_criteria_filtering() -> None:
    now_iso = "2026-04-01T10:00:00Z"
    exp_iso = "2026-04-08T10:00:00Z"

    def _item(
        sym: str,
        sector: str,
        cap: str,
        action: SignalAction,
        rank: float,
        rr: float,
        exp_ret: float,
        rel_vol: float,
        cats: List[str],
    ) -> ScreenerItem:
        return ScreenerItem(
            signal_id=f"SIG-{sym}",
            symbol=sym,
            name=sym,
            exchange="NSE",
            sector=sector,
            market_cap_tier=cap,
            last_price=1000.0,
            change_pct=1.2,
            action=action,
            horizon=HorizonType.SHORT_TERM,
            strategy_name="DailyBOSRetestStrategy",
            quality_level=SignalQualityLevel.HIGH_QUALITY.value,
            ranking_score=rank,
            confidence_score=72.0,
            composite_score=rank,
            entry_price=1000.0,
            entry_zone=[995.0, 1002.0],
            stop_loss=980.0,
            target_1=1030.0,
            target_2=1050.0,
            target_3=1070.0,
            expected_return_pct=exp_ret,
            risk_reward_ratio=rr,
            expected_holding_period="2-7 trading days",
            calibrated_ml_probability=0.63,
            prob_target1_before_sl=0.61,
            prediction_uncertainty=0.18,
            model_agreement=0.85,
            prediction_reliability=0.78,
            regime="STRONG_BULLISH_TREND",
            mtf_alignment_summary="STRONG_BULLISH (65)",
            sector_strength_pct=1.1,
            relative_strength_pct=1.4,
            relative_volume=rel_vol,
            rsi_14=59.0,
            avg_daily_turnover_cr=250.0,
            categories=cats,
            why_selected=["Price above EMA 20"],
            primary_driver="Price above EMA 20",
            created_at=now_iso,
            last_data_update=now_iso,
            expires_at=exp_iso,
            invalidation_condition="Close < 980",
            signal_status="ACTIVE",
            is_duplicate=False,
        )

    engine = StockScreeningEngine()
    items = [
        _item("INFY", "IT", "LARGE_CAP", SignalAction.BUY, 82.0, 2.2, 2.8, 1.8, [ScreenerCategory.AI_STRONG_BULLISH.value]),
        _item("CDSL", "Financial Services", "MID_CAP", SignalAction.BUY, 78.0, 1.9, 2.5, 2.1, [ScreenerCategory.VOLUME_EXPLOSION.value]),
        _item("WAITCO", "IT", "LARGE_CAP", SignalAction.WAIT, 90.0, 1.2, 0.8, 0.9, []),
    ]

    ranked_all = engine.filter_and_rank(items)
    # Actionable BUY items must rank ahead of WAIT even if WAIT had higher raw number
    assert [i.symbol for i in ranked_all] == ["INFY", "CDSL", "WAITCO"]

    midcap_vol = engine.filter_and_rank(
        items,
        market_cap_filter="MID_CAP",
        min_rel_volume=2.0,
        category_filter=ScreenerCategory.VOLUME_EXPLOSION.value,
    )
    assert [i.symbol for i in midcap_vol] == ["CDSL"]

    it_high_rr = engine.filter_and_rank(items, sector_filter="IT", min_rr=2.0, min_expected_return=2.5)
    assert [i.symbol for i in it_high_rr] == ["INFY"]
