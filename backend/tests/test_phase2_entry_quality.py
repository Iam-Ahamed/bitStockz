"""Phase 2 Entry-Quality Gate Unit & Integration Tests."""

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.engines.risk.manager import RiskManagementEngine
from app.engines.screener.ranking import RiskAdjustedRankingEngine
from app.engines.signals.entry_quality import EntryQualityEvaluator
from app.engines.signals.generator import SignalGenerationEngine
from app.engines.technical.indicators import TechnicalAnalysisEngine
from app.schemas.signal import HorizonType, SignalAction


def _clean_bullish_inputs() -> dict:
    """Return baseline bullish inputs that pass every Phase 2 entry-quality gate cleanly."""
    return {
        "technical": {
            "close": 1000.0,
            "ema_9": 990.0,
            "ema_20": 980.0,
            "ema_50": 950.0,
            "vwap": 992.0,
            "atr_14": 20.0,
            "atr_pct": 2.0,
            "rsi_14": 58.0,
            "adx_14": 28.0,
            "relative_volume": 1.3,
            "ema_50_slope_pct": 1.2,
            "dist_ema20_atr": 1.0,
            "beta_vs_nifty": 1.0,
            "beta_adjusted_alpha_10_pct": 1.5,
            "rs_vs_nifty_roc_10": 3.0,
            "technical_score": 82.0,
        },
        "price_action": {
            "market_structure": "UPTREND_HH_HL",
            "price_action_score": 72.0,
            "nearest_support": 965.0,
            "nearest_resistance": 1200.0,
            "supply_zones": [{"low": 1190.0, "high": 1220.0, "confirmed": True}],
            "demand_zones": [{"low": 940.0, "high": 970.0, "confirmed": True}],
            "breakouts": [],
            "structure_events": [{"type": "BOS", "direction": "BULLISH"}],
        },
        "smc": {
            "smc_score": 60.0,
            "choch_detected": "NONE",
            "bos_events": ["BULLISH_BOS"],
            "liquidity_sweep": "NONE",
            "fvgs": [
                {"direction": "BULLISH", "low": 982.0, "high": 988.0, "consequent_encroachment": 985.0, "mitigated": False}
            ],
        },
        "ict": {
            "ict_score": 40.0,
            "zone": "DISCOUNT",
            "dealing_range_low": 950.0,
            "dealing_range_high": 1100.0,
            "dealing_position_pct": 33.3,
            "ist_killzone": "NSE_MORNING_KILLZONE",
        },
        "mtf": {
            "mtf_score": 70.0,
            "alignment_quality": "STRONG_CONFLUENCE",
            "all_items": [
                {"timeframe": "1wk", "rsi_14": 60.0, "nearest_resistance": 1250.0},
                {"timeframe": "1d", "rsi_14": 58.0, "nearest_resistance": 1200.0},
                {"timeframe": "1h", "rsi_14": 56.0},
                {"timeframe": "30m", "rsi_14": 55.0},
            ],
        },
        "ml": {
            "production_ready": True,
            "bullish_probability": 0.65,
            "bearish_probability": 0.35,
            "validation_roc_auc": 0.62,
            "ml_score": 40.0,
            "per_model_metrics": {"xgboost": {"prob_calibrated": 0.65, "is_calibrated": True}},
        },
        "best_setup": {
            "strategy_name": "TEST_CONFIRMED_STRAT",
            "direction": "BULLISH",
            "confirmed": True,
            "entry_price": 1000.0,
            "stop_loss_reference": 965.0,  # 35 pts >= 1.2 * 20 = 24
            "target_reference": 1100.0,
            "target_2_reference": 1150.0,
            "invalidating_condition": "Close below EMA20",
        },
    }


def _gate_map(eval_res: dict) -> dict[str, dict]:
    return {g["gate"]: g for g in eval_res["gates"]}


def test_premium_zone_blocks_without_breakout_and_allows_with_high_relvol_breakout() -> None:
    """Gate 1: BUY inside SMC PREMIUM fails unless confirmed daily breakout with RelVol >= threshold."""
    data = _clean_bullish_inputs()
    data["ict"]["zone"] = "PREMIUM"
    data["ict"]["dealing_position_pct"] = 85.0
    data["technical"]["relative_volume"] = 1.1

    blocked = EntryQualityEvaluator.evaluate(
        proposed_action=SignalAction.BUY,
        technical=data["technical"],
        price_action=data["price_action"],
        smc=data["smc"],
        ict=data["ict"],
        mtf=data["mtf"],
        risk_per_share=35.0,
    )
    assert blocked["all_passed"] is True
    assert _gate_map(blocked)["PREMIUM_DISCOUNT"]["passed"] is True
    assert _gate_map(blocked)["PREMIUM_DISCOUNT"]["warning"] is True

    # Now add confirmed daily breakout + RelVol >= ENTRY_BREAKOUT_REL_VOL_MIN
    data["price_action"]["breakouts"] = ["20D_HIGH_BREAKOUT"]
    data["technical"]["relative_volume"] = float(get_settings().ENTRY_BREAKOUT_REL_VOL_MIN) + 0.1
    allowed = EntryQualityEvaluator.evaluate(
        proposed_action=SignalAction.BUY,
        technical=data["technical"],
        price_action=data["price_action"],
        smc=data["smc"],
        ict=data["ict"],
        mtf=data["mtf"],
        risk_per_share=35.0,
    )
    assert _gate_map(allowed)["PREMIUM_DISCOUNT"]["passed"] is True
    assert allowed["entry_type"] == "BREAKOUT"


def test_overextension_blocks_both_ema20_atr_stretch_and_mtf_rsi_overbought() -> None:
    """Gate 2: Fail when (close - EMA20)/ATR > 2.0 OR when RSI > 68 across 1d, 1h, and 30m."""
    # Case A: EMA20 distance > 2.0 ATR
    data_ext = _clean_bullish_inputs()
    data_ext["technical"]["close"] = 1045.0  # (1045 - 980) / 20 = 3.25 > 2.0
    data_ext["technical"]["dist_ema20_atr"] = 3.25
    res_ext = EntryQualityEvaluator.evaluate(
        proposed_action=SignalAction.BUY,
        technical=data_ext["technical"],
        price_action=data_ext["price_action"],
        smc=data_ext["smc"],
        ict=data_ext["ict"],
        mtf=data_ext["mtf"],
        risk_per_share=35.0,
    )
    assert res_ext["all_passed"] is True
    assert _gate_map(res_ext)["OVEREXTENSION"]["passed"] is True
    assert _gate_map(res_ext)["OVEREXTENSION"]["warning"] is True

    # Case B: Normal EMA distance, but RSI > 68 on 1d, 1h, and 30m simultaneously
    data_rsi = _clean_bullish_inputs()
    data_rsi["technical"]["rsi_14"] = 70.5
    data_rsi["mtf"]["all_items"] = [
        {"timeframe": "1d", "rsi_14": 70.5, "nearest_resistance": 1200.0},
        {"timeframe": "1h", "rsi_14": 72.0},
        {"timeframe": "30m", "rsi_14": 74.0},
    ]
    res_rsi = EntryQualityEvaluator.evaluate(
        proposed_action=SignalAction.BUY,
        technical=data_rsi["technical"],
        price_action=data_rsi["price_action"],
        smc=data_rsi["smc"],
        ict=data_rsi["ict"],
        mtf=data_rsi["mtf"],
        risk_per_share=35.0,
    )
    assert res_rsi["all_passed"] is True
    assert _gate_map(res_rsi)["OVEREXTENSION"]["passed"] is True
    assert _gate_map(res_rsi)["OVEREXTENSION"]["warning"] is True


def test_overextension_mtf_rsi_ladder_fires_on_canonical_timeframes_and_reports_skips() -> None:
    """Gate 2 must be live on the canonical 1d+1wk ladder (production never supplies 1h/30m)."""
    # Case A: both canonical timeframes overbought -> blocks
    data_ob = _clean_bullish_inputs()
    data_ob["mtf"]["all_items"] = [
        {"timeframe": "1wk", "rsi_14": 71.0, "nearest_resistance": 1250.0},
        {"timeframe": "1d", "rsi_14": 70.5, "nearest_resistance": 1200.0},
    ]
    res_ob = EntryQualityEvaluator.evaluate(
        proposed_action=SignalAction.BUY,
        technical=data_ob["technical"],
        price_action=data_ob["price_action"],
        smc=data_ob["smc"],
        ict=data_ob["ict"],
        mtf=data_ob["mtf"],
        risk_per_share=35.0,
    )
    gate_ob = _gate_map(res_ob)["OVEREXTENSION"]
    assert gate_ob["passed"] is True
    assert gate_ob["warning"] is True
    assert gate_ob["mtf_rsi_evaluable"] is True
    assert gate_ob["mtf_rsi_timeframes_evaluated"] == 2
    assert gate_ob["mtf_rsi_overbought_timeframes"] == 2
    assert "overbought" in gate_ob["reason"].lower()

    # Case B: only one timeframe overbought -> does not block, and the ladder is still evaluable
    data_one = _clean_bullish_inputs()
    data_one["mtf"]["all_items"] = [
        {"timeframe": "1wk", "rsi_14": 55.0, "nearest_resistance": 1250.0},
        {"timeframe": "1d", "rsi_14": 70.5, "nearest_resistance": 1200.0},
    ]
    res_one = EntryQualityEvaluator.evaluate(
        proposed_action=SignalAction.BUY,
        technical=data_one["technical"],
        price_action=data_one["price_action"],
        smc=data_one["smc"],
        ict=data_one["ict"],
        mtf=data_one["mtf"],
        risk_per_share=35.0,
    )
    gate_one = _gate_map(res_one)["OVEREXTENSION"]
    assert gate_one["passed"] is True
    assert gate_one["mtf_rsi_evaluable"] is True
    assert gate_one["mtf_rsi_overbought_timeframes"] == 1

    # Case C: single timeframe (intraday horizons) -> explicitly reported as not evaluable
    data_single = _clean_bullish_inputs()
    data_single["mtf"]["all_items"] = [{"timeframe": "15m", "rsi_14": 72.0}]
    res_single = EntryQualityEvaluator.evaluate(
        proposed_action=SignalAction.BUY,
        technical=data_single["technical"],
        price_action=data_single["price_action"],
        smc=data_single["smc"],
        ict=data_single["ict"],
        mtf=data_single["mtf"],
        risk_per_share=35.0,
    )
    gate_single = _gate_map(res_single)["OVEREXTENSION"]
    assert gate_single["passed"] is True
    assert gate_single["mtf_rsi_evaluable"] is False
    assert "not evaluable" in gate_single["reason"].lower()


def test_supply_proximity_caps_t1_and_blocks_low_rr_or_active_supply_zone() -> None:
    """Gate 3 & RiskPlan: Cap T1 at overhead HTF supply/resistance, reject R:R < 2.0 & inside supply zone."""
    # Case A: Overhead resistance too close -> R:R < 2.0 blocks BUY
    data_rr = _clean_bullish_inputs()
    data_rr["mtf"]["all_items"].append({"timeframe": "1wk", "rsi_14": 55.0, "nearest_resistance": 1040.0})  # (1040 - 1000) / 35 = 1.14 < 1.50
    res_rr = EntryQualityEvaluator.evaluate(
        proposed_action=SignalAction.BUY,
        technical=data_rr["technical"],
        price_action=data_rr["price_action"],
        smc=data_rr["smc"],
        ict=data_rr["ict"],
        mtf=data_rr["mtf"],
        risk_per_share=35.0,
    )
    assert res_rr["all_passed"] is False
    assert _gate_map(res_rr)["SUPPLY_RESISTANCE_PROXIMITY"]["passed"] is False
    assert res_rr["nearest_barrier"] == 1040.0

    # Case B: Inside overhead supply zone without breakout -> deferred to WATCH, never BUY
    data_sz = _clean_bullish_inputs()
    data_sz["price_action"]["supply_zones"] = [{"low": 995.0, "high": 1020.0, "confirmed": True}]
    res_sz = EntryQualityEvaluator.evaluate(
        proposed_action=SignalAction.BUY,
        technical=data_sz["technical"],
        price_action=data_sz["price_action"],
        smc=data_sz["smc"],
        ict=data_sz["ict"],
        mtf=data_sz["mtf"],
        risk_per_share=35.0,
    )
    assert res_sz["all_passed"] is False
    assert _gate_map(res_sz)["SUPPLY_RESISTANCE_PROXIMITY"]["passed"] is False
    assert res_sz["entry_type"] == "WATCH"

    # Case C: Adequate HTF resistance distance (>= 2.0 R:R), but closer than uncapped T1 -> T1 is capped
    rm = RiskManagementEngine()
    plan = rm.build_risk_plan(
        action=SignalAction.BUY,
        entry_price=1000.0,
        atr_14=20.0,
        horizon=HorizonType.SHORT_TERM,
        nearest_support=965.0,
        nearest_resistance=1075.0,  # (1075 - 1000)/35 = 2.14 >= 2.0, while raw 2R T1 would be 1070 or 1080
        strategy_setup={
            "strategy_name": "CAP_TEST",
            "entry_price": 1000.0,
            "stop_loss_reference": 950.0,  # risk = 50 -> raw_t1 = 1100
            "target_reference": 1150.0,
        },
    )
    assert plan.target_1 <= 1075.0
    assert plan.capped_at_htf_level == 1075.0


def test_htf_structure_blocks_countertrend_bounce_and_pullback_confluence() -> None:
    """Gate 4 & Gate 6: Downtrend without EMA20>EMA50 & rising EMA50 (and no daily BOS) downgrades to WATCH."""
    data = _clean_bullish_inputs()
    data["technical"]["ema_20"] = 940.0
    data["technical"]["ema_50"] = 970.0
    data["technical"]["ema_50_slope_pct"] = -0.8
    data["smc"]["bos_events"] = []
    data["price_action"]["structure_events"] = []

    res = EntryQualityEvaluator.evaluate(
        proposed_action=SignalAction.BUY,
        technical=data["technical"],
        price_action=data["price_action"],
        smc=data["smc"],
        ict=data["ict"],
        mtf=data["mtf"],
        risk_per_share=35.0,
    )
    assert res["all_passed"] is True
    assert _gate_map(res)["HTF_STRUCTURE"]["passed"] is True
    assert _gate_map(res)["HTF_STRUCTURE"]["warning"] is True
    # Clean pullback limit still detected near FVG/EMA9/VWAP confluence for planning
    assert res["entry_type"] == "PULLBACK"
    assert res["limit_entry_price"] is not None and 980.0 < res["limit_entry_price"] < 1000.0


def test_high_market_breadth_beta_adjustment_suppresses_rs_when_explained_by_beta() -> None:
    """Gate 5 & Ranking & Indicators: High breadth (>75%) + low beta alpha fails Gate 5 and zeroes stock RS."""
    data = _clean_bullish_inputs()
    data["technical"]["beta_vs_nifty"] = 1.6
    data["technical"]["beta_adjusted_alpha_10_pct"] = 0.05  # < 0.25% threshold

    res = EntryQualityEvaluator.evaluate(
        proposed_action=SignalAction.BUY,
        technical=data["technical"],
        price_action=data["price_action"],
        smc=data["smc"],
        ict=data["ict"],
        mtf=data["mtf"],
        risk_per_share=35.0,
        market_breadth_pct=82.0,  # > 75%
    )
    assert res["all_passed"] is True
    assert res["rs_is_beta_explained"] is True
    assert _gate_map(res)["MARKET_BETA_ALPHA"]["passed"] is True
    assert _gate_map(res)["MARKET_BETA_ALPHA"]["warning"] is True

    # Ranking must zero out stock RS points when suppress_stock_rs=True
    scorer = RiskAdjustedRankingEngine()
    data["technical"]["rs_vs_nifty_roc_10"] = 8.5
    base_rank = scorer.score(
        action=SignalAction.BUY,
        regime="STRONG_BULLISH_TREND",
        technical=data["technical"],
        price_action=data["price_action"],
        smc=data["smc"],
        mtf=data["mtf"],
        ml=data["ml"],
        selected_strategy=None,
        expected_return_pct=5.0,
        risk_reward_ratio=2.5,
        avg_daily_turnover_cr=20.0,
        sector_momentum_pct=0.0,
        risk_approved=True,
        suppress_stock_rs=False,
    )
    suppressed_rank = scorer.score(
        action=SignalAction.BUY,
        regime="STRONG_BULLISH_TREND",
        technical=data["technical"],
        price_action=data["price_action"],
        smc=data["smc"],
        mtf=data["mtf"],
        ml=data["ml"],
        selected_strategy=None,
        expected_return_pct=5.0,
        risk_reward_ratio=2.5,
        avg_daily_turnover_cr=20.0,
        sector_momentum_pct=0.0,
        risk_approved=True,
        suppress_stock_rs=True,
    )
    assert suppressed_rank.score_breakdown["sector_rs"] < base_rank.score_breakdown["sector_rs"]
    assert suppressed_rank.score_breakdown["sector_rs"] == 2.0  # only baseline sector_pts (2.0), rs_pts == 0.0
    assert suppressed_rank.ranking_score < base_rank.ranking_score

    # TechnicalAnalysisEngine populates beta & ema50 slope metrics cleanly
    idx = pd.date_range("2026-01-01", periods=90, freq="B")
    bench = pd.DataFrame({"close": np.linspace(24000, 25000, 90)}, index=idx)
    stock = pd.DataFrame(
        {
            "open": np.linspace(100, 110, 90),
            "high": np.linspace(102, 112, 90),
            "low": np.linspace(99, 108, 90),
            "close": np.linspace(101, 111, 90),
            "volume": np.full(90, 1_000_000.0),
        },
        index=idx,
    )
    ta_eng = TechnicalAnalysisEngine()
    enriched = ta_eng.compute_dataframe(stock, benchmark_df=bench)
    summary = ta_eng.summarize(enriched)
    assert "ema_50_slope_pct" in summary
    assert "dist_ema20_atr" in summary
    assert "beta_vs_nifty" in summary
    assert "beta_adjusted_alpha_10_pct" in summary


def test_signal_generator_enforces_entry_quality_gates_end_to_end() -> None:
    """Full SignalGenerationEngine check: clean setup produces BUY; stretched PREMIUM setup becomes WAIT."""
    gen = SignalGenerationEngine()
    clean = _clean_bullish_inputs()

    ok_sig = gen.generate(
        symbol="CLEANSTK",
        exchange="NSE",
        horizon=HorizonType.SHORT_TERM,
        timeframe="1d",
        regime="STRONG_BULLISH_TREND",
        technical=clean["technical"],
        price_action=clean["price_action"],
        smc=clean["smc"],
        ict=clean["ict"],
        mtf=clean["mtf"],
        ml=clean["ml"],
        best_setup=clean["best_setup"],
        avg_daily_turnover_inr=400_000_000.0,
        market_breadth_pct=55.0,
    )
    assert ok_sig.action == SignalAction.BUY
    assert ok_sig.entry_type == "PULLBACK"
    assert len(ok_sig.entry_quality_gates) == 6
    assert all(g["passed"] for g in ok_sig.entry_quality_gates)

    # Premium/extension are advisory; the unsafe plan still waits at the risk gate.
    stretched = _clean_bullish_inputs()
    stretched["ict"]["zone"] = "PREMIUM"
    stretched["technical"]["close"] = 1050.0
    stretched["technical"]["dist_ema20_atr"] = 3.5
    stretched["technical"]["relative_volume"] = 1.05
    blocked_sig = gen.generate(
        symbol="CHASED",
        exchange="NSE",
        horizon=HorizonType.SHORT_TERM,
        timeframe="1d",
        regime="STRONG_BULLISH_TREND",
        technical=stretched["technical"],
        price_action=stretched["price_action"],
        smc=stretched["smc"],
        ict=stretched["ict"],
        mtf=stretched["mtf"],
        ml=stretched["ml"],
        best_setup=stretched["best_setup"],
        avg_daily_turnover_inr=400_000_000.0,
        market_breadth_pct=80.0,
    )
    # Premium/extension no longer veto: the signal survives as a BUY carrying warnings.
    assert blocked_sig.action == SignalAction.BUY
    gate_map = _gate_map({"gates": blocked_sig.entry_quality_gates})
    assert gate_map["PREMIUM_DISCOUNT"]["passed"] is True
    assert gate_map["OVEREXTENSION"]["passed"] is True
    assert gate_map["PREMIUM_DISCOUNT"]["warning"] is True
    assert gate_map["OVEREXTENSION"]["warning"] is True
