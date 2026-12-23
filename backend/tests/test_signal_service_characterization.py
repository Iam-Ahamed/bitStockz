from types import SimpleNamespace

from app.engines.signals.generator import SignalGenerationEngine
from app.schemas.signal import HorizonType, SignalAction
from app.services.signal_service import (
    classify_decision_tier,
    freshness_state,
    resolve_scanner_preset,
)


def test_classify_decision_tier_characterization() -> None:
    assert classify_decision_tier(SignalAction.BUY, None, [], None) == ("BUY", None)
    assert classify_decision_tier(SignalAction.SELL, None, [], None) == ("SELL", None)

    setup = SimpleNamespace(direction="BULLISH", historical_performance={"idea_eligible": True})
    assert classify_decision_tier(
        SignalAction.WAIT,
        setup,
        [],
        [{"stage": "SETUP", "passed": False, "skipped": False}],
    ) == ("IDEA", "BULLISH")

    assert classify_decision_tier(
        SignalAction.WAIT,
        setup,
        ["stale_data"],
        [{"stage": "SETUP", "passed": False, "skipped": False}],
    ) == ("WAIT", None)


def test_freshness_state_characterization() -> None:
    assert freshness_state(None, {"provider_name": "kite", "freshness_status": "LIVE"}) == (
        False,
        False,
        "LIVE",
    )
    assert freshness_state(None, {"provider_name": "yfinance", "freshness_status": "DELAYED"}) == (
        False,
        True,
        "DELAYED_EOD",
    )


def test_resolve_scanner_preset_characterization() -> None:
    out = resolve_scanner_preset(
        "PULLBACK_BUYS",
        horizon=HorizonType.SHORT_TERM,
        action_filter=None,
        regime_filter=None,
        min_expected_return=None,
        min_rr=None,
        min_reliability=None,
        min_rel_volume=None,
    )
    assert out["horizon"] == HorizonType.SHORT_TERM
    assert out["action_filter"] == SignalAction.BUY


def test_signal_generator_characterization() -> None:
    gen = SignalGenerationEngine()
    sig = gen.generate(
        symbol="RELIANCE",
        exchange="NSE",
        horizon=HorizonType.SHORT_TERM,
        timeframe="1d",
        regime="STRONG_BULLISH_TREND",
        technical={"technical_score": 80.0, "atr_14": 20.0, "close": 2500.0},
        price_action={"price_action_score": 60.0},
        smc={"smc_score": 50.0},
        ict={"ict_score": 40.0},
        mtf={"mtf_score": 60.0},
        ml={"production_ready": True, "ml_score": 50.0, "bullish_probability": 0.65},
        best_setup={"strategy_name": "TEST_STRAT", "confirmed": True, "direction": "BULLISH", "entry_price": 2500.0, "stop_loss": 2450.0, "target_1": 2580.0},
    )
    # 80*0.25 + 60*0.15 + 50*0.20 + 40*0.15 + 60*0.15 + 50*0.10 + 4.0 = 20 + 9 + 10 + 6 + 9 + 5 + 4 = 63.0
    assert sig.composite_score == 63.0
    assert sig.action in (SignalAction.BUY, SignalAction.WAIT)
