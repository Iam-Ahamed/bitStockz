"""The ML veto must use the label base rate as its hurdle, not a fixed 0.50.

Measured on 2024-2026 data the triple-barrier label base rate is ~28%, so a calibrated
probability almost never exceeds 0.50. With a fixed 0.50 hurdle the chain delivered 464 SELL
signals and 2 BUY signals over the same window: the veto was biased by direction, not by edge.
"""

from __future__ import annotations

from types import SimpleNamespace

from app.engines.arbitration import chain as chain_mod
from app.engines.arbitration.chain import ArbitrationChain, ArbitrationContext
from app.schemas.signal import RiskPlanOut, SignalAction, SignalOut


def _signal(
    action: SignalAction, *, entry: float, stop: float, target: float, rr: float = 2.0
) -> SignalOut:
    plan = RiskPlanOut(
        approved=True,
        entry_price=entry,
        stop_loss=stop,
        target_1=target,
        risk_reward_ratio=rr,
        strategy_id="STRAT_A",
    )
    return SignalOut(
        symbol="DOMS",
        exchange="NSE",
        horizon="short_term",
        timeframe="1d",
        action=action,
        strategy_id="STRAT_A",
        strategy_name="STRAT_A",
        entry_type="BREAKOUT",
        confidence_score=80.0,
        composite_score=10.0,
        regime="STRONG_BULLISH_TREND",
        risk_plan=plan,
        rationale=["test"],
        component_scores={},
        shap_drivers={},
        generated_at="2026-01-05T15:30:00+00:00",
    )


def _ctx(action: SignalAction, ml: dict) -> ArbitrationContext:
    bullish = action == SignalAction.BUY
    sig = _signal(
        action,
        entry=100.0,
        stop=95.0 if bullish else 105.0,
        target=110.0 if bullish else 90.0,
    )
    return ArbitrationContext(
        symbol="DOMS",
        horizon="short_term",
        regime="STRONG_BULLISH_TREND",
        htf_bias="BULLISH" if bullish else "BEARISH",
        candidate_action=action,
        signal=sig,
        setup={"strategy_name": "STRAT_A", "direction": "BULLISH" if bullish else "BEARISH", "confirmed": True},
        technical={"close": 100.0},
        ml={"production_ready": True, **ml} if "production_ready" not in ml and "bullish_probability" in ml else ml,
        is_stale=False,
    )


def test_buy_passes_when_probability_beats_a_low_base_rate() -> None:
    chain = ArbitrationChain()
    # 0.40 is below the old fixed 0.50 hurdle but well above the 28% base rate.
    res = chain.evaluate(_ctx(SignalAction.BUY, {"bullish_probability": 0.40, "positive_rate": 0.28}))
    assert res.blocked_at is None
    assert res.action == SignalAction.BUY


def test_sell_passes_when_probability_beats_the_mirrored_base_rate() -> None:
    chain = ArbitrationChain()
    # Bearish side needs 1 - 0.28 = 0.72, so a bullish probability of 0.20 clears it.
    res = chain.evaluate(_ctx(SignalAction.SELL, {"bullish_probability": 0.20, "positive_rate": 0.28}))
    assert res.blocked_at is None
    assert res.action == SignalAction.SELL


def test_both_directions_face_the_same_hurdle() -> None:
    chain = ArbitrationChain()
    ml = {"bullish_probability": 0.50, "positive_rate": 0.28}
    buy = chain.evaluate(_ctx(SignalAction.BUY, ml))
    sell = chain.evaluate(_ctx(SignalAction.SELL, ml))
    # 0.50 bullish clears 0.28 for a BUY; 0.50 bearish does not clear 0.72 for a SELL.
    assert buy.blocked_at is None
    assert sell.blocked_at == "ML_VETO"


def test_veto_still_blocks_a_probability_below_the_base_rate() -> None:
    chain = ArbitrationChain()
    res = chain.evaluate(_ctx(SignalAction.BUY, {"bullish_probability": 0.20, "positive_rate": 0.28}))
    assert res.blocked_at == "ML_VETO"
    assert any("base rate" in r for r in res.reasons_block)


def test_missing_probability_follows_the_configured_policy(monkeypatch) -> None:
    """No probability is missing evidence: the default policy demands a higher R:R,
    while the strict policy still blocks outright."""
    chain = ArbitrationChain()

    def _ns(policy: str, buffer: float) -> SimpleNamespace:
        return SimpleNamespace(
            MIN_RISK_REWARD_RATIO=1.5,
            UNUSUAL_REGIME_MIN_RR=2.0,
            UNUSUAL_REGIME_SIZE_MULT=0.5,
            META_LABEL_ENABLED=False,
            MIN_META_LABEL_PROB=0.5,
            ML_MISSING_POLICY=policy,
            ML_MISSING_RR_BUFFER=buffer,
            MIN_ML_BULLISH_PROB_FOR_BUY=0.55,
            MIN_ML_BEARISH_PROB_FOR_SELL=0.55,
        )

    monkeypatch.setattr(chain_mod, "get_settings", lambda: _ns("veto", 1.5))
    assert chain.evaluate(_ctx(SignalAction.BUY, {"positive_rate": 0.28})).blocked_at == "ML_VETO"

    monkeypatch.setattr(chain_mod, "get_settings", lambda: _ns("strict_rr", 1.2))
    assert chain.evaluate(_ctx(SignalAction.BUY, {"positive_rate": 0.28})).blocked_at is None
    thin = _ctx(SignalAction.BUY, {"positive_rate": 0.28})
    thin.signal = _signal(SignalAction.BUY, entry=100.0, stop=95.0, target=108.0, rr=1.6)
    assert chain.evaluate(thin).blocked_at == "ML_VETO"


def test_without_a_base_rate_the_legacy_hurdle_is_kept() -> None:
    """Callers that do not supply positive_rate keep the previous behaviour."""
    chain = ArbitrationChain()
    assert chain.evaluate(_ctx(SignalAction.BUY, {"bullish_probability": 0.40})).blocked_at == "ML_VETO"
    assert chain.evaluate(_ctx(SignalAction.BUY, {"bullish_probability": 0.60})).blocked_at is None
