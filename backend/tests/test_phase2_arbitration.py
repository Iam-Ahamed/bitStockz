"""Phase 2 Tests: strict arbitration chain, one signal per (symbol, horizon), hysteresis, lifecycle."""

import random
from datetime import datetime, timedelta, timezone

import pytest

from app.engines.arbitration import (
    STAGE_ORDER,
    ArbitrationChain,
    ArbitrationContext,
    CommittedSignal,
    HysteresisPolicy,
    LifecycleTracker,
    SignalArbiter,
    SignalLifecycleState,
)
from app.engines.arbitration.lifecycle import validate_transition
from app.schemas.signal import (
    SIGNAL_DISCLAIMER,
    HorizonType,
    RiskPlanOut,
    SignalAction,
    SignalOut,
)

NOW = datetime(2026, 12, 8, 10, 0, tzinfo=timezone.utc)


def _plan(
    *,
    entry: float = 2349.50,
    stop: float = 2289.41,
    target: float = 2439.63,
    approved: bool = True,
    strategy: str = "STRAT_A",
    rr: float = 2.0,
    rejection: str | None = None,
) -> RiskPlanOut:
    return RiskPlanOut(
        approved=approved,
        rejection_reason=rejection,
        entry_price=entry,
        stop_loss=stop,
        target_1=target,
        target_2=round(target * 1.05, 2),
        risk_reward_ratio=rr,
        strategy_id=strategy,
    )


def _signal(
    *,
    action: SignalAction = SignalAction.BUY,
    strategy: str = "STRAT_A",
    plan: RiskPlanOut | None = None,
    entry_type: str = "BREAKOUT",
    stale: bool = False,
) -> SignalOut:
    return SignalOut(
        symbol="DOMS",
        exchange="NSE",
        horizon=HorizonType.SHORT_TERM,
        timeframe="1d",
        action=action,
        strategy_id=strategy,
        strategy_name=strategy,
        entry_type=entry_type,
        confidence_score=78.0,
        composite_score=61.0,
        regime="STRONG_BULLISH_TREND",
        risk_plan=plan or _plan(strategy=strategy),
        rationale=["Synthetic arbitration fixture."],
        component_scores={"technical": 50.0, "ml": 10.0},
        shap_drivers={},
        is_stale=stale,
        data_freshness_label="STALE_BLOCKED" if stale else "LIVE",
        generated_at=NOW,
    )


def _setup(direction: str = "BULLISH", name: str = "STRAT_A", confirmed: bool = True) -> dict:
    return {
        "strategy_name": name,
        "direction": direction,
        "confirmed": confirmed,
        "selection_score": 74.5,
    }


def _ctx(signal, setup=None, **overrides) -> ArbitrationContext:
    kwargs = dict(
        symbol="DOMS",
        horizon="short_term",
        regime="STRONG_BULLISH_TREND",
        htf_bias="BULLISH",
        candidate_action=signal.action,
        signal=signal,
        setup=_setup() if setup is None else setup,
        technical={"close": 2349.50},
        ml={"production_ready": True, "bullish_probability": 0.62},
        is_stale=signal.is_stale,
    )
    kwargs.update(overrides)
    return ArbitrationContext(**kwargs)


# --------------------------------------------------------------------------- chain


def test_chain_passes_every_stage_in_fixed_order_for_a_clean_setup() -> None:
    res = ArbitrationChain().evaluate(_ctx(_signal()))
    assert res.action == SignalAction.BUY
    assert res.blocked_at is None
    assert [t["stage"] for t in res.stage_trace] == list(STAGE_ORDER)
    assert all(t["passed"] and not t["skipped"] for t in res.stage_trace)
    assert res.level_source == "STRAT_A"
    assert any("LEVEL_SOURCE" in r for r in res.reasons_pass)
    assert res.reasons_block == []


def test_chain_is_strict_top_down_and_stops_at_the_first_block() -> None:
    stale = _signal(stale=True)
    res = ArbitrationChain().evaluate(_ctx(stale))
    assert res.action == SignalAction.WAIT
    assert res.blocked_at == "DATA_QUALITY"
    tail = res.stage_trace[1:]
    assert tail and all(t["skipped"] for t in tail), "stages below the block must not be evaluated"
    assert len(res.reasons_pass) == 0
    assert "STALE_BLOCKED" in res.reasons_block[0]


def test_unusual_regime_cuts_size_and_raises_rr_instead_of_blocking() -> None:
    """UNUSUAL_MARKET_CONDITIONS is a caution regime: size cut + higher R:R, not a veto."""
    res = ArbitrationChain().evaluate(_ctx(_signal(), regime="UNUSUAL_MARKET_CONDITIONS"))
    assert (res.action, res.blocked_at) == (SignalAction.BUY, None)
    regime_stage = next(t for t in res.stage_trace if t["stage"] == "REGIME")
    assert regime_stage["passed"] is True
    assert "R:R floor" in regime_stage["detail"]

    # A plan below the raised unusual-regime floor is blocked by the risk gate, not the regime.
    res = ArbitrationChain().evaluate(
        _ctx(_signal(plan=_plan(rr=1.6)), regime="UNUSUAL_MARKET_CONDITIONS")
    )
    assert (res.action, res.blocked_at) == (SignalAction.WAIT, "RISK_GATE")


def test_htf_bias_blocks_directional_risk_before_setup_is_considered() -> None:
    res = ArbitrationChain().evaluate(_ctx(_signal(), htf_bias="BEARISH"))
    assert (res.action, res.blocked_at) == (SignalAction.WAIT, "HTF_BIAS")
    assert any("HTF_BIAS" in r for r in res.reasons_block)

    neutral = ArbitrationChain().evaluate(_ctx(_signal(), htf_bias="NEUTRAL"))
    assert (neutral.action, neutral.blocked_at) == (SignalAction.BUY, None)


def test_unconfirmed_or_opposing_setup_blocks() -> None:
    res = ArbitrationChain().evaluate(_ctx(_signal(), setup=_setup(confirmed=False)))
    assert (res.action, res.blocked_at) == (SignalAction.WAIT, "SETUP")

    res = ArbitrationChain().evaluate(_ctx(_signal(), setup=_setup(direction="BEARISH")))
    assert (res.action, res.blocked_at) == (SignalAction.WAIT, "SETUP")


def test_watch_entry_type_is_warning_when_hard_gates_and_rr_pass() -> None:
    signal = _signal(entry_type="WATCH")
    signal.entry_quality_gates = [{"gate": "ENTRY_TYPE_CLASSIFIER", "passed": True}]
    res = ArbitrationChain().evaluate(_ctx(signal))
    assert (res.action, res.blocked_at) == (SignalAction.BUY, None)
    trigger = next(t for t in res.stage_trace if t["stage"] == "TRIGGER")
    assert trigger["passed"] is True
    assert "accepted as a warning" in trigger["detail"]

    signal.entry_quality_gates = [{"gate": "SUPPLY_RESISTANCE_PROXIMITY", "passed": False}]
    res = ArbitrationChain().evaluate(_ctx(signal))
    assert (res.action, res.blocked_at) == (SignalAction.WAIT, "TRIGGER")


def test_ml_veto_blocks_the_doms_style_bullish_candidate() -> None:
    """DOMS: Technical/PA/MTF strongly bullish but ML only 27% bullish -> never BUY."""
    res = ArbitrationChain().evaluate(_ctx(_signal(), ml={"production_ready": True, "bullish_probability": 0.27}))
    assert (res.action, res.blocked_at) == (SignalAction.WAIT, "ML_VETO")
    assert any("ML veto" in r for r in res.reasons_block)


def test_ml_probability_absent_must_clear_the_conservative_rr_hurdle() -> None:
    """Absent ML is not a bearish verdict, but it may only pass a plan that clears
    the stricter 1.8 R:R bar (1.5 floor x 1.2 buffer)."""
    passed = ArbitrationChain().evaluate(_ctx(_signal(), ml={}))
    assert (passed.action, passed.blocked_at) == (SignalAction.BUY, None)

    thin = ArbitrationChain().evaluate(_ctx(_signal(plan=_plan(rr=1.6)), ml={}))
    assert (thin.action, thin.blocked_at) == (SignalAction.WAIT, "ML_VETO")


def test_level_ownership_conflict_blocks_the_signal() -> None:
    res = ArbitrationChain().evaluate(
        _ctx(_signal(strategy="STRAT_B"), setup=_setup(name="STRAT_A"))
    )
    assert (res.action, res.blocked_at) == (SignalAction.WAIT, "LEVEL_SOURCE")
    assert "ownership conflict" in res.reasons_block[-1]


def test_doms_regression_tight_stop_and_unapproved_risk_gate_stays_wait() -> None:
    """DOMS reproduction: 0.55% stop on 3.2% ATR stock, PF<1 -> unapproved plan -> WAIT."""
    plan = _plan(stop=2336.52, approved=False, rejection="Stop 0.55% of entry is inside the 1.2x ATR noise floor")
    res = ArbitrationChain().evaluate(_ctx(_signal(plan=plan)))
    assert (res.action, res.blocked_at) == (SignalAction.WAIT, "RISK_GATE")
    assert "0.55%" in res.reasons_block[-1]


# ------------------------------------------------------------------------ hysteresis


def _committed(action: SignalAction, confidence: float, committed_at: datetime, changed_at: datetime) -> CommittedSignal:
    return CommittedSignal(action=action, confidence=confidence, committed_at=committed_at, last_changed_at=changed_at)


def test_hysteresis_blocks_a_flip_inside_the_minimum_hold() -> None:
    prev = _committed(SignalAction.BUY, 80.0, NOW - timedelta(minutes=10), NOW - timedelta(minutes=10))
    dec = HysteresisPolicy().resolve(SignalAction.SELL, 95.0, prev, NOW)
    assert dec.allowed is False and dec.rule == "MIN_HOLD"
    assert dec.action == SignalAction.WAIT, "a refused flip emits WAIT, it never relabels the other side"


def test_hysteresis_blocks_a_flip_inside_the_cooldown() -> None:
    prev = _committed(SignalAction.BUY, 80.0, NOW - timedelta(hours=3), NOW - timedelta(minutes=5))
    dec = HysteresisPolicy().resolve(SignalAction.SELL, 95.0, prev, NOW)
    assert (dec.allowed, dec.rule) == (False, "COOLDOWN")


def test_hysteresis_requires_a_confidence_margin_to_flip() -> None:
    prev = _committed(SignalAction.BUY, 80.0, NOW - timedelta(hours=3), NOW - timedelta(hours=3))
    policy = HysteresisPolicy()
    weak = policy.resolve(SignalAction.SELL, 85.0, prev, NOW)
    assert (weak.allowed, weak.rule) == (False, "FLIP_MARGIN")
    strong = policy.resolve(SignalAction.SELL, 90.0, prev, NOW)
    assert strong.allowed is True and strong.action == SignalAction.SELL


def test_hysteresis_never_delays_de_risking_to_wait() -> None:
    prev = _committed(SignalAction.BUY, 99.0, NOW - timedelta(seconds=5), NOW - timedelta(seconds=5))
    dec = HysteresisPolicy().resolve(SignalAction.WAIT, 10.0, prev, NOW)
    assert dec.allowed is True and dec.action == SignalAction.WAIT and dec.rule == "WAIT_DEESCALATION"


# ------------------------------------------------------------------------- lifecycle


def test_lifecycle_walks_new_triggered_active_to_terminal_and_never_revives() -> None:
    tracker = LifecycleTracker()
    state = tracker.advance(
        None, direction="BUY", price=2340.0, entry=2350.0, stop=2289.0, target_1=2440.0, now=NOW
    )
    assert state == SignalLifecycleState.NEW

    state = tracker.advance(
        state, direction="BUY", price=2352.0, entry=2350.0, stop=2289.0, target_1=2440.0, now=NOW
    )
    assert state == SignalLifecycleState.ACTIVE

    state = tracker.advance(
        state, direction="BUY", price=2441.0, entry=2350.0, stop=2289.0, target_1=2440.0, now=NOW
    )
    assert state == SignalLifecycleState.TARGET_HIT

    assert (
        tracker.advance(state, direction="BUY", price=2290.0, entry=2350.0, stop=2289.0, target_1=2440.0, now=NOW)
        == SignalLifecycleState.TARGET_HIT
    )


def test_lifecycle_expiry_and_invalidation_paths() -> None:
    tracker = LifecycleTracker()
    expired = tracker.advance(
        SignalLifecycleState.ACTIVE,
        direction="BUY",
        price=2350.0,
        entry=2350.0,
        stop=2289.0,
        target_1=2440.0,
        now=NOW + timedelta(days=30),
        expires_at=NOW,
    )
    assert expired == SignalLifecycleState.EXPIRED

    invalidated = tracker.advance(
        SignalLifecycleState.NEW,
        direction="SELL",
        price=2300.0,
        entry=2350.0,
        stop=2400.0,
        target_1=2250.0,
        now=NOW,
        opposing=True,
    )
    assert invalidated == SignalLifecycleState.INVALIDATED


def test_illegal_lifecycle_transition_raises_instead_of_asserting() -> None:
    with pytest.raises(ValueError):
        validate_transition(SignalLifecycleState.NEW, SignalLifecycleState.ACTIVE)
    with pytest.raises(ValueError):
        validate_transition(SignalLifecycleState.STOP_HIT, SignalLifecycleState.ACTIVE)


# ----------------------------------------------------------- one signal per key


def test_arbiter_stamps_the_single_adjudicated_signal() -> None:
    arbiter = SignalArbiter()
    sig = _signal()
    res = arbiter.arbitrate(
        symbol="DOMS",
        exchange="NSE",
        horizon="short_term",
        candidate_action=sig.action,
        confidence=sig.confidence_score,
        regime="STRONG_BULLISH_TREND",
        htf_bias="BULLISH",
        signal=sig,
        setup=_setup(),
        technical={"close": 2349.50},
        ml={"bullish_probability": 0.62},
        price=2349.50,
        now=NOW,
    )
    assert res.action == SignalAction.BUY
    assert sig.action == SignalAction.BUY
    assert sig.stage_trace[-1]["stage"] == "HYSTERESIS"
    assert sig.reasons_pass and sig.stage_trace
    assert sig.lifecycle_state == SignalLifecycleState.ACTIVE.value
    assert sig.disclaimer == SIGNAL_DISCLAIMER
    assert arbiter.committed_signals() == {"NSE:DOMS:short_term": "BUY"}


def test_arbiter_downgrades_to_wait_and_unapproves_the_risk_plan() -> None:
    arbiter = SignalArbiter()
    sig = _signal()
    arbiter.arbitrate(
        symbol="DOMS",
        exchange="NSE",
        horizon="short_term",
        candidate_action=sig.action,
        confidence=sig.confidence_score,
        regime="STRONG_BULLISH_TREND",
        htf_bias="BULLISH",
        signal=sig,
        setup=_setup(),
        technical={"close": 2349.50},
        ml={"production_ready": True, "bullish_probability": 0.27},
        price=2349.50,
        now=NOW,
    )
    assert sig.action == SignalAction.WAIT
    assert sig.risk_plan.approved is False
    assert any("ML_VETO" in r for r in sig.reasons_block)
    assert any("ML_VETO" in r for r in sig.blocking_reasons)


def test_property_no_symbol_horizon_can_hold_two_opposing_signals() -> None:
    """Randomized property: opposing candidates inside cooldown/hold never both get emitted."""
    rng = random.Random(20261208)
    arbiter = SignalArbiter()
    key = "NSE:DOMS:short_term"
    last_directional: SignalAction | None = None
    last_change = NOW
    ts = NOW

    for _ in range(300):
        ts = ts + timedelta(seconds=rng.choice([30, 600, 1800, 5400, 21600]))
        candidate = rng.choice([SignalAction.BUY, SignalAction.SELL])
        direction = "BULLISH" if candidate == SignalAction.BUY else "BEARISH"
        confidence = round(rng.uniform(45.0, 96.0), 2)
        # Direction-correct levels: a SELL needs its stop above entry, target below.
        bullish = candidate == SignalAction.BUY
        sig = _signal(
            action=candidate,
            strategy="STRAT_A",
            plan=_plan(stop=2289.41 if bullish else 2410.0, target=2439.63 if bullish else 2250.0),
        )

        res = arbiter.arbitrate(
            symbol="DOMS",
            exchange="NSE",
            horizon="short_term",
            candidate_action=candidate,
            confidence=confidence,
            regime="STRONG_BULLISH_TREND",
            htf_bias=direction,
            signal=sig,
            setup=_setup(direction=direction),
            technical={"close": 2349.50},
            ml={"bullish_probability": 0.70 if candidate == SignalAction.BUY else 0.30},
            price=2349.50,
            now=ts,
        )

        assert res.action in (SignalAction.BUY, SignalAction.SELL, SignalAction.WAIT)
        committed = arbiter.committed_signals()
        assert set(committed) <= {key}, "a symbol/horizon must own exactly one committed slot"

        if res.action in (SignalAction.BUY, SignalAction.SELL):
            if last_directional is not None and res.action != last_directional:
                held = (ts - last_change).total_seconds()
                assert held >= arbiter.policy.min_hold_seconds, (
                    f"flip at {held}s violates the {arbiter.policy.min_hold_seconds}s minimum hold"
                )
                assert confidence >= arbiter.policy.flip_confidence_margin
                last_change = ts
            if last_directional is None:
                last_change = ts
            last_directional = res.action
        else:
            assert committed.get(key) in (None, "BUY", "SELL", "WAIT")


def test_arbiter_keeps_the_committed_bias_when_a_flip_is_refused() -> None:
    arbiter = SignalArbiter()
    buy = _signal()
    arbiter.arbitrate(
        symbol="DOMS",
        exchange="NSE",
        horizon="short_term",
        candidate_action=SignalAction.BUY,
        confidence=80.0,
        regime="STRONG_BULLISH_TREND",
        htf_bias="BULLISH",
        signal=buy,
        setup=_setup(),
        technical={"close": 2349.50},
        ml={"bullish_probability": 0.62},
        price=2349.50,
        now=NOW,
    )

    sell = _signal(action=SignalAction.SELL, plan=_plan(stop=2410.0, target=2250.0))
    res = arbiter.arbitrate(
        symbol="DOMS",
        exchange="NSE",
        horizon="short_term",
        candidate_action=SignalAction.SELL,
        confidence=95.0,
        regime="STRONG_BULK_TREND",
        htf_bias="BEARISH",
        signal=sell,
        setup=_setup(direction="BEARISH"),
        technical={"close": 2349.50},
        ml={"bullish_probability": 0.25},
        price=2349.50,
        now=NOW + timedelta(minutes=5),
    )
    assert res.action == SignalAction.WAIT
    assert res.hysteresis_rule == "MIN_HOLD"
    assert arbiter.committed_signals() == {"NSE:DOMS:short_term": "BUY"}


# ------------------------------------------------- single-strategy level ownership (explicit)


def test_strategy_ownership_violation_raises_an_explicit_exception_not_an_assert() -> None:
    """The one-strategy-owns-the-levels contract must survive ``python -O`` (asserts are stripped)."""
    from app.services.signal_service import StrategyOwnershipError, assert_strategy_ownership

    signal = _signal(strategy="STRAT_A")
    signal.risk_plan.strategy_id = "STRAT_B"

    with pytest.raises(StrategyOwnershipError) as exc:
        assert_strategy_ownership(signal, "STRAT_A")
    assert "STRAT_B" in str(exc.value)
    assert not isinstance(exc.value, AssertionError), "ownership breach must not be an assert"


def test_strategy_ownership_is_satisfied_for_the_single_owning_strategy() -> None:
    from app.services.signal_service import assert_strategy_ownership

    signal = _signal(strategy="STRAT_A")
    assert_strategy_ownership(signal, "STRAT_A")
