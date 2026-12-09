"""Regression tests for the lifecycle guard found by the arbitration re-baseline harness.

A NEW signal has no position yet. Price beyond its stop or target must therefore not be
reported as STOP_HIT/TARGET_HIT, because that transition is not modelled and raised
``ValueError: Illegal signal lifecycle transition NEW -> STOP_HIT`` on a legal market path.
"""

from __future__ import annotations

from datetime import datetime, timezone

from app.engines.arbitration.lifecycle import LifecycleTracker, SignalLifecycleState

NOW = datetime(2026, 1, 5, 15, 30, tzinfo=timezone.utc)


def test_untriggered_new_signal_does_not_hit_its_stop() -> None:
    """Entry above market for a BUY: price sits below the stop but no position exists."""
    tracker = LifecycleTracker()
    state = tracker.advance(
        None,
        direction="BUY",
        price=100.0,
        entry=110.0,
        stop=104.0,
        target_1=120.0,
        now=NOW,
    )
    assert state == SignalLifecycleState.NEW


def test_untriggered_new_signal_does_not_hit_its_target() -> None:
    tracker = LifecycleTracker()
    state = tracker.advance(
        None,
        direction="BUY",
        price=100.0,
        entry=110.0,
        stop=95.0,
        target_1=99.0,
        now=NOW,
    )
    assert state == SignalLifecycleState.NEW


def test_triggered_signal_still_hits_stop_and_target() -> None:
    tracker = LifecycleTracker()
    active = tracker.advance(
        None, direction="BUY", price=111.0, entry=110.0, stop=104.0, target_1=120.0, now=NOW
    )
    assert active == SignalLifecycleState.ACTIVE
    assert (
        tracker.advance(
            active, direction="BUY", price=103.0, entry=110.0, stop=104.0, target_1=120.0, now=NOW
        )
        == SignalLifecycleState.STOP_HIT
    )
    assert (
        tracker.advance(
            active, direction="BUY", price=121.0, entry=110.0, stop=104.0, target_1=120.0, now=NOW
        )
        == SignalLifecycleState.TARGET_HIT
    )


def test_untriggered_new_signal_can_still_expire_or_be_invalidated() -> None:
    tracker = LifecycleTracker()
    assert (
        tracker.advance(
            None,
            direction="BUY",
            price=100.0,
            entry=110.0,
            stop=95.0,
            target_1=120.0,
            now=NOW,
            expires_at=NOW,
        )
        == SignalLifecycleState.EXPIRED
    )
    assert (
        tracker.advance(
            None,
            direction="BUY",
            price=100.0,
            entry=110.0,
            stop=95.0,
            target_1=120.0,
            now=NOW,
            opposing=True,
        )
        == SignalLifecycleState.INVALIDATED
    )
