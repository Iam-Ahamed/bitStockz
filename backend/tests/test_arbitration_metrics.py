"""Tests for the arbitration-aware re-baseline harness (scripts/arbitration_metrics.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = BACKEND_ROOT / "scripts"
for _p in (BACKEND_ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from arbitration_metrics import (  # noqa: E402
    _NullStore,
    summarize_funnel,
    trigger_entry_type,
)


def test_trigger_marks_breakout_only_above_prior_high_with_volume() -> None:
    common = dict(close=110.0, high=111.0, low=104.0, ema_20=105.0, prior_high_20=108.0, prior_low_20=95.0)
    assert trigger_entry_type(direction="BULLISH", rel_vol=1.4, **common) == "BREAKOUT"
    # Same price action without volume expansion is not a confirmed trigger.
    assert trigger_entry_type(direction="BULLISH", rel_vol=0.9, **common) == "PULLBACK"


def test_trigger_marks_pullback_and_watch_for_both_directions() -> None:
    assert (
        trigger_entry_type(
            direction="BULLISH",
            close=106.0,
            high=107.0,
            low=105.0,
            ema_20=105.0,
            prior_high_20=120.0,
            prior_low_20=95.0,
            rel_vol=1.0,
        )
        == "PULLBACK"
    )
    assert (
        trigger_entry_type(
            direction="BEARISH",
            close=94.0,
            high=96.0,
            low=93.0,
            ema_20=105.0,
            prior_high_20=120.0,
            prior_low_20=95.0,
            rel_vol=1.5,
        )
        == "BREAKOUT"
    )
    assert (
        trigger_entry_type(
            direction="BULLISH",
            close=100.0,
            high=101.0,
            low=99.0,
            ema_20=105.0,
            prior_high_20=120.0,
            prior_low_20=95.0,
            rel_vol=1.0,
        )
        == "WATCH"
    )


def test_summarize_funnel_counts_delivery_and_blocked_stages() -> None:
    records = [
        {"action": "BUY", "blocked_stage": None, "lifecycle_state": "ACTIVE", "hysteresis_rule": "PASS"},
        {"action": "WAIT", "blocked_stage": "ML_VETO", "lifecycle_state": "NEW", "hysteresis_rule": "PASS"},
        {"action": "WAIT", "blocked_stage": "ML_VETO", "lifecycle_state": "NEW", "hysteresis_rule": "PASS"},
        {"action": "WAIT", "blocked_stage": "HTF_BIAS", "lifecycle_state": "NEW", "hysteresis_rule": "PASS"},
        {"action": "SELL", "blocked_stage": None, "lifecycle_state": "ACTIVE", "hysteresis_rule": "PASS"},
    ]
    out = summarize_funnel(records)
    assert out["candidates"] == 5
    assert out["delivered"] == 2
    assert out["delivery_rate_pct"] == 40.0
    assert out["actions"] == {"WAIT": 3, "BUY": 1, "SELL": 1}
    assert out["blocked_by_stage"]["ML_VETO"] == 2
    assert out["blocked_by_stage"]["HTF_BIAS"] == 1


def test_summarize_funnel_handles_no_candidates() -> None:
    out = summarize_funnel([])
    assert out["candidates"] == 0
    assert out["delivered"] == 0
    assert out["delivery_rate_pct"] == 0.0


def test_null_store_never_returns_or_keeps_state() -> None:
    store = _NullStore()
    assert store.read() == {}
    assert store.write({"committed": {"NSE:X:short_term": {"action": "BUY"}}}) is None
    assert store.read() == {}


def test_harness_uses_a_null_store_so_live_arbiter_state_is_untouched() -> None:
    """The harness must never read or write data/arbiter_state.json."""
    import arbitration_metrics as mod

    source = Path(mod.__file__).read_text(encoding="utf-8")
    assert "SignalArbiter(state_store=_NullStore())" in source
    assert "get_shared_arbiter" not in source


def test_harness_never_enables_auto_trading() -> None:
    import arbitration_metrics as mod

    source = Path(mod.__file__).read_text(encoding="utf-8")
    assert "auto_trading_enabled" not in source
    assert "place_order" not in source


@pytest.mark.parametrize("horizon", ["short_term", "general"])
def test_horizon_maps_to_a_real_horizon_type(horizon: str) -> None:
    import arbitration_metrics as mod

    assert horizon in mod._HORIZON_TYPE
    assert horizon in mod._MTF_HORIZON
